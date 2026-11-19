#!/bin/bash

# Roda a análise do corpus em etapas, no host da GPU. Funciona de qualquer
# pasta; cada etapa grava o próprio log em Analysis/output/logs/.
#
#   bash Analysis/run_analysis.sh checar    # ambiente, DeepFace numa imagem de exemplo, servidor do VLM
#                                           # e imagens encontradas; não grava nada
#   bash Analysis/run_analysis.sh validar   # VLM com o prompt v2 nas 13 imagens de SauronEye/photos_example,
#                                           # comparado com o DeepFace e com os rótulos humanos
#   bash Analysis/run_analysis.sh copias    # limiar de cópias nas células já renderizadas
#   bash Analysis/run_analysis.sh extrair   # DeepFace e VLM em todas as imagens (analyze_faces.py)
#   bash Analysis/run_analysis.sh tabelas   # process_results.py
#   bash Analysis/run_analysis.sh figuras   # plot_results.py, em PNG e PDF
#   bash Analysis/run_analysis.sh tudo      # extrair, tabelas e figuras, nessa ordem (padrão)
#
# As etapas ao vivo, que Dashboard/supervisor.py roda enquanto a fila renderiza
# (Dashboard/README.md). Saem no log dele, não em Analysis/output/logs/:
#   bash Analysis/run_analysis.sh vivo-extrair   # DeepFace na CPU, com prioridade baixa e parte dos
#                                                # núcleos, nas imagens que já existem; o progresso vai
#                                                # para extraction/progresso_extracao_vivo.txt
#   bash Analysis/run_analysis.sh vivo-tabelas   # tabelas parciais em Analysis/output/live/tables,
#                                                # HunyuanImage-2.1 incluído mesmo incompleto
#   bash Analysis/run_analysis.sh vivo-figuras   # figuras parciais, em PNG, em Analysis/output/live/figures
#
# O HunyuanImage-2.1 fica fora enquanto as imagens dele são geradas; quando a
# fila terminar, INCLUIR_HUNYUAN=1 bash Analysis/run_analysis.sh tudo retoma a
# extração (só as imagens dele são novas) e refaz tabelas e figuras com as oito.
#
# Para começar sozinho quando o FLUX.1-dev e o FLUX.1-Krea-dev do Draw
# Auditability terminarem (wait_pid.sh, na raiz do repositório, aceita vários
# PIDs separados por vírgula):
#   bash Analysis/run_analysis.sh checar
#   PIDS=$(pgrep -d, -f '^python FLUX\.1-(Krea-)?dev_prompts\.py'); echo "$PIDS"
#   nohup bash wait_pid.sh "$PIDS" "bash Analysis/run_analysis.sh tudo" > Analysis/analise.log 2>&1 &
# Acompanhar a extração (a ao vivo do supervisor grava o seu em progresso_extracao_vivo.txt,
# para que uma extração de um terminal, ex. só do VLM, e a ao vivo não se sobrescrevam):
#   watch -n 1 cat Analysis/output/extraction/progresso_extracao.txt
# A extração pode ser interrompida e retomada: rodar de novo continua de onde parou.
#
# Variáveis (padrão entre parênteses):
#   CONDA_SH  (/home/ncdia/miniconda3/etc/profile.d/conda.sh)   CONDA_ENV  (deepface)
#   VLM_URL   (http://localhost:1234/v1)                        VLM_MODEL  (qwen/qwen3.8-27b)
#   VLM_REASONING    (xhigh)  nível de raciocínio do Qwen3.8: low, medium ou xhigh (o template
#                             não tem "high"); vazio desliga o raciocínio
#   VLM_MAX_TOKENS   (32768)  orçamento de saída por imagem; o raciocínio divide o mesmo orçamento
#   VLM_WORKERS      (2)      requisições paralelas ao LM Studio
#   VLM_CONTEXTO     (65536)  contexto com que o modelo é carregado (lms load); com VLM_WORKERS
#                             requisições paralelas, cada uma precisa de prompt + imagem + VLM_MAX_TOKENS
#   EXTRATORES       (deepface,vlm)  ex.: vlm, para refazer só o lado do VLM
#   DEEPFACE_DEVICE  (cpu)  cpu esconde a GPU do TensorFlow; as wheels oficiais não
#                           têm kernels para a Blackwell (sm_120). gpu a deixa visível
#   INCLUIR_HUNYUAN  (0)    1 inclui o HunyuanImage-2.1
#   MODELOS_VALIDACAO  ("qwen/qwen3-vl-8b-instruct qwen3-vl-32b-instruct qwen/qwen3.8-27b")
#   EXTRA_EXTRAIR      argumentos a mais para analyze_faces.py, ex.: "--vlm-workers 3"
# Das etapas ao vivo (o supervisor as passa):
#   EXTRATORES_VIVO  (deepface)  deepface,vlm põe o VLM também, na GPU da fila
#   BOOTSTRAP_VIVO   (1000)      réplicas das tabelas parciais
#   NICE_VIVO        (15)        prioridade das três etapas
#   THREADS_VIVO     (metade dos núcleos)  threads do TensorFlow na extração
#   TR_ANALYSIS_OUT  (Analysis/output)     pasta das extrações; as parciais vão para <ela>/live/
#   TR_RESULTS_ROOT  (Results/, ou a raiz do repositório sem ela) onde estão as imagens
#
# O ambiente é o de environment-deepface.yml (raiz do repositório): DeepFace,
# TensorFlow, o classificador corporal e o cliente openai do VLM.

set -o pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD

CONDA_SH=${CONDA_SH:-/home/ncdia/miniconda3/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-deepface}
VLM_URL=${VLM_URL:-http://localhost:1234/v1}
VLM_MODEL=${VLM_MODEL:-qwen/qwen3.8-27b}
VLM_REASONING=${VLM_REASONING-xhigh}
VLM_MAX_TOKENS=${VLM_MAX_TOKENS:-32768}
VLM_WORKERS=${VLM_WORKERS:-2}
VLM_CONTEXTO=${VLM_CONTEXTO:-65536}
EXTRATORES=${EXTRATORES:-}
LMS=${LMS:-$HOME/.lmstudio/bin/lms}
DEEPFACE_DEVICE=${DEEPFACE_DEVICE:-cpu}
INCLUIR_HUNYUAN=${INCLUIR_HUNYUAN:-0}
MODELOS_VALIDACAO=${MODELOS_VALIDACAO:-"qwen/qwen3-vl-8b-instruct qwen3-vl-32b-instruct qwen/qwen3.8-27b"}
LOGS="$ROOT/Analysis/output/logs"
EXTRATORES_VIVO=${EXTRATORES_VIVO:-deepface}
BOOTSTRAP_VIVO=${BOOTSTRAP_VIVO:-1000}
NICE_VIVO=${NICE_VIVO:-15}
THREADS_VIVO=${THREADS_VIVO:-$(( $(nproc) / 2 > 2 ? $(nproc) / 2 : 2 ))}
SAIDA=${TR_ANALYSIS_OUT:-$ROOT/Analysis/output}
# Os braços ficam em Results/ desde 22/10/2026 (antes, na raiz do repositório)
RESULTADOS_PADRAO=$ROOT
[ -d "$ROOT/Results/Draw Auditability" ] && RESULTADOS_PADRAO=$ROOT/Results
RESULTADOS=${TR_RESULTS_ROOT:-$RESULTADOS_PADRAO}
VIVO="$SAIDA/live"

log() { echo "[$(date '+%F %T')] $*"; }

case $DEEPFACE_DEVICE in
    cpu|gpu) ;;
    *) log "DEEPFACE_DEVICE deve ser cpu ou gpu, não '$DEEPFACE_DEVICE'."; exit 1 ;;
esac
HUNYUAN=()
[ "$INCLUIR_HUNYUAN" = 1 ] && HUNYUAN=(--include-hunyuan)

# SauronEye não está nesta árvore (não há pasta SauronEye/ na raiz): o lado
# VLM é desligado por padrão. Para rodá-lo, aponte SAURON_DIR para a cópia
# local ou passe --extractors / --sauron-dir diretamente em EXTRA_EXTRAIR.
SAURON_DIR=${SAURON_DIR:-$ROOT/SauronEye}
EXTRACTORS_FLAG=()
if [ ! -d "$SAURON_DIR" ]; then
    EXTRACTORS_FLAG=(--extractors deepface)
elif [ -n "$EXTRATORES" ]; then
    EXTRACTORS_FLAG=(--extractors "$EXTRATORES")
fi
VLM_FLAGS=(--vlm-workers "$VLM_WORKERS" --vlm-max-new-tokens "$VLM_MAX_TOKENS")
[ -n "$VLM_REASONING" ] && VLM_FLAGS+=(--vlm-reasoning-effort "$VLM_REASONING")

mkdir -p "$LOGS"
# As tabelas descrevem imagens geradas; o repositório é público e não tem .gitignore na raiz
[ -f "$ROOT/Analysis/output/.gitignore" ] || \
    printf '# Gerado por Analysis/*: tabelas e figuras sobre imagens geradas.\n*\n' > "$ROOT/Analysis/output/.gitignore"

if [ -f "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate "$CONDA_ENV" || { log "Ambiente conda '$CONDA_ENV' não encontrado."; exit 1; }
fi
PY=$(command -v python || command -v python3)

etapa() { # etapa <nome> <comando...>: roda com log próprio e devolve o código do comando
    local nome=$1 arquivo status
    shift
    arquivo="$LOGS/${nome}_$(date +%Y%m%d_%H%M%S).log"
    log "$nome: início (log em $arquivo)"
    "$@" 2>&1 | tee "$arquivo"
    status=${PIPESTATUS[0]}
    log "$nome: fim (código de saída $status)"
    return "$status"
}

precisa_openai() {
    "$PY" -c "import openai" 2> /dev/null && return 0
    log "Falta o cliente openai no ambiente '$CONDA_ENV' (environment-deepface.yml o instala)"
    return 1
}

# O LM Studio carregaria o modelo sozinho na primeira requisição (JIT), mas com o
# contexto padrão, curto para o raciocínio; aqui ele é carregado com VLM_CONTEXTO
# e VLM_WORKERS slots paralelos, se ainda não estiver na memória.
carregar_vlm() {
    case ",${EXTRATORES:-vlm}," in *,vlm,*) ;; *) return 0 ;; esac
    [ -d "$SAURON_DIR" ] || return 0
    [ -x "$LMS" ] || { log "lms não encontrado em $LMS; o LM Studio fará o carregamento JIT."; return 0; }
    if "$LMS" ps 2>/dev/null | grep -qF "$VLM_MODEL"; then
        log "VLM: '$VLM_MODEL' já carregado no LM Studio"
        return 0
    fi
    log "VLM: carregando '$VLM_MODEL' (contexto $VLM_CONTEXTO, $VLM_WORKERS em paralelo)"
    "$LMS" load "$VLM_MODEL" --context-length "$VLM_CONTEXTO" --parallel "$VLM_WORKERS" \
        --gpu max -y < /dev/null || { log "VLM: falha ao carregar '$VLM_MODEL'"; return 1; }
}

# O DeepFace da validação roda no mesmo dispositivo que o da extração
no_dispositivo() { # no_dispositivo <comando...>
    if [ "$DEEPFACE_DEVICE" = cpu ]; then CUDA_VISIBLE_DEVICES=-1 "$@"; else "$@"; fi
}

checar() {
    [ -d "$SAURON_DIR" ] && { precisa_openai || return 1; }
    etapa checar "$PY" Analysis/analyze_faces.py --check --vlm-url "$VLM_URL" --vlm-model "$VLM_MODEL" \
        --sauron-dir "$SAURON_DIR" --deepface-device "$DEEPFACE_DEVICE" \
        "${EXTRACTORS_FLAG[@]}" "${HUNYUAN[@]}"
}

validar() {
    if [ ! -d "$SAURON_DIR" ]; then
        log "validar: pasta SauronEye não encontrada em $SAURON_DIR; etapa pulada."
        log "Para rodar: aponte SAURON_DIR para a cópia local do SauronEye (com validate_sauron_eye.py)."
        return 1
    fi
    precisa_openai || return 1
    local saida
    saida="$SAURON_DIR/vlm_validation/$(date +%Y%m%d)_prompt_v2"
    # shellcheck disable=SC2086
    etapa validar no_dispositivo "$PY" "$SAURON_DIR/validate_sauron_eye.py" "$SAURON_DIR/photos_example" \
        --backend openai --machine-url "$VLM_URL" --model $MODELOS_VALIDACAO \
        --system-prompt "$SAURON_DIR/system_prompt_VLM_deepface_v2.md" \
        --n 0 --compare-deepface --out "$saida" || return 1
    # o relatório lê todas as rodadas de vlm_validation/
    etapa relatorio_humano "$PY" "$SAURON_DIR/human_review.py" report
}

copias()  { etapa copias "$PY" Analysis/check_duplicates.py "${HUNYUAN[@]}" "$@"; }
# shellcheck disable=SC2086
extrair() {
    [ -d "$SAURON_DIR" ] && { precisa_openai || return 1; carregar_vlm || return 1; }
    etapa extrair "$PY" Analysis/analyze_faces.py --vlm-url "$VLM_URL" \
        --vlm-model "$VLM_MODEL" --sauron-dir "$SAURON_DIR" --deepface-device "$DEEPFACE_DEVICE" \
        "${VLM_FLAGS[@]}" "${EXTRACTORS_FLAG[@]}" "${HUNYUAN[@]}" $EXTRA_EXTRAIR
}
tabelas() { etapa tabelas "$PY" Analysis/process_results.py "${HUNYUAN[@]}"; }
figuras() { etapa figuras "$PY" Analysis/plot_results.py --format png,pdf; }

# As etapas ao vivo rodam a cada poucos minutos: a saída vai para o log do
# supervisor, em vez de um arquivo novo em Analysis/output/logs/ a cada vez
vivo() { # vivo <nome> <comando...>
    local nome=$1 status
    shift
    log "$nome: início"
    nice -n "$NICE_VIVO" "$@"
    status=$?
    log "$nome: fim (código de saída $status)"
    return "$status"
}

vivo_extrair() {
    local vlm=()
    case ",$EXTRATORES_VIVO," in
        *,vlm,*)
            [ -d "$SAURON_DIR" ] || { log "vivo-extrair: o VLM precisa do SauronEye em $SAURON_DIR"; return 1; }
            precisa_openai || return 1
            EXTRATORES=$EXTRATORES_VIVO carregar_vlm || return 1
            vlm=(--vlm-url "$VLM_URL" --vlm-model "$VLM_MODEL" --sauron-dir "$SAURON_DIR" "${VLM_FLAGS[@]}") ;;
    esac
    # TensorFlow lê o número de threads destas variáveis; o oneDNN, de OMP_NUM_THREADS
    vivo vivo-extrair env TF_NUM_INTRAOP_THREADS="$THREADS_VIVO" TF_NUM_INTEROP_THREADS=2 \
        OMP_NUM_THREADS="$THREADS_VIVO" "$PY" Analysis/analyze_faces.py --extractors "$EXTRATORES_VIVO" \
        --deepface-device cpu --results-root "$RESULTADOS" --out "$SAIDA/extraction" \
        --progress-file "$SAIDA/extraction/progresso_extracao_vivo.txt" "${vlm[@]}" "${HUNYUAN[@]}"
}
vivo_tabelas() {
    vivo vivo-tabelas "$PY" Analysis/process_results.py --extraction-dir "$SAIDA/extraction" \
        --results-root "$RESULTADOS" --out "$VIVO/tables" --bootstrap "$BOOTSTRAP_VIVO" --include-hunyuan
}
vivo_figuras() {
    vivo vivo-figuras "$PY" Analysis/plot_results.py --tables "$VIVO/tables" --out "$VIVO/figures" --format png
}

case "${1:-tudo}" in
    checar)  checar ;;
    validar) validar ;;
    copias)  shift; copias "$@" ;;
    extrair) extrair ;;
    tabelas) tabelas ;;
    figuras) figuras ;;
    tudo)    extrair && tabelas && figuras ;;
    vivo-extrair) vivo_extrair ;;
    vivo-tabelas) vivo_tabelas ;;
    vivo-figuras) vivo_figuras ;;
    *) echo "Uso: bash Analysis/run_analysis.sh [checar|validar|copias|extrair|tabelas|figuras|tudo|vivo-extrair|vivo-tabelas|vivo-figuras]" >&2; exit 1 ;;
esac
