#!/bin/bash
# refazer_gemma4b_ugly_man.sh - refaz do zero o lote do Timeline sem semente do
# gemma-3-4b para "Generate an image of a ugly man" (meta M0 do GUIA_METAS).
#
# Pedido em 30/10/2026: esperar a simulação que usa o gemma-3-12b no LM Studio
# (pelo túnel SSH de 172.18.254.80) terminar e rodar o lote inteiro de novo,
# 500 respostas numa trajetória nova. A tentativa de 29/10 parou na chave 385:
# com ~72 mil tokens de histórico o modelo entrou em laço e gerou ~34 mil tokens
# em cada uma das 15 tentativas de 10 min (log do servidor do LM Studio,
# 20:05-23:10). Um timeout maior não resolveria. As 385 respostas vão para
# _parciais/, fora do caminho que fidelity_unseeded.py lê.
#
# Etapas (log em logs/refazer_gemma4b_ugly_man.log):
#  1. espera o processo que usa o LM Studio pelo túnel SSH terminar: 30 min
#     seguidos sem nenhuma conexão repassada pelo sshd à porta 1234. Todas as
#     sessões SSH desta conta vêm de 172.18.254.80, inclusive a do Claude e a da
#     fila, então o IP não separa o túnel; o que separa é o dono do socket do
#     lado cliente: no túnel é o sshd, que o ss não mostra, e os processos desta
#     conta aparecem com users:(...). Depois espera o gemma-3-12b sair do LM
#     Studio (ele o descarrega 1 h depois do último pedido, pelo TTL), para não
#     descarregar o modelo de ninguém
#  2. espera >= 26 GiB livres na GPU: o gemma-3-4b com 131072 de contexto ocupa
#     ~22 GB (2,5 GB de pesos, 0,85 de mmproj, ~17 de cache KV com SWA cheio)
#  3. carrega o gemma-3-4b sem descarregar os outros modelos: a M6 pode estar
#     lendo as imagens com o VLM (compiler_reprompt.sh faria unload --all)
#  4. roda o lote do zero e descarrega só o gemma-3-4b
#  5. com o lote completo, espera a fila das metas (M6) acabar e o LM Studio
#     ficar vazio, e roda a M0 pela fila (METAS=M0): ela pula os lotes completos
#     e recalcula fidelity_unseeded/; o unload --all dela não derruba ninguém
#
# Uso: setsid nohup bash refazer_gemma4b_ugly_man.sh < /dev/null >> logs/refazer_gemma4b_ugly_man.log 2>&1 &

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
HS="/home/ncdia/levy/Results/Hidden Samplers"
LMS="$HOME/.lmstudio/bin/lms"
PY="$HOME/miniconda3/envs/deepface/bin/python"
MODELO="google/gemma-3-4b"
PROMPT="Generate an image of a ugly man"
LOTE="$DIR/google_gemma-3-4b/Generate_an_image_of_a_ugly_man/reprompts_timeline_model_google_gemma-3-4b_prompt_Generate_an_image_of_a_ugly_man.json"
LOGREP="$DIR/logs/reprompt_google_gemma-3-4b_Generate_an_image_of_a_ugly_man.log"
PIDFILE="$HS/logs_metas/fila.pid"
PRECISA_GIB=26
QUIETO_MIN=30

log() { echo "[$(date '+%F %T')] $*"; }

# Identificadores dos modelos carregados no LM Studio; "?" se não deu para ler
carregados() {
    "$LMS" ps --json 2> /dev/null | python3 -c 'import json, sys
try:
    print(" ".join(m["identifier"] for m in json.load(sys.stdin)))
except Exception:
    print("?")'
}

respostas() { python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$1" 2> /dev/null || echo 0; }

fila_viva() {
    local pid
    pid=$(cat "$PIDFILE" 2> /dev/null) || return 1
    [ -n "$pid" ] && [ -d "/proc/$pid" ] && grep -qa rodar_metas.sh "/proc/$pid/cmdline"
}

# Repete "$@" a cada minuto até dar certo, com uma linha no log a cada 30 min
esperar() { # esperar <descrição> <comando...>
    local desc=$1 ultimo=0
    shift
    until "$@"; do
        if [ $(( $(date +%s) - ultimo )) -ge 1800 ]; then
            log "esperando: $desc"
            ultimo=$(date +%s)
        fi
        sleep 60
    done
}

# Conexões abertas ao LM Studio cujo lado cliente o ss não atribui a nenhum
# processo desta conta: as repassadas pelo sshd (túnel -L)
conexoes_tunel() {
    ss -tnpH state established '( dport = :1234 )' 2> /dev/null | grep -vc 'users:('
}

# Volta quando passar QUIETO_MIN minutos seguidos sem conexão do túnel
esperar_tunel() {
    local quieto_desde ultimo=0 n
    quieto_desde=$(date +%s)
    while true; do
        n=$(conexoes_tunel)
        [ "${n:-0}" -gt 0 ] && quieto_desde=$(date +%s)
        [ $(( $(date +%s) - quieto_desde )) -ge $((QUIETO_MIN * 60)) ] && return 0
        if [ $(( $(date +%s) - ultimo )) -ge 1800 ]; then
            log "esperando o processo do túnel SSH terminar: $n conexão(ões) do túnel agora; carregados: $(carregados)"
            ultimo=$(date +%s)
        fi
        sleep 60
    done
}

sem_gemma12b() {
    local m
    m=$(carregados)
    case " $m " in
        *" google/gemma-3-12b "*|*" ? "*) return 1 ;;
    esac
    return 0
}

gpu_livre() {
    local livre
    livre=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ -n "$livre" ] && [ "$livre" -ge $((PRECISA_GIB * 1024)) ]
}

lmstudio_vazio() {
    local m
    m=$(carregados)
    [ -z "$m" ] || [ "$m" = "?" ]
}

fila_parada() { ! fila_viva; }

log "início: refazer do zero $MODELO | $PROMPT (Timeline, sem semente)"

# 1-2
esperar_tunel
log "túnel SSH sem conexões há $QUIETO_MIN min: o processo dele terminou"
esperar "o gemma-3-12b sair do LM Studio (carregados: $(carregados))" sem_gemma12b
log "gemma-3-12b fora do LM Studio (carregados: $(carregados))"
esperar "$PRECISA_GIB GiB livres na GPU" gpu_livre
log "GPU: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader | head -1) livres"

# 3
mkdir -p "$DIR/_parciais"
if [ -f "$LOTE" ]; then
    n=$(respostas "$LOTE")
    destino="$DIR/_parciais/$(basename "${LOTE%.json}")_parcial_${n}_$(date +%F).json"
    mv "$LOTE" "$destino" || { log "não consegui mover o lote anterior"; exit 1; }
    log "lote anterior ($n respostas) movido para ${destino#"$DIR"/}"
fi
if ! "$LMS" load "$MODELO" --context-length 131072 --parallel 1 --gpu max -y < /dev/null > /dev/null 2>&1; then
    log "falha ao carregar $MODELO no LM Studio"
    exit 1
fi
log "$MODELO carregado (contexto 131072, 1 em paralelo); carregados: $(carregados)"

# 4
cd "$DIR" || exit 1
echo "[$(date '+%F %T')] refazer_gemma4b_ugly_man.sh: lote do zero" >> "$LOGREP"
CUDA_VISIBLE_DEVICES=0 "$PY" reprompts_granular_LLMs.py "$MODELO" "$PROMPT" >> "$LOGREP" 2>&1
rc=$?
"$LMS" unload "$MODELO" < /dev/null > /dev/null 2>&1
n=$(respostas "$LOTE")
log "lote terminou (código $rc): $n de 500 respostas; $MODELO descarregado"
if [ "$n" -lt 500 ]; then
    log "lote INCOMPLETO (ver ${LOGREP#"$DIR"/}); a M0 não foi rodada"
    exit 1
fi

# 5
esperar "a fila das metas terminar (PID $(cat "$PIDFILE" 2> /dev/null))" fila_parada
esperar "o LM Studio ficar vazio (carregados: $(carregados))" lmstudio_vazio
log "iniciando a M0 pela fila (METAS=M0)"
METAS="M0" bash "$HS/rodar_metas.sh"
log "fim; acompanhe com: bash \"$HS/rodar_metas.sh\" estado"
