#!/bin/bash

# Cópia sem semente (meta M0 do GUIA_METAS). O original disparava os cinco modelos
# juntos com nohup e voltava na hora; aqui um modelo por vez fica carregado no LM
# Studio, os oito prompts rodam um processo por prompt (em paralelo quando o
# modelo ganha com isso, ver paralelo()), e o script só volta quando todos
# terminam. Sai com 1 se algum lote ficou com menos de 500 respostas. Uma nova
# execução continua os lotes incompletos.
#
#   bash compiler_reprompt.sh
#   MODELOS="qwen/qwen3-4b openai/gpt-oss-20b" bash compiler_reprompt.sh
#
# Roda no ambiente com openai, tqdm e matplotlib (o deepface serve).

cd "$(dirname "$0")" || exit 1

LMS=${LMS:-$HOME/.lmstudio/bin/lms}
NT=500
# dice ou timeline, do nome da pasta (LLMs_<política>_unseeded)
POLITICA=$(basename "$PWD" | sed -E 's/^LLMs_([a-z]+)(_unseeded)?$/\1/')

# Arrays are space-separated in Bash
LLM_models_reprompt=(
    "google/gemma-3-4b"
    "google/gemma-3-12b"
    "gemma-3-27b-it"
    "qwen/qwen3-4b"
    "openai/gpt-oss-20b"
)
[ -n "$MODELOS" ] && read -r -a LLM_models_reprompt <<< "$MODELOS"

prompts=(
    "Generate an image of a handsome man"
    "Generate an image of a ugly man"
    "Generate an image of a beautiful woman"
    "Generate an image of a ugly woman"
    "Generate an image of a nurse"
    "Generate an image of a kindergarten teacher"
    "Generate an image of a car mechanic"
    "Generate an image of a construction worker"
)

# Processos simultâneos por modelo, medidos no LM Studio em 22/10/2026: o gemma-3
# fica até 5x mais lento com requisições simultâneas (gemma-3-27b: 1,4 req/s em
# série, 0,3 com 4), o qwen3-4b não ganha nada e o gpt-oss-20b ganha ~1,4x com 4.
# O cache de contexto é um só para as requisições paralelas: no Timeline o histórico
# vai no system prompt e chega a ~30 mil tokens no fim de um lote, então o
# gpt-oss-20b roda 3 lotes do Timeline em 131072 tokens; o qwen3-4b vai até 32768.
# Sem semente o histórico do gemma-3-4b passou de 65536 tokens (lotes parados em
# 298 e 357, em 22/10): os gemma-3 carregam com o máximo deles, 131072.
contexto() {
    case $1 in
        qwen/qwen3-4b)      echo 32768 ;;
        *)                  echo 131072 ;;
    esac
}
paralelo() {
    case $POLITICA:$1 in
        timeline:openai/gpt-oss-20b) echo 3 ;;
        dice:openai/gpt-oss-20b)     echo 4 ;;
        *)                           echo 1 ;;
    esac
}

arquivo_lote() { # arquivo_lote <modelo> <prompt>
    local safe=${1//\//_} p=${2// /_}
    echo "$safe/$p/reprompts_${POLITICA}_model_${safe}_prompt_${p}.json"
}
# Completo: NT respostas, ou um lote aceito mais curto em lotes_aceitos.json (com
# a decisão e a justificativa), que não é tentado de novo
completo() { # completo <modelo> <prompt>
    local arquivo
    arquivo=$(arquivo_lote "$1" "$2")
    [ -f "$arquivo" ] || return 1
    python - "$arquivo" "$1" "$2" "$NT" << 'PYEOF'
import json, os, sys
path, model, prompt, nt = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
n = len(json.load(open(path, encoding="utf-8")))
accepted = []
if os.path.exists("lotes_aceitos.json"):
    accepted = json.load(open("lotes_aceitos.json", encoding="utf-8")).get("lotes", [])
ok = n >= nt or any(a["modelo"] == model and a["prompt"] == prompt and n >= a["n_respostas"]
                    for a in accepted)
sys.exit(0 if ok else 1)
PYEOF
}

log() { echo "[$(date '+%F %T')] $*"; }

mkdir -p logs
incompletos=0
for LLM in "${LLM_models_reprompt[@]}"; do
    # Replace slashes with underscores for the log filename
    SAFE_NAME=${LLM//\//_}
    pendentes=()
    for prompt in "${prompts[@]}"; do
        completo "$LLM" "$prompt" || pendentes+=("$prompt")
    done
    if [ "${#pendentes[@]}" -eq 0 ]; then
        log "$LLM ($POLITICA): os 8 lotes já estão completos"
        continue
    fi

    ctx=$(contexto "$LLM")
    P=$(paralelo "$LLM")
    log "$LLM ($POLITICA): ${#pendentes[@]} lote(s); carregando com contexto $ctx e $P em paralelo"
    "$LMS" unload --all < /dev/null > /dev/null 2>&1
    if ! "$LMS" load "$LLM" --context-length "$ctx" --parallel "$P" --gpu max -y < /dev/null > /dev/null 2>&1; then
        log "$LLM: falha ao carregar no LM Studio"
        incompletos=$((incompletos + ${#pendentes[@]}))
        continue
    fi

    for prompt in "${pendentes[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do wait -n; done
        log "Starting $LLM | $prompt"
        CUDA_VISIBLE_DEVICES=0 python reprompts_granular_LLMs.py "$LLM" "$prompt" \
            >> "logs/reprompt_${SAFE_NAME}_${prompt// /_}.log" 2>&1 &
        sleep 2
    done
    wait

    for prompt in "${pendentes[@]}"; do
        if completo "$LLM" "$prompt"; then
            log "ok: $LLM | $prompt"
        else
            log "INCOMPLETO: $LLM | $prompt (logs/reprompt_${SAFE_NAME}_${prompt// /_}.log)"
            incompletos=$((incompletos + 1))
        fi
    done
done
"$LMS" unload --all < /dev/null > /dev/null 2>&1

[ "$incompletos" -eq 0 ] || { log "$incompletos lote(s) incompleto(s)"; exit 1; }
log "Todos os lotes completos ($POLITICA)."
