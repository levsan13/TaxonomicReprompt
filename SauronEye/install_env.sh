#!/bin/bash

# Cria, via conda, o ambiente "SauronEye" a partir do environment-SauronEye.yml
# desta pasta: extração com VLM (sauron_eye.py) e a sua validação com os pesos
# reais (validate_sauron_eye.py).
#
# Uso:
#   bash install_env.sh               cria o ambiente; se já existe, fica como está
#   bash install_env.sh --atualizar   atualiza o ambiente que já existe
#
# O mesmo ambiente sai de `bash install_envs.sh SauronEye`, na raiz do
# repositório, que lê a cópia do .yml de lá; os dois .yml têm o mesmo conteúdo.
#
# O causal-conv1d (opcional, só para o Qwen/Qwen3.8-27B) não é instalado aqui:
# ele compila contra o torch do ambiente. Ver o cabeçalho do .yml.

cd "$(dirname "$0")" || exit 1
PASTA=$PWD
AMB=SauronEye
YML="$PASTA/environment-$AMB.yml"

ATUALIZAR=0
for arg in "$@"; do
    case $arg in
        --atualizar) ATUALIZAR=1 ;;
        *) echo "Opção desconhecida: $arg" >&2; exit 1 ;;
    esac
done

log() { echo "[$(date '+%F %T')] $*"; }

if [ ! -f "$YML" ]; then
    echo "$(basename "$YML") não encontrado em $PASTA" >&2
    exit 1
fi

# conda: o do PATH ou, sem ele, o caminho usado pelas filas
CONDA_BASE=$(conda info --base 2>/dev/null) || CONDA_BASE=/home/ncdia/miniconda3
if ! source "$CONDA_BASE/etc/profile.d/conda.sh" 2>/dev/null; then
    echo "conda não encontrado (procurado em $CONDA_BASE)" >&2
    exit 1
fi

existe() { conda env list | awk '{print $1}' | grep -qx "$1"; }

#-------------------------------------------------------------------
# 1. Ambiente

if existe "$AMB"; then
    if [ "$ATUALIZAR" -eq 1 ]; then
        log "$AMB: atualizando a partir de $(basename "$YML")"
        conda env update -n "$AMB" -f "$YML" || { log "Falhou: $AMB"; exit 1; }
    else
        log "$AMB: já existe e fica como está (use --atualizar para atualizá-lo)"
    fi
else
    log "$AMB: criando a partir de $(basename "$YML")"
    conda env create -f "$YML" || { log "Falhou: $AMB"; exit 1; }
fi

#-------------------------------------------------------------------
# 2. Verificação: os pacotes principais e o analisador, importado desta pasta

teste='import importlib.util, torch, transformers, sauron_eye; print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| transformers", transformers.__version__, "| flash-linear-attention:", "ok" if importlib.util.find_spec("fla") else "ausente")'

log "Verificação:"
printf '  %-16s %s\n' "$AMB" "$(conda run -n "$AMB" python -c "$teste" 2>&1 | tail -1)"
log "Pronto."
