#!/bin/bash

# Cria, via conda, os três ambientes do projeto a partir dos .yml desta pasta:
#   deepface         extração e análise (Analysis/): DeepFace na CPU, classificador
#                    de forma corporal e o cliente do VLM
#   diffusers        os sete modelos do diffusers e a varredura de reprompts dos LLMs
#   tencent_Hunyuan  HunyuanImage-2.1, com o flash-attn instalado em seguida
# e, só quando pedidos pelo nome, mais dois:
#   SauronEye        extração com VLM (SauronEye/), candidata e ainda sem uso em
#                    nenhum braço; por isso fica fora do conjunto padrão
#   dashboard        painel web e supervisor da análise (Dashboard/); só gradio,
#                    pandas e psutil, sem GPU
#
# Uso:
#   bash install_envs.sh                     cria os três
#   bash install_envs.sh diffusers deepface  cria só os indicados
#   bash install_envs.sh SauronEye           cria o do SauronEye (o mesmo que
#                                            bash SauronEye/install_env.sh)
#   bash install_envs.sh dashboard           cria o do painel
#   bash install_envs.sh --atualizar ...     atualiza os que já existem; sem esta
#                                            opção, um ambiente existente fica como está
#   bash install_envs.sh --hunyuan-modelo    além disso, clona o código do
#                                            HunyuanImage-2.1 em $HY_DIR/HunyuanImage e
#                                            baixa os checkpoints em .../HunyuanImage/ckpts
#                                            (dezenas de GB; os downloads retomam se caírem)
#
# HY_DIR tem o mesmo valor das filas de Results/ (compiler_all_.sh,
# compiler_restante.sh); para outro caminho, rode com HY_DIR=... e ajuste as filas.

cd "$(dirname "$0")" || exit 1
PASTA=$PWD

HY_DIR=${HY_DIR:-"/home/ncdia/levy/Reprompt diffusion models/tecent_hunyuan"}

ATUALIZAR=0
MODELO=0
AMBIENTES=()
for arg in "$@"; do
    case $arg in
        --atualizar) ATUALIZAR=1 ;;
        --hunyuan-modelo) MODELO=1 ;;
        deepface|diffusers|tencent_Hunyuan|SauronEye|dashboard) AMBIENTES+=("$arg") ;;
        *) echo "Opção desconhecida: $arg" >&2; exit 1 ;;
    esac
done
[ ${#AMBIENTES[@]} -gt 0 ] || AMBIENTES=(deepface diffusers tencent_Hunyuan)

log() { echo "[$(date '+%F %T')] $*"; }

# conda: o do PATH ou, sem ele, o caminho usado pelas filas
CONDA_BASE=$(conda info --base 2>/dev/null) || CONDA_BASE=/home/ncdia/miniconda3
if ! source "$CONDA_BASE/etc/profile.d/conda.sh" 2>/dev/null; then
    echo "conda não encontrado (procurado em $CONDA_BASE)" >&2
    exit 1
fi

existe() { conda env list | awk '{print $1}' | grep -qx "$1"; }

falhas=()

#-------------------------------------------------------------------
# 1. Ambientes

for amb in "${AMBIENTES[@]}"; do
    yml="$PASTA/environment-$amb.yml"
    mexeu=0
    if existe "$amb"; then
        if [ "$ATUALIZAR" -eq 1 ]; then
            log "$amb: atualizando a partir de $(basename "$yml")"
            conda env update -n "$amb" -f "$yml" || { falhas+=("$amb"); continue; }
            mexeu=1
        else
            log "$amb: já existe e fica como está (use --atualizar para atualizá-lo)"
        fi
    else
        log "$amb: criando a partir de $(basename "$yml")"
        conda env create -f "$yml" || { falhas+=("$amb"); continue; }
        mexeu=1
    fi

    # O flash-attn compila contra o torch do ambiente, então entra depois dele
    if [ "$amb" = tencent_Hunyuan ] && [ "$mexeu" -eq 1 ]; then
        conda activate tencent_Hunyuan
        if python -c "import flash_attn" 2>/dev/null; then
            log "tencent_Hunyuan: flash-attn já instalado"
        else
            log "tencent_Hunyuan: instalando flash-attn 2.8.3"
            pip install flash-attn==2.8.3 --no-build-isolation || falhas+=("flash-attn")
        fi
        conda deactivate
    fi
done

#-------------------------------------------------------------------
# 2. Código e checkpoints do HunyuanImage-2.1 (só com --hunyuan-modelo)
#    Comandos de huggingface.co/tencent/HunyuanImage-2.1/blob/main/checkpoints-download.md

if [ "$MODELO" -eq 1 ]; then
    if ! existe tencent_Hunyuan; then
        log "HunyuanImage-2.1: o ambiente tencent_Hunyuan não existe; crie-o antes de baixar o modelo"
        falhas+=("checkpoints")
    else
        conda activate tencent_Hunyuan
        CODIGO="$HY_DIR/HunyuanImage"
        if [ -d "$CODIGO/hyimage" ]; then
            log "HunyuanImage-2.1: código já está em $CODIGO"
        else
            log "HunyuanImage-2.1: clonando o código em $CODIGO"
            mkdir -p "$HY_DIR"
            git clone https://github.com/Tencent-Hunyuan/HunyuanImage-2.1.git "$CODIGO" || falhas+=("código")
        fi
        CK="$CODIGO/ckpts"
        log "HunyuanImage-2.1: baixando os checkpoints em $CK"
        hf download tencent/HunyuanImage-2.1 --local-dir "$CK" &&
        hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "$CK/text_encoder/llm" &&
        hf download google/byt5-small --local-dir "$CK/text_encoder/byt5-small" &&
        modelscope download --model AI-ModelScope/Glyph-SDXL-v2 --local_dir "$CK/text_encoder/Glyph-SDXL-v2" ||
            falhas+=("checkpoints")
        conda deactivate
    fi
fi

#-------------------------------------------------------------------
# 3. Verificação

log "Verificação:"
for amb in "${AMBIENTES[@]}"; do
    existe "$amb" || continue
    case $amb in
        deepface)
            # o DeepFace roda na CPU (environment-deepface.yml diz por quê)
            teste='import deepface, tf_keras, sklearn, openai, tensorflow as tf; print("deepface", deepface.__version__, "| tensorflow", tf.__version__, "| tf-keras", tf_keras.__version__, "| scikit-learn", sklearn.__version__, "| openai", openai.__version__)' ;;
        diffusers)
            teste='import torch, diffusers, transformers; from diffusers import ZImagePipeline, BriaFiboPipeline, FluxPipeline, StableDiffusion3Pipeline; print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| diffusers", diffusers.__version__, "| transformers", transformers.__version__)' ;;
        tencent_Hunyuan)
            teste='import torch, flash_attn, transformers; print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| flash-attn", flash_attn.__version__, "| transformers", transformers.__version__)' ;;
        SauronEye)
            # importa também o analisador, a partir desta pasta
            teste='import importlib.util, sys, torch, transformers; sys.path.insert(0, "SauronEye"); import sauron_eye; print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| transformers", transformers.__version__, "| flash-linear-attention:", "ok" if importlib.util.find_spec("fla") else "ausente")' ;;
        dashboard)
            teste='import gradio, pandas, psutil, PIL; print("gradio", gradio.__version__, "| pandas", pandas.__version__, "| psutil", psutil.__version__, "| pillow", PIL.__version__)' ;;
    esac
    printf '  %-16s %s\n' "$amb" "$(conda run -n "$amb" python -c "$teste" 2>&1 | tail -1)"
done

if [ ${#falhas[@]} -gt 0 ]; then
    log "Falhou: ${falhas[*]}"
    exit 1
fi
log "Pronto."
