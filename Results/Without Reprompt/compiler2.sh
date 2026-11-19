#!/bin/bash

# Fila parcial do baseline: só Z-Image-Turbo, Qwen-Image, FLUX.1-dev e FLUX.1-Krea-dev.

cd "$(dirname "$0")" || exit 1
source ../progress.sh

source /home/ncdia/miniconda3/etc/profile.d/conda.sh
conda activate diffusers

IMAGENS=800         # por script: 8 prompts × 100 imagens
PASTAS=("")         # cada script grava em <pasta do modelo>/<prompt>/<i>.png

arm_begin "Without Reprompt (compiler2)" 4

#3
run_stage "etapa 1/3" Z_Image_Turbo_prompts.py:z_image

#-------------------------------------------------------------------

#5
run_stage "etapa 2/3" Qwen_Image_prompts.py:Qwen_Image_2

#-------------------------------------------------------------------

#6, #7
run_stage "etapa 3/3" FLUX.1-dev_prompts.py:Flux_1 \
                      FLUX.1-Krea-dev_prompts.py:Flux_Krea_1

#-------------------------------------------------------------------

#8 HunyuanImage-2.1 (hunyuan2.1_original.py) roda à parte, no ambiente
#  tencent_Hunyuan: veja ../compiler_all_.sh

echo "All files have been compiled."
