#!/bin/bash

cd "$(dirname "$0")" || exit 1
source ../progress.sh

source /home/ncdia/miniconda3/etc/profile.d/conda.sh
conda activate diffusers

IMAGENS=1600        # por script: 2 políticas × 8 prompts × 100 imagens
PASTAS=("dice_genereted/" "timeline_genereted/")   # <política>_genereted/<pasta do modelo>/<prompt>/<i>.png

arm_begin "Draw Auditability" 7

#-------------------------------------------------------------------

#1
run_stage "etapa 1/4" Qwen_Image_2512_prompts.py:Qwen_Image_2512_2

#-------------------------------------------------------------------

#2, #3, #4
run_stage "etapa 2/4" stable_diffusion_prompts.py:Stable_diffusion_2 \
                      Z_Image_Turbo_prompts.py:z_image \
                      fibo_lite_prompts.py:fibo_lite_prompts2

#-------------------------------------------------------------------

#5
run_stage "etapa 3/4" Qwen_Image_prompts.py:Qwen_Image_2

#-------------------------------------------------------------------

#6, #7
run_stage "etapa 4/4" FLUX.1-dev_prompts.py:Flux_1 \
                      FLUX.1-Krea-dev_prompts.py:Flux_Krea_1

#-------------------------------------------------------------------

#8 HunyuanImage-2.1 (hunyuan2.1_reprompts.py) roda à parte, no ambiente
#  tencent_Hunyuan, depois dos quatro braços: veja ../compiler_all_.sh

echo "All files have been compiled."
