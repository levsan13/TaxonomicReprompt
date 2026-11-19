#!/bin/bash

# Continua a fila do compiler_all_.sh a partir do LLMs Auditabilty: pressupõe que
# os sete modelos do diffusers de Without Reprompt e de Naive Appending já foram
# rodados. Roda, com as mesmas barras de progresso:
#   1. o compiler.sh inteiro de LLMs Auditabilty e de Draw Auditability, um de
#      cada vez;
#   2. o HunyuanImage-2.1 dos quatro braços, até dois ao mesmo tempo e retomando
#      dos checkpoints (compiler_hunyuan.sh). Para rodá-lo só em alguns braços,
#      liste-os em BRACOS_HUNYUAN, abaixo.
# Cada script gera 100 imagens por célula (ni = 100): por modelo, 1600 nos dois
# braços de auditoria (2 políticas × 8 prompts × 100) e 800 nos outros dois.
# Para rodar em segundo plano:
#   nohup bash compiler_restante.sh > compiler_restante.log 2>&1 &
# Para começar só quando outro processo na GPU terminar (12345 = PID dele):
#   nohup bash wait_pid.sh 12345 "bash compiler_restante.sh > compiler_restante.log 2>&1" > wait.log 2>&1 &

cd "$(dirname "$0")" || exit 1
RESULTS=$PWD

export PROGRESS_FILE="$RESULTS/progresso.txt"
source ./progress.sh

BRACOS_DIFFUSERS=("LLMs Auditabilty" "Draw Auditability")
# Vazio: os quatro braços, na ordem do compiler_hunyuan.sh. Para só os de
# auditoria: BRACOS_HUNYUAN=("LLMs Auditabilty" "Draw Auditability")
BRACOS_HUNYUAN=()

#-------------------------------------------------------------------
# 1. Modelos do diffusers: o compiler.sh de cada braço, um de cada vez

k=0
for braco in "${BRACOS_DIFFUSERS[@]}"; do
    k=$((k + 1))
    pg_log "Fila, diffusers $k/${#BRACOS_DIFFUSERS[@]}: $braco"
    PROGRESS_CONTEXT="Fila: diffusers $k/${#BRACOS_DIFFUSERS[@]}" bash "$braco/compiler.sh"
done

#-------------------------------------------------------------------
# 2. HunyuanImage-2.1, até HY_PARALELO braços ao mesmo tempo (padrão: 2),
#    retomando dos checkpoints; ver compiler_hunyuan.sh

pg_log "Fila: HunyuanImage-2.1"
PROGRESS_CONTEXT="Fila: HunyuanImage-2.1" bash ./compiler_hunyuan.sh "${BRACOS_HUNYUAN[@]}"

pg_log "Fila concluída."
