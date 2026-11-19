#!/bin/bash

# Roda os quatro braços, um compiler.sh de cada vez, e depois o
# HunyuanImage-2.1 dos quatro, até dois ao mesmo tempo (compiler_hunyuan.sh).
# Fica na mesma pasta que as pastas dos braços. Para rodar em segundo plano:
#   nohup bash compiler_all_.sh > compiler_all.log 2>&1 &
# O estado atual fica em progresso.txt (reescrito a cada 10 s) e, no log, um
# bloco de progresso a cada 10 min (PROGRESS_INTERVAL, em segundos).

cd "$(dirname "$0")" || exit 1
RESULTS=$PWD

export PROGRESS_FILE="$RESULTS/progresso.txt"
source ./progress.sh

BRACOS=("Without Reprompt" "Naive Appending" "LLMs Auditabilty" "Draw Auditability")

#-------------------------------------------------------------------
# 1. Modelos do diffusers: o compiler.sh de cada braço, um de cada vez

k=0
for braco in "${BRACOS[@]}"; do
    k=$((k + 1))
    if [ ! -f "$braco/compiler.sh" ]; then
        pg_log "$braco: compiler.sh não encontrado, braço pulado"
        continue
    fi
    pg_log "Fila, diffusers $k/${#BRACOS[@]}: $braco"
    PROGRESS_CONTEXT="Fila: diffusers $k/${#BRACOS[@]}" bash "$braco/compiler.sh"
done

#-------------------------------------------------------------------
# 2. HunyuanImage-2.1 dos quatro braços, até HY_PARALELO ao mesmo tempo (padrão: 2),
#    retomando dos checkpoints; ver compiler_hunyuan.sh

pg_log "Fila: HunyuanImage-2.1"
PROGRESS_CONTEXT="Fila: HunyuanImage-2.1" bash ./compiler_hunyuan.sh

pg_log "Todos os braços foram rodados."
