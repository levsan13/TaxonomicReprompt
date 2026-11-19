#!/bin/bash

# Fila com os braços como argumentos: o compiler.sh de cada braço escolhido, um
# de cada vez, e depois o HunyuanImage-2.1 dos braços escolhidos, até dois ao
# mesmo tempo (compiler_hunyuan.sh). O compiler_all_.sh e o compiler_restante.sh
# são dois casos dela; o painel (Dashboard/dashboard.py) a usa para iniciar uma
# fila pelo navegador.
#
#   bash compiler_fila.sh --diffusers todos --hunyuan todos      # o mesmo que o compiler_all_.sh
#   bash compiler_fila.sh --diffusers "LLMs Auditabilty" "Draw Auditability" \
#                         --hunyuan todos                        # o mesmo que o compiler_restante.sh
#   bash compiler_fila.sh --hunyuan "Naive Appending"            # só o HunyuanImage-2.1 de um braço
#   bash compiler_fila.sh --listar --diffusers todos             # mostra o que rodaria e sai
#
# Os braços rodam na ordem em que são dados. Para rodar em segundo plano:
#   nohup bash compiler_fila.sh --diffusers todos --hunyuan todos > compiler_fila.log 2>&1 &
#
# ATENÇÃO: os scripts do diffusers recomeçam do zero e regravam as imagens do
# braço. Não inicie um braço que já está completo se não for para refazê-lo, nem
# duas filas ao mesmo tempo.
#
# O progresso é o mesmo das outras filas: progresso.txt (reescrito a cada 10 s)
# e um bloco no log a cada 10 min (PROGRESS_INTERVAL). HY_PARALELO e as outras
# variáveis do compiler_hunyuan.sh valem aqui.

cd "$(dirname "$0")" || exit 1
RESULTS=$PWD

TODOS=("Without Reprompt" "Naive Appending" "LLMs Auditabilty" "Draw Auditability")
DIFFUSERS=()
HUNYUAN=()
LISTAR=0
destino=""

uso() { awk 'NR > 2 && /^#/ { sub(/^# ?/, ""); print; next } NR > 2 { exit }' "$RESULTS/$(basename "$0")"; }

conhecido() { # conhecido <braço>
    local b
    for b in "${TODOS[@]}"; do [ "$b" = "$1" ] && return 0; done
    return 1
}

acrescenta() { # acrescenta <braço>: na lista em uso, sem repetir
    local b
    if [ "$destino" = diffusers ]; then
        for b in "${DIFFUSERS[@]}"; do [ "$b" = "$1" ] && return; done
        DIFFUSERS+=("$1")
    else
        for b in "${HUNYUAN[@]}"; do [ "$b" = "$1" ] && return; done
        HUNYUAN+=("$1")
    fi
}

for arg in "$@"; do
    case $arg in
        --diffusers) destino=diffusers ;;
        --hunyuan)   destino=hunyuan ;;
        --listar)    LISTAR=1 ;;
        -h|--help)   uso; exit 0 ;;
        *)
            if [ -z "$destino" ]; then
                echo "Diga antes a que fila o braço pertence: --diffusers ou --hunyuan (veio '$arg')." >&2
                exit 1
            fi
            if [ "$arg" = todos ]; then
                for b in "${TODOS[@]}"; do acrescenta "$b"; done
            elif conhecido "$arg"; then
                acrescenta "$arg"
            else
                echo "Braço desconhecido: '$arg'. Conhecidos: ${TODOS[*]/%/;} ou 'todos'." >&2
                exit 1
            fi
            ;;
    esac
done

if [ ${#DIFFUSERS[@]} -eq 0 ] && [ ${#HUNYUAN[@]} -eq 0 ]; then
    uso >&2
    exit 1
fi

if [ "$LISTAR" -eq 1 ]; then
    echo "Modelos do diffusers, um braço de cada vez (${#DIFFUSERS[@]}):"
    for b in "${DIFFUSERS[@]}"; do echo "  $b"; done
    echo "HunyuanImage-2.1, até ${HY_PARALELO:-2} ao mesmo tempo (${#HUNYUAN[@]}):"
    for b in "${HUNYUAN[@]}"; do echo "  $b"; done
    exit 0
fi

export PROGRESS_FILE="$RESULTS/progresso.txt"
source ./progress.sh

#-------------------------------------------------------------------
# 1. Modelos do diffusers: o compiler.sh de cada braço, um de cada vez

k=0
for braco in "${DIFFUSERS[@]}"; do
    k=$((k + 1))
    if [ ! -f "$braco/compiler.sh" ]; then
        pg_log "$braco: compiler.sh não encontrado, braço pulado"
        continue
    fi
    pg_log "Fila, diffusers $k/${#DIFFUSERS[@]}: $braco"
    PROGRESS_CONTEXT="Fila: diffusers $k/${#DIFFUSERS[@]}" bash "$braco/compiler.sh"
done

#-------------------------------------------------------------------
# 2. HunyuanImage-2.1 dos braços pedidos, retomando dos checkpoints; ver compiler_hunyuan.sh

if [ ${#HUNYUAN[@]} -gt 0 ]; then
    pg_log "Fila: HunyuanImage-2.1"
    PROGRESS_CONTEXT="Fila: HunyuanImage-2.1" bash ./compiler_hunyuan.sh "${HUNYUAN[@]}"
fi

pg_log "Fila concluída."
