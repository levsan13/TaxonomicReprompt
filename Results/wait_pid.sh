#!/bin/bash

# Uso: ./wait_pid.sh <PID>[,<PID>...] <comando> [argumentos...]
#
# Espera o processo <PID> terminar (com uma lista separada por vírgulas, todos
# eles) e então executa o comando.
#   - Vários argumentos: o comando roda exatamente como foi passado, cada
#     argumento inteiro, mesmo com espaços. De dentro da pasta de um braço:
#       ../wait_pid.sh 12345 bash compiler.sh
#   - Um único argumento: é lido como linha de comando do shell, o que permite
#     cd, &&, ; e redirecionamentos. De dentro de Results/:
#       ./wait_pid.sh 12345 "cd 'Naive Appending' && bash compiler.sh > compiler.log 2>&1"
#   - Vários processos: o comando só começa quando o último terminar. Os dois
#     FLUX do Draw Auditability, da raiz do repositório:
#       PIDS=$(pgrep -d, -f '^python FLUX\.1-(Krea-)?dev_prompts\.py'); ps -o pid,etime,args -p "$PIDS"
#       nohup bash Results/wait_pid.sh "$PIDS" "bash Analysis/run_analysis.sh tudo" > Analysis/analise.log 2>&1 &

if [ "$#" -lt 2 ]; then
    echo "Uso: $0 <PID>[,<PID>...] <comando> [argumentos...]" >&2
    exit 1
fi

IFS=', ' read -r -a PIDS <<< "$1"
shift

if [ "${#PIDS[@]}" -eq 0 ]; then
    echo "Nenhum PID informado (o pgrep não achou os processos?); nada foi executado." >&2
    exit 1
fi
for PID in "${PIDS[@]}"; do
    case $PID in
        ''|*[!0-9]*)
            echo "PID inválido: '$PID'" >&2
            exit 1
            ;;
    esac
done

# Confere o comando antes da espera, para um erro de digitação não aparecer só no fim dela
if [ "$#" -eq 1 ]; then
    if ! bash -n -c "$1"; then
        echo "Erro de sintaxe no comando: $1" >&2
        exit 1
    fi
elif ! command -v "$1" > /dev/null; then
    echo "Comando não encontrado ou sem permissão de execução: $1" >&2
    exit 127
fi

# Momento em que o processo começou (campo 22 de /proc/<PID>/stat), vazio se ele
# não existe ou já terminou (zumbi). Com ele, um PID reaproveitado por outro
# processo durante uma espera longa não é tomado pelo que se espera.
inicio() {
    local stat
    stat=$(cat "/proc/$1/stat" 2> /dev/null) || return 1
    stat=${stat##*) }   # tira "<pid> (<nome>) ": o nome pode ter espaços
    # shellcheck disable=SC2086
    set -- $stat        # $1 = estado (campo 3), ..., ${20} = início (campo 22)
    [ "$1" = Z ] && return 1
    echo "${20}"
}

# Um PID que não existe costuma ser erro de digitação; rodar o comando na hora
# poria duas tarefas na GPU ao mesmo tempo
declare -A INICIO
for PID in "${PIDS[@]}"; do
    if ! t=$(inicio "$PID"); then
        echo "Processo $PID não encontrado; nada foi executado." >&2
        exit 1
    fi
    INICIO[$PID]=$t
done

if [ "${#PIDS[@]}" -eq 1 ]; then
    echo "Aguardando o processo ${PIDS[0]} finalizar..."
else
    echo "Aguardando os processos ${PIDS[*]} finalizarem..."
fi

# Confere a cada 5 segundos, para não estressar a CPU
restantes=("${PIDS[@]}")
while :; do
    ainda=()
    for PID in "${restantes[@]}"; do
        if [ "$(inicio "$PID")" = "${INICIO[$PID]}" ]; then
            ainda+=("$PID")
        elif [ "${#PIDS[@]}" -gt 1 ]; then
            echo "[$(date '+%F %T')] Processo $PID encerrado."
        fi
    done
    restantes=("${ainda[@]}")
    [ "${#restantes[@]}" -eq 0 ] && break
    sleep 5
done

if [ "${#PIDS[@]}" -eq 1 ]; then
    echo "Processo ${PIDS[0]} encerrado. Iniciando próxima tarefa..."
else
    echo "[$(date '+%F %T')] Processos encerrados. Iniciando próxima tarefa..."
fi

# Executa o comando desejado. Com exec, ele assume o PID deste script,
# então um kill nesse PID encerra o comando, e não só a espera
if [ "$#" -eq 1 ]; then
    exec bash -c "$1"
else
    exec "$@"
fi
