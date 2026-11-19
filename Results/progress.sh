#!/bin/bash
# Barras de progresso das filas de geração. Os compiler.sh e o compiler_all_.sh
# carregam este arquivo com source; ele não roda sozinho.
#
# O progresso é medido pelos arquivos que os scripts gravam:
#   - modelos do diffusers: PNGs gravados desde o início da etapa (esses scripts
#     sempre recomeçam do zero e sobrescrevem as imagens anteriores);
#   - HunyuanImage-2.1: seeds registradas no seeds.json, o checkpoint do qual o
#     script retoma.
# "restante" extrapola o ritmo medido até agora. Na linha do braço, que soma
# modelos de velocidades diferentes, é só uma estimativa.
#
# Variáveis opcionais:
#   PROGRESS_FILE      arquivo reescrito a cada atualização com o estado atual
#                      (padrão: progresso.txt na pasta onde a fila roda)
#   PROGRESS_TICK      segundos entre atualizações (padrão: 10); num terminal,
#                      o bloco é redesenhado a cada uma
#   PROGRESS_INTERVAL  segundos entre blocos de progresso quando a saída vai
#                      para um arquivo, como com nohup (padrão: 600)
#   PROGRESS_CONTEXT   prefixo do título dos blocos (o compiler_all_.sh usa
#                      para dizer em que ponto da fila está)

PROGRESS_FILE=${PROGRESS_FILE:-$PWD/progresso.txt}
PG_TICK=${PROGRESS_TICK:-10}
PG_STAMPS=()
trap 'rm -f "${PG_STAMPS[@]}"' EXIT

pg_log() { echo "[$(date '+%F %T')] $*"; }

pg_new_stamp() { # pg_new_stamp <variável>: arquivo de referência com a hora atual
    local f
    f=$(mktemp) || return 1
    PG_STAMPS+=("$f")
    printf -v "$1" '%s' "$f"
}

count_png_since() { # count_png_since <referência> <pasta>...: PNGs gravados depois da referência
    local ref=$1
    shift
    echo $(( $(find "$@" -name '*.png' -newer "$ref" 2>/dev/null | wc -l) ))
}

count_seeds() { # count_seeds <seeds.json>...: imagens registradas no checkpoint
    echo $(( $(cat "$@" 2>/dev/null | grep -Eo '"[0-9]+":' | wc -l) ))
}

fmt_time() { # fmt_time <segundos> -> [Nd ]HH:MM:SS
    local s=$1 d
    d=$((s / 86400))
    s=$((s % 86400))
    if [ "$d" -gt 0 ]; then
        printf '%dd %02d:%02d:%02d' "$d" $((s / 3600)) $((s % 3600 / 60)) $((s % 60))
    else
        printf '%02d:%02d:%02d' $((s / 3600)) $((s % 3600 / 60)) $((s % 60))
    fi
}

progress_line() { # progress_line <rótulo> <feitas> <total> <segundos decorridos> <feitas no início>
    local label=$1 done=$2 total=$3 elapsed=$4 start=$5 width=30 filled pct eta bar
    [ "$total" -gt 0 ] || total=1
    [ "$done" -gt "$total" ] && done=$total
    filled=$((done * width / total))
    pct=$((done * 1000 / total))
    if [ "$done" -ge "$total" ]; then
        eta="concluído"
    elif [ $((done - start)) -gt 0 ]; then
        eta="~$(fmt_time $(( (total - done) * elapsed / (done - start) )))"
    else
        eta="calculando..."
    fi
    bar=$(printf '%*s' "$filled" '' | tr ' ' '#')$(printf '%*s' $((width - filled)) '' | tr ' ' '-')
    printf '  %-26s [%s] %6d/%-6d %3d.%d%% | decorrido %s | restante %s\n' \
        "$label" "$bar" "$done" "$total" $((pct / 10)) $((pct % 10)) "$(fmt_time "$elapsed")" "$eta"
}

progress_reset() {
    PG_LABELS=()
    PG_TOTALS=()
    PG_T0=()
    PG_START=()
    PG_CMDS=()
}

# progress_add <rótulo> <total> <início (epoch)> <feitas no início> <comando de contagem> [args...]
progress_add() {
    PG_LABELS+=("$1")
    PG_TOTALS+=("$2")
    PG_T0+=("$3")
    PG_START+=("$4")
    shift 4
    PG_CMDS+=("$(printf '%q ' "$@")")
}

progress_block() { # progress_block <título>
    local i now
    now=$(date +%s)
    echo "[$(date '+%F %T')] $1"
    for i in "${!PG_LABELS[@]}"; do
        progress_line "${PG_LABELS[$i]}" "$(eval "${PG_CMDS[$i]}")" "${PG_TOTALS[$i]}" \
            $((now - PG_T0[i])) "${PG_START[$i]}"
    done
}

progress_wait() { # progress_wait <título> <pid>...: espera os processos mostrando o progresso
    local title=$1
    shift
    local interval=${PROGRESS_INTERVAL:-600} last now block pid alive lines=0 l
    last=$(date +%s)
    while :; do
        alive=0
        for pid in "$@"; do
            kill -0 "$pid" 2>/dev/null && alive=1
        done
        [ "$alive" -eq 1 ] || break
        sleep "$PG_TICK"
        block=$(progress_block "$title")
        printf '%s\n' "$block" > "$PROGRESS_FILE"
        now=$(date +%s)
        if [ -t 1 ]; then
            # Terminal: redesenha o bloco no mesmo lugar
            [ "$lines" -gt 0 ] && printf '\033[%dA' "$lines"
            while IFS= read -r l; do printf '%s\033[K\n' "$l"; done <<< "$block"
            lines=$(wc -l <<< "$block")
        elif [ $((now - last)) -ge "$interval" ]; then
            printf '%s\n' "$block"
            last=$now
        fi
    done
    block=$(progress_block "$title")
    printf '%s\n' "$block" > "$PROGRESS_FILE"
    if [ -t 1 ]; then
        [ "$lines" -gt 0 ] && printf '\033[%dA' "$lines"
        while IFS= read -r l; do printf '%s\033[K\n' "$l"; done <<< "$block"
    else
        printf '%s\n' "$block"
    fi
}

#-------------------------------------------------------------------
# Filas do diffusers (usadas pelos compiler.sh)
#
# Antes de arm_begin, o compiler.sh define:
#   IMAGENS  imagens que cada script gera
#   PASTAS   prefixos das pastas de saída ("" ou "dice_genereted/" "timeline_genereted/")

arm_begin() { # arm_begin <nome do braço> <número de modelos>
    ARM_NAME=$1
    ARM_MODELS=$2
    ARM_DIRS=()
    ARM_T0=$(date +%s)
    pg_new_stamp ARM_STAMP
    pg_log "$ARM_NAME: início ($ARM_MODELS modelos do diffusers, $IMAGENS imagens cada)"
}

# run_stage <título> <script.py:pasta do modelo>...
# Roda os scripts da etapa em paralelo, cada um com log em <script>.log, e espera
# todos, mostrando o progresso de cada modelo e do braço inteiro.
run_stage() {
    local title=$1
    shift
    local stamp t0 item script folder d i status
    local pids=() scripts=() dirs
    pg_new_stamp stamp
    t0=$(date +%s)
    progress_reset
    for item in "$@"; do
        script=${item%%:*}
        folder=${item#*:}
        dirs=()
        for d in "${PASTAS[@]}"; do
            dirs+=("$d$folder")
            ARM_DIRS+=("$d$folder")
        done
        nohup python "$script" > "${script%.py}.log" 2>&1 &
        pids+=($!)
        scripts+=("$script")
        pg_log "$ARM_NAME, $title: $script iniciado (log em ${script%.py}.log)"
        progress_add "${script%_prompts.py}" "$IMAGENS" "$t0" 0 count_png_since "$stamp" "${dirs[@]}"
    done
    progress_add "total, $ARM_MODELS modelos" $((IMAGENS * ARM_MODELS)) "$ARM_T0" 0 \
        count_png_since "$ARM_STAMP" "${ARM_DIRS[@]}"
    progress_wait "${PROGRESS_CONTEXT:+$PROGRESS_CONTEXT | }$ARM_NAME | $title" "${pids[@]}"
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}"
        status=$?
        pg_log "$ARM_NAME, $title: ${scripts[$i]} terminou (código de saída $status)"
    done
}
