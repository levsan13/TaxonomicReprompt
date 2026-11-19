#!/bin/bash

# Roda o HunyuanImage-2.1 dos braços com até HY_PARALELO execuções ao mesmo tempo
# (padrão: 2); quando um braço termina, o próximo da lista entra no lugar.
#
# Cada execução usa ~24 GB de VRAM e ~50 GB de RAM (o refiner). A RTX Pro 6000
# Blackwell tem 96 GB de VRAM e o servidor 186 GB de RAM, então é a RAM que
# limita: 3 execuções no máximo. Antes de iniciar cada braço, o script confere
# a RAM disponível e a VRAM livre e espera se não couber mais um.
#
# Uso (de qualquer pasta; o compiler_all_.sh e o compiler_restante.sh também o chamam):
#   nohup bash compiler_hunyuan.sh > compiler_hunyuan.log 2>&1 &
#   HY_PARALELO=3 bash compiler_hunyuan.sh                          # três ao mesmo tempo
#   bash compiler_hunyuan.sh "LLMs Auditabilty" "Draw Auditability"  # só esses braços
# Para parar tudo: pkill -f compiler_hunyuan.sh; pkill -f hunyuan2.1_
#
# Variáveis (padrão entre parênteses):
#   HY_PARALELO (2)        execuções simultâneas
#   HY_VRAM_GB (24)        VRAM de uma execução
#   HY_RAM_GB (50)         RAM de uma execução
#   HY_RAM_FOLGA_GB (16)   RAM que fica livre para o sistema
#   HY_INTERVALO (180)     segundos entre dois inícios, para os modelos não
#                          carregarem ao mesmo tempo
#   HY_MAX_TENTATIVAS (50), HY_ESPERA (60)   reinícios após queda (ver abaixo)

cd "$(dirname "$0")" || exit 1
RESULTS=$PWD

export PROGRESS_FILE=${PROGRESS_FILE:-"$RESULTS/progresso.txt"}
source ./progress.sh

source /home/ncdia/miniconda3/etc/profile.d/conda.sh
conda activate tencent_Hunyuan

HY_DIR="/home/ncdia/levy/Reprompt diffusion models/tecent_hunyuan"
# pasta que contém vae/, dit/ e text_encoder/ (ajuste com o resultado do find)
export HUNYUANIMAGE_V2_1_MODEL_ROOT="$HY_DIR/HunyuanImage/ckpts"

HY_PARALELO=${HY_PARALELO:-2}
HY_VRAM_GB=${HY_VRAM_GB:-24}
HY_RAM_GB=${HY_RAM_GB:-50}
HY_RAM_FOLGA_GB=${HY_RAM_FOLGA_GB:-16}
HY_INTERVALO=${HY_INTERVALO:-180}
# Depois de uma queda, o braço é reiniciado e retoma do checkpoint. Desiste após
# HY_MAX_TENTATIVAS reinícios, ou após 3 quedas seguidas sem imagem nova (erro
# que se repete, não queda ocasional).
HY_MAX_TENTATIVAS=${HY_MAX_TENTATIVAS:-50}
HY_ESPERA=${HY_ESPERA:-60}

# braço | script | imagens | checkpoints (seeds.json, separados por ":")
HUNYUAN=(
    "Without Reprompt|hunyuan2.1_original.py|800|hunyuanimage-v2.1-original/seeds.json"
    "Naive Appending|hunyuan2.1_naive.py|800|hunyuanimage-v2.1-naive/seeds.json"
    "LLMs Auditabilty|hunyuan2.1_reprompts.py|1600|dice_genereted/hunyuanimage-v2.1-reprompt/seeds.json:timeline_genereted/hunyuanimage-v2.1-reprompt/seeds.json"
    "Draw Auditability|hunyuan2.1_reprompts.py|1600|dice_genereted/hunyuanimage-v2.1-reprompt/seeds.json:timeline_genereted/hunyuanimage-v2.1-reprompt/seeds.json"
)

declare -A H_SCRIPT H_IMAGENS H_SEEDS
BRACOS=()
for item in "${HUNYUAN[@]}"; do
    IFS='|' read -r braco script imagens checkpoints <<< "$item"
    BRACOS+=("$braco")
    H_SCRIPT[$braco]=$script
    H_IMAGENS[$braco]=$imagens
    H_SEEDS[$braco]=$checkpoints
done
if [ $# -gt 0 ]; then
    for braco in "$@"; do
        [ -n "${H_SCRIPT[$braco]}" ] || { echo "Braço desconhecido: $braco" >&2; exit 1; }
    done
    BRACOS=("$@")
fi

seeds_de() { # seeds_de <braço>: caminhos dos checkpoints do braço, um por linha
    local f arquivos
    IFS=: read -ra arquivos <<< "${H_SEEDS[$1]}"
    for f in "${arquivos[@]}"; do echo "$RESULTS/$1/$f"; done
}

ram_livre_gb() { # MemAvailable (ou MemFree); sem /proc/meminfo, não limita
    local kb
    kb=$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo 2>/dev/null)
    [ -n "$kb" ] || kb=$(awk '/^MemFree:/ {print $2; exit}' /proc/meminfo 2>/dev/null)
    if [ -n "$kb" ]; then echo $((kb / 1048576)); else echo 999999; fi
}
vram_livre_gb() { # GPU 0; sem nvidia-smi, não limita
    if command -v nvidia-smi > /dev/null; then
        echo $(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0) / 1024 ))
    else
        echo 999999
    fi
}
cabe_mais_um() {
    [ $(( $(ram_livre_gb) - HY_RAM_FOLGA_GB )) -ge "$HY_RAM_GB" ] && [ "$(vram_livre_gb)" -ge "$HY_VRAM_GB" ]
}

#-------------------------------------------------------------------
# Antes de começar

# O cudaErrorLaunchTimeout ("the launch timed out and was terminated") só acontece
# quando o driver limita o tempo de cada kernel, o que ele faz na GPU que também
# desenha a tela. Execuções simultâneas na mesma GPU deixam cada kernel mais lento
# e o aproximam desse limite; os reinícios do checkpoint cobrem as quedas.
if command -v nvidia-smi > /dev/null; then
    while IFS=, read -r idx nome tela; do
        [[ $tela == *Enabled* ]] && pg_log "AVISO: a GPU $idx (${nome# }) também desenha a tela; o driver pode encerrar kernels longos (cudaErrorLaunchTimeout), e rodar $HY_PARALELO execuções ao mesmo tempo aumenta esse risco."
    done < <(nvidia-smi --query-gpu=index,name,display_active --format=csv,noheader)
    outros=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    [ -n "$outros" ] && pg_log "AVISO: outros processos já usam a GPU:" && echo "$outros"
fi

ram=$(( $(ram_livre_gb) - HY_RAM_FOLGA_GB ))
vram=$(vram_livre_gb)
cabem=$(( ram / HY_RAM_GB ))
[ $(( vram / HY_VRAM_GB )) -lt "$cabem" ] && cabem=$(( vram / HY_VRAM_GB ))
PARALELO=$HY_PARALELO
if [ "$cabem" -lt "$PARALELO" ]; then
    PARALELO=$(( cabem > 0 ? cabem : 1 ))
    pg_log "AVISO: RAM e VRAM livres comportam $cabem execução(ões) ($ram GB de RAM além da folga, $vram GB de VRAM); rodando $PARALELO em vez de $HY_PARALELO."
fi
pg_log "HunyuanImage-2.1: ${#BRACOS[@]} braço(s), até $PARALELO ao mesmo tempo."

#-------------------------------------------------------------------
# Um braço: roda o script até terminar, retomando do checkpoint após quedas

roda_braco() { # roda_braco <braço>
    local braco=$1
    local script=${H_SCRIPT[$1]} imagens=${H_IMAGENS[$1]}
    local seeds tentativa=0 sem_progresso=0 antes depois status
    mapfile -t seeds < <(seeds_de "$braco")
    if [ ! -f "$braco/$script" ]; then
        pg_log "$braco: $script não encontrado, braço pulado"
        return
    fi
    # link do código (só cria se ainda não existir)
    [ -e "$braco/HunyuanImage" ] || ln -s "$HY_DIR/HunyuanImage" "$braco/HunyuanImage"
    # O log acumula as execuções, para uma queda anterior continuar legível
    echo "===== $(date '+%F %T') compiler_hunyuan.sh =====" >> "$braco/HUNYUAN2_1.log"
    while :; do
        antes=$(count_seeds "${seeds[@]}")
        pg_log "$braco: $script iniciado, $antes/$imagens imagens já no checkpoint (log em $braco/HUNYUAN2_1.log)"
        (cd "$braco" && python "$script" >> HUNYUAN2_1.log 2>&1)
        status=$?
        depois=$(count_seeds "${seeds[@]}")
        if [ "$status" -eq 0 ]; then
            pg_log "$braco: $script terminou, $depois/$imagens imagens no checkpoint"
            return
        fi
        if [ "$depois" -gt "$antes" ]; then sem_progresso=0; else sem_progresso=$((sem_progresso + 1)); fi
        if [ "$sem_progresso" -ge 3 ] || [ "$tentativa" -ge "$HY_MAX_TENTATIVAS" ]; then
            pg_log "$braco: $script caiu (código $status) e não será reiniciado; veja $braco/HUNYUAN2_1.log"
            return
        fi
        tentativa=$((tentativa + 1))
        pg_log "$braco: $script caiu (código $status) depois de $((depois - antes)) imagens novas; retomando do checkpoint em $HY_ESPERA s (reinício $tentativa/$HY_MAX_TENTATIVAS)"
        sleep "$HY_ESPERA"
    done
}

#-------------------------------------------------------------------
# Fila: até PARALELO braços ao mesmo tempo, com o progresso de cada um e do total

HY_TOTAL=0
HY_TODOS=()
for braco in "${BRACOS[@]}"; do
    HY_TOTAL=$((HY_TOTAL + ${H_IMAGENS[$braco]}))
    mapfile -t s < <(seeds_de "$braco")
    HY_TODOS+=("${s[@]}")
done
HY_T0=$(date +%s)
HY_INICIO=$(count_seeds "${HY_TODOS[@]}")

declare -A ATIVO T_INICIO INICIO_SEEDS   # braço -> pid, hora de início, seeds no início
pendentes=("${BRACOS[@]}")
ultimo_inicio=0
esperando_memoria=0
intervalo_log=${PROGRESS_INTERVAL:-600}
ultimo_log=$(date +%s)
linhas=0

while [ ${#pendentes[@]} -gt 0 ] || [ ${#ATIVO[@]} -gt 0 ]; do
    agora=$(date +%s)
    if [ ${#pendentes[@]} -gt 0 ] && [ ${#ATIVO[@]} -lt "$PARALELO" ] &&
       [ $((agora - ultimo_inicio)) -ge "$HY_INTERVALO" ]; then
        if [ ${#ATIVO[@]} -gt 0 ] && ! cabe_mais_um; then
            [ "$esperando_memoria" -eq 1 ] || pg_log "Aguardando memória para iniciar ${pendentes[0]} (precisa de $HY_RAM_GB GB de RAM e $HY_VRAM_GB GB de VRAM livres)."
            esperando_memoria=1
        else
            braco=${pendentes[0]}
            pendentes=("${pendentes[@]:1}")
            mapfile -t s < <(seeds_de "$braco")
            T_INICIO[$braco]=$agora
            INICIO_SEEDS[$braco]=$(count_seeds "${s[@]}")
            roda_braco "$braco" &
            ATIVO[$braco]=$!
            ultimo_inicio=$agora
            esperando_memoria=0
        fi
    fi

    sleep "$PG_TICK"
    for braco in "${!ATIVO[@]}"; do
        if ! kill -0 "${ATIVO[$braco]}" 2>/dev/null; then
            wait "${ATIVO[$braco]}"
            unset "ATIVO[$braco]"
        fi
    done

    progress_reset
    for braco in "${BRACOS[@]}"; do
        [ -n "${ATIVO[$braco]}" ] || continue
        mapfile -t s < <(seeds_de "$braco")
        progress_add "$braco" "${H_IMAGENS[$braco]}" "${T_INICIO[$braco]}" "${INICIO_SEEDS[$braco]}" count_seeds "${s[@]}"
    done
    progress_add "Hunyuan, $HY_TOTAL imagens" "$HY_TOTAL" "$HY_T0" "$HY_INICIO" count_seeds "${HY_TODOS[@]}"
    bloco=$(progress_block "${PROGRESS_CONTEXT:+$PROGRESS_CONTEXT | }HunyuanImage-2.1: ${#ATIVO[@]} rodando, ${#pendentes[@]} na fila")
    printf '%s\n' "$bloco" > "$PROGRESS_FILE"
    agora=$(date +%s)
    if [ -t 1 ]; then
        # Terminal: redesenha o bloco no mesmo lugar
        [ "$linhas" -gt 0 ] && printf '\033[%dA\033[J' "$linhas"
        printf '%s\n' "$bloco"
        linhas=$(wc -l <<< "$bloco")
    elif [ $((agora - ultimo_log)) -ge "$intervalo_log" ]; then
        printf '%s\n' "$bloco"
        ultimo_log=$agora
    fi
done
[ -t 1 ] || printf '%s\n' "$bloco"

pg_log "HunyuanImage-2.1: todos os braços foram rodados."
