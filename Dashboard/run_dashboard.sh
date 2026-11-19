#!/bin/bash

# Sobe o painel web (dashboard.py) e o supervisor da análise (supervisor.py) em
# segundo plano e mostra o link e as contas. Funciona de qualquer pasta.
#
# Nenhum dos dois mexe na fila de geração: ela pode já estar rodando, iniciada
# por nohup num terminal, e continua rodando se eles forem encerrados.
#
#   bash Dashboard/run_dashboard.sh           # sobe o que não estiver rodando e mostra link e contas
#   bash Dashboard/run_dashboard.sh estado    # o que está rodando, o link e as contas
#   bash Dashboard/run_dashboard.sh link      # reinicia só o painel, para um link público novo
#   bash Dashboard/run_dashboard.sh parar     # encerra o painel e o supervisor (a fila continua)
#
# O link público (https://....gradio.live) é um túnel do Gradio até este host e
# vale 1 semana; "link" cria outro. Por ele o painel sempre pede usuário e senha:
#   operador    vê tudo e pode iniciar e parar a fila e o supervisor
#   visitante   vê tudo e não muda nada
# As senhas são geradas na primeira vez e ficam em Dashboard/state/credentials.json,
# legível só pelo dono; "estado", num terminal, as mostra.
#
# Variáveis (padrão entre parênteses):
#   CONDA_SH (/home/ncdia/miniconda3/etc/profile.d/conda.sh)   CONDA_ENV (dashboard)
#   DASHBOARD_SHARE (1)        1 abre o link público; 0 só http://127.0.0.1:<porta>
#   DASHBOARD_PORT (7860)
#   DASHBOARD_PASSWORD, DASHBOARD_VIEWER_PASSWORD   senhas de operador e de visitante, se
#                              quiser escolhê-las
#   DASHBOARD_SUPERVISOR (1)   0 não inicia o supervisor
#   SUPERVISOR_ARGS            argumentos a mais para supervisor.py, ex.: "--threads 16"
#   DASHBOARD_ARGS             argumentos a mais para dashboard.py, ex.: "--refresh 15"
#
# O ambiente é o de environment-dashboard.yml (raiz do repositório):
#   bash install_envs.sh dashboard

cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
STATE="$ROOT/Dashboard/state"

CONDA_SH=${CONDA_SH:-/home/ncdia/miniconda3/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-dashboard}
DASHBOARD_SHARE=${DASHBOARD_SHARE:-1}
DASHBOARD_PORT=${DASHBOARD_PORT:-7860}
DASHBOARD_SUPERVISOR=${DASHBOARD_SUPERVISOR:-1}

# logs e senhas: só o dono lê
umask 077
# o repositório não tem .gitignore na raiz: sem pastas __pycache__ novas em Dashboard/ e Analysis/
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$STATE"
if [ ! -f "$STATE/.gitignore" ]; then
    printf '%s\n*\n' "# Written by Dashboard/*.py: logs, state, thumbnails and the password of the panel." > "$STATE/.gitignore"
fi

if [ -f "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    if ! conda activate "$CONDA_ENV"; then
        echo "Ambiente conda '$CONDA_ENV' não encontrado (bash install_envs.sh dashboard)." >&2
        exit 1
    fi
fi
PY=$(command -v python || command -v python3)
if ! "$PY" -c "import gradio" 2> /dev/null; then
    echo "Falta o gradio no ambiente em uso ($PY). Crie o ambiente: bash install_envs.sh dashboard" >&2
    exit 1
fi

controle() { "$PY" Dashboard/control.py "$@"; }

sobe_painel() {
    local opcoes=(--port "$DASHBOARD_PORT") pid i
    [ "$DASHBOARD_SHARE" = 1 ] && opcoes+=(--share)
    rm -f "$STATE/links.json"
    # shellcheck disable=SC2086
    nohup "$PY" Dashboard/dashboard.py "${opcoes[@]}" $DASHBOARD_ARGS >> "$STATE/dashboard.log" 2>&1 &
    pid=$!
    echo "Painel iniciando (PID $pid); o link público leva alguns segundos..."
    # o painel grava links.json quando está no ar, com ou sem link público
    for i in $(seq 1 120); do
        [ -f "$STATE/links.json" ] && return 0
        if ! kill -0 "$pid" 2> /dev/null; then
            echo "O painel não subiu. Fim do log (Dashboard/state/dashboard.log):" >&2
            tail -n 15 "$STATE/dashboard.log" >&2
            return 1
        fi
        sleep 1
    done
    echo "O painel ainda não respondeu depois de 2 minutos; veja Dashboard/state/dashboard.log" >&2
    return 1
}

iniciar() {
    if [ "$DASHBOARD_SUPERVISOR" = 1 ]; then
        # shellcheck disable=SC2086
        controle start-supervisor $SUPERVISOR_ARGS
    fi
    if controle dashboard-running; then
        echo "O painel já está rodando (para um link novo: bash Dashboard/run_dashboard.sh link)."
    else
        sobe_painel
    fi
    echo
    controle status
}

case "${1:-iniciar}" in
    iniciar) iniciar ;;
    estado)  controle status ;;
    link)    controle stop-dashboard; sleep 2; sobe_painel; echo; controle status ;;
    parar)   controle stop-dashboard; controle stop-supervisor; exit 0 ;;
    *) echo "Uso: bash Dashboard/run_dashboard.sh [iniciar|estado|link|parar]" >&2; exit 1 ;;
esac
