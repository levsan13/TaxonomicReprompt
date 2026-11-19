"""
=============================================================================
control.py - the few actions of the panel: start and stop the queue and the
supervisor, and the supervisor's switches
=============================================================================

Everything else in Dashboard/ observes; this module is what changes something.
Each function returns (ok, message) and the message is shown to the operator as
it is.

Whatever is started here is detached from the panel: closing the panel, or its
public link expiring, stops neither the queue nor the supervisor.

The queue is Results/compiler_fila.sh, compiler_all_.sh with the arms as
arguments. Starting it is refused while any queue or generation process exists:
the diffusers scripts restart from zero and overwrite the images of their arm,
so a second queue would both fight for the GPU and write over the first.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

# The repository has no root .gitignore: do not leave __pycache__ folders in Dashboard/ and Analysis/
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monitor  # noqa: E402

POSIX = os.name == "posix"


def spawn_detached(command: Sequence[str], log_path: str, cwd: str, env: Optional[Dict[str, str]] = None) -> int:
    """Start a command in its own session, output appended to a log; returns its PID."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    options = {"start_new_session": True} if POSIX else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(list(command), cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, **options)
    return proc.pid


def _terminate(pid: int) -> bool:
    try:
        if monitor.psutil:
            monitor.psutil.Process(pid).terminate()
        else:
            os.kill(pid, signal.SIGTERM)
        return True
    except Exception:   # already gone, or not ours to signal
        return False


def _kill(pid: int) -> None:
    try:
        if monitor.psutil:
            monitor.psutil.Process(pid).kill()
        else:
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except Exception:
        pass


# =============================================================================
# QUEUE
# =============================================================================

def overwrite_report(snapshot: monitor.Snapshot, diffusers: Sequence[str]) -> List[str]:
    """What starting the diffusers scripts of these arms would write over, one line per arm."""
    lines = []
    for arm in diffusers:
        present = sum(j["present"] for j in snapshot.jobs
                      if j["arm"] == arm and j["architecture"] != monitor.HUNYUAN)
        if present:
            lines.append(f"{arm}: {present} imagens dos sete modelos do diffusers serão regravadas do zero")
    return lines


def start_queue(snapshot: monitor.Snapshot, diffusers: Sequence[str], hunyuan: Sequence[str],
                parallel: int = 2) -> Tuple[bool, str]:
    paths = snapshot.paths
    diffusers = [a for a in monitor.ARMS if a in diffusers]
    hunyuan = [a for a in monitor.ARMS if a in hunyuan]
    if not diffusers and not hunyuan:
        return False, "Escolha ao menos um braço."
    script = os.path.join(paths.results, "compiler_fila.sh")
    if not os.path.isfile(script):
        return False, f"{script} não encontrado."
    # scripts of another copy of the project count too: they hold the same GPU
    busy = [p for p in monitor.list_processes(paths) if p.kind in ("queue", "generation")]
    if busy:
        return False, ("Já há uma fila ou um script de geração rodando (PID "
                       + ", ".join(str(p.pid) for p in busy[:6]) + "); nada foi iniciado.")
    command = ["bash", script]
    if diffusers:
        command += ["--diffusers", *diffusers]
    if hunyuan:
        command += ["--hunyuan", *hunyuan]
    log_path = os.path.join(paths.results, f"compiler_fila_{datetime.now():%Y%m%d_%H%M%S}.log")
    env = dict(os.environ, HY_PARALELO=str(max(1, min(3, int(parallel)))))
    pid = spawn_detached(command, log_path, paths.results, env)
    return True, (f"Fila iniciada (PID {pid}). Diffusers: {', '.join(diffusers) or 'nenhum'}; "
                  f"HunyuanImage-2.1: {', '.join(hunyuan) or 'nenhum'}. Log: {os.path.basename(log_path)}")


def stop_queue(paths: monitor.Paths) -> Tuple[bool, str]:
    """Queue scripts first, oldest first, so that none starts its next stage; then the generation scripts."""
    procs = [p for p in monitor.list_processes(paths) if not p.foreign]   # never those of another checkout
    queue = [p for p in procs if p.kind == "queue"]
    generation = [p for p in procs if p.kind == "generation"]
    if not queue and not generation:
        return False, "Não há fila nem script de geração rodando."
    stopped = [p.pid for p in queue if _terminate(p.pid)]
    time.sleep(1.0)
    stopped += [p.pid for p in generation if _terminate(p.pid)]
    time.sleep(2.0)
    left = [p.pid for p in monitor.list_processes(paths) if p.kind in ("queue", "generation") and not p.foreign]
    message = f"Sinal de término enviado a {len(stopped)} processo(s): {', '.join(map(str, stopped))}."
    if left:
        message += f" Ainda vivos: {', '.join(map(str, left))} (podem levar alguns segundos para sair)."
    return True, message


# =============================================================================
# SUPERVISOR
# =============================================================================

def start_supervisor(paths: monitor.Paths, extra: Sequence[str] = ()) -> Tuple[bool, str]:
    monitor.ensure_state_dir(paths)
    running = [p for p in monitor.list_processes(paths) if p.kind == "supervisor"]
    if running:
        return False, f"O supervisor já está rodando (PID {running[0].pid})."
    for stale in ("stop.flag",):
        try:
            os.remove(os.path.join(paths.state, stale))
        except OSError:
            pass
    command = [sys.executable, os.path.join(monitor.DASH_DIR, "supervisor.py"), *extra]
    pid = spawn_detached(command, os.path.join(paths.state, "supervisor.out"), monitor.REPO_ROOT)
    return True, f"Supervisor iniciado (PID {pid})."


def stop_supervisor(paths: monitor.Paths, patience: float = 150.0) -> Tuple[bool, str]:
    """Ask through the flag file, which also works where signals do not; insist after `patience` seconds."""
    running = [p for p in monitor.list_processes(paths) if p.kind == "supervisor"]
    if not running:
        return False, "O supervisor não está rodando."
    with open(os.path.join(paths.state, "stop.flag"), "w", encoding="utf-8") as handle:
        handle.write(datetime.now().isoformat(timespec="seconds"))
    deadline = time.time() + patience
    while time.time() < deadline:
        if not any(monitor.pid_alive(p.pid) for p in running):
            return True, "Supervisor encerrado; a extração em andamento terminou a imagem que estava lendo."
        time.sleep(1.0)
    for p in running:
        _terminate(p.pid)
    return True, "O supervisor não respondeu a tempo e recebeu o sinal de término."


def set_auto_final(paths: monitor.Paths, enabled: bool) -> Tuple[bool, str]:
    monitor.ensure_state_dir(paths)
    path = os.path.join(paths.state, "auto_final.off")
    if enabled:
        try:
            os.remove(path)
        except OSError:
            pass
        return True, "Análise final automática ligada: começa quando todas as simulações terminarem."
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(datetime.now().isoformat(timespec="seconds"))
    return True, "Análise final automática desligada."


def auto_final_enabled(paths: monitor.Paths) -> bool:
    return not os.path.exists(os.path.join(paths.state, "auto_final.off"))


def request_final(paths: monitor.Paths) -> Tuple[bool, str]:
    monitor.ensure_state_dir(paths)
    if not any(p.kind == "supervisor" for p in monitor.list_processes(paths)):
        return False, "O supervisor não está rodando; inicie-o primeiro."
    with open(os.path.join(paths.state, "force_final.flag"), "w", encoding="utf-8") as handle:
        handle.write(datetime.now().isoformat(timespec="seconds"))
    return True, "Pedido registrado: o supervisor inicia a análise final na próxima passada."


# =============================================================================
# THE PANEL ITSELF, AND A COMMAND LINE FOR run_dashboard.sh
# =============================================================================

def _is_tunnel(cmdline: Sequence[str]) -> bool:
    """Gradio's share tunnel: ~/.cache/huggingface/gradio/frpc/frpc_<os>_<arch>_v<version>."""
    return bool(cmdline) and os.path.basename(cmdline[0]).lower().startswith("frpc")


def _cwd(pid: int) -> str:
    if monitor.psutil:
        try:
            return monitor.psutil.Process(pid).cwd()
        except (monitor.psutil.Error, OSError):
            return ""
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return ""


def share_tunnels(panels: Sequence[int]) -> List[int]:
    """
    The frpc processes behind the public links of these panels (started by them), and those a panel
    stopped some other way left behind: orphaned (the parent is no longer a Python process, so the app
    that opened it is gone) and started from this copy of the project. Another project's tunnel is neither.
    """
    if monitor.psutil:
        procs = [monitor.Proc(p.info["pid"], p.info.get("ppid") or 0, list(p.info.get("cmdline") or []), "", 0.0)
                 for p in monitor.psutil.process_iter(["pid", "ppid", "cmdline"])]
    else:
        procs = [monitor.Proc(pid, ppid, cmdline, cwd, started)
                 for pid, ppid, cmdline, cwd, started in monitor._list_processes_proc()]
    command = {p.pid: p.cmdline for p in procs}
    started_by_panel = set()
    for pid in panels:
        started_by_panel |= monitor.descendants(procs, pid)
    found = []
    for p in procs:
        if not _is_tunnel(p.cmdline):
            continue
        parent = (command.get(p.ppid) or [""])[0]
        orphaned = not os.path.basename(parent).lower().startswith("python")
        cwd = p.cwd or _cwd(p.pid)
        if p.pid in started_by_panel or (orphaned and cwd and monitor._inside(cwd, monitor.REPO_ROOT)):
            found.append(p.pid)
    return found


def stop_dashboard(paths: monitor.Paths, patience: float = 5.0) -> Tuple[bool, str]:
    """
    The panel and the tunnel of its public link. Gradio closes the tunnel only at a normal exit: a SIGTERM
    ends Python without it, and the orphaned frpc goes on serving the old link, pointing at the port the
    next panel takes. So the tunnels are looked for while the panel is still their parent.
    """
    running = [p.pid for p in monitor.list_processes(paths) if p.kind == "dashboard" and p.pid != os.getpid()]
    tunnels = share_tunnels(running)
    if not running and not tunnels:
        return False, "O painel não está rodando."
    stopped = [pid for pid in running if _terminate(pid)]
    closed = [pid for pid in tunnels if _terminate(pid)]
    deadline = time.time() + patience
    while time.time() < deadline and any(monitor.pid_alive(pid) for pid in closed):
        time.sleep(0.25)
    for pid in closed:
        if monitor.pid_alive(pid):
            _kill(pid)
    tunnel = f"o túnel do link público (frpc, PID {', '.join(map(str, tunnels))})" if tunnels else ""
    if not running:
        return True, f"O painel não está rodando; encerrado {tunnel}, que um painel anterior deixou aberto."
    return True, (f"Painel encerrado (PID {', '.join(map(str, stopped))})" + (f" e {tunnel}" if tunnel else "")
                  + "; o link público deixa de funcionar.")


def status(paths: monitor.Paths, show_passwords: bool) -> str:
    """What is running, where the panel answers and with which accounts: for a terminal."""
    procs = monitor.list_processes(paths)
    lines = []
    queue = [p for p in procs if p.kind in ("queue", "generation") and not p.foreign]
    lines.append("Fila:        " + (f"rodando ({len(queue)} processo(s): "
                                    + ", ".join(sorted({p.script for p in queue})) + ")" if queue else "parada"))
    supervisor = [p for p in procs if p.kind == "supervisor"]
    state = monitor.read_json(paths.supervisor_state)
    lines.append("Supervisor:  " + (f"rodando (PID {supervisor[0].pid}) — {state.get('phase', '?')}: "
                                    f"{state.get('message', '')}" if supervisor else
                                    f"parado (último estado: {state.get('phase', 'nunca rodou')})"))
    dashboard = [p for p in procs if p.kind == "dashboard"]
    links = monitor.read_json(os.path.join(paths.state, "links.json"))
    if dashboard:
        current = links if links.get("pid") in {p.pid for p in dashboard} else {}
        lines.append(f"Painel:      rodando (PID {dashboard[0].pid})")
        lines.append(f"  local:     {current.get('local') or 'ainda subindo; veja Dashboard/state/dashboard.log'}")
        if current.get("public"):
            lines.append(f"  público:   {current['public']}   (criado em {current.get('started', '?')}; vale 1 semana)")
        elif current:
            lines.append("  público:   nenhum (painel iniciado sem --share, ou o túnel não abriu: veja o log)")
    else:
        lines.append("Painel:      parado")
    credentials = monitor.read_json(os.path.join(paths.state, "credentials.json"))
    if credentials:
        for user, role in (("operador", "inicia e para a fila e o supervisor"), ("visitante", "só leitura")):
            password = credentials.get(user, "?") if show_passwords else "(veja o arquivo)"
            lines.append(f"  conta:     {user} / {password}   ({role})")
        lines.append(f"  senhas em  {os.path.join(paths.state, 'credentials.json')}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Actions of the panel, from a terminal (Dashboard/run_dashboard.sh uses them).")
    ap.add_argument("action", choices=["status", "start-supervisor", "stop-supervisor", "stop-dashboard",
                                       "dashboard-running", "final-now", "auto-final-on", "auto-final-off"])
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="start-supervisor: arguments for supervisor.py")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    paths = monitor.Paths()
    monitor.ensure_state_dir(paths)
    if args.action == "status":
        print(status(paths, show_passwords=sys.stdout.isatty()))
        return 0
    if args.action == "dashboard-running":
        return 0 if any(p.kind == "dashboard" for p in monitor.list_processes(paths)) else 1
    actions = {"start-supervisor": lambda: start_supervisor(paths, args.extra),
               "stop-supervisor": lambda: stop_supervisor(paths),
               "stop-dashboard": lambda: stop_dashboard(paths),
               "final-now": lambda: request_final(paths),
               "auto-final-on": lambda: set_auto_final(paths, True),
               "auto-final-off": lambda: set_auto_final(paths, False)}
    ok, message = actions[args.action]()
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
