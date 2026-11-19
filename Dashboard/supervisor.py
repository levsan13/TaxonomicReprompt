"""
=============================================================================
supervisor.py - the analysis on the CPU while the queue renders, and the
analysis scripts once every simulation has ended
=============================================================================

Runs beside the generation queue, as its own process, and does two things:

1. While images are being rendered (live):
   - keeps `analyze_faces.py --extractors deepface` running on the CPU over the
     images that exist, new ones included (stage `vivo-extrair` of
     Analysis/run_analysis.sh). It appends to the same deepface.csv the final
     analysis resumes from, so nothing it does is thrown away, and writes its
     progress to progresso_extracao_vivo.txt, beside the progresso_extracao.txt
     of a run from a terminal. An extraction started outside the supervisor
     holds it only when the two would append to the same CSV: a run with
     --extractors vlm (EXTRATORES=vlm) leaves deepface.csv to the live one;
   - every --live-every seconds, when that CSV has new rows, redoes the tables
     and the figures on what has been read so far, in Analysis/output/live/
     (stages `vivo-tabelas`, `vivo-figuras`). They are partial by construction:
     the panel shows them, the paper does not use them.

2. When every simulation has ended - no queue or generation process for
   --grace seconds, every image on disk and in the HunyuanImage-2.1
   checkpoints, no script that ended in error - it stops the live extraction
   and runs the analysis as it is run by hand:
       INCLUIR_HUNYUAN=1 bash Analysis/run_analysis.sh tudo
   (extraction with DeepFace and the VLM, tables, figures).

It holds instead of guessing. A queue that stopped with images missing, a script
that ended with a non-zero code, or an analysis somebody armed from a terminal
(wait_pid.sh ... run_analysis.sh) each keep the final analysis from starting on
its own; the state file says which, and the panel's button (or the file
state/force_final.flag) runs it anyway.

State, for the panel and for `cat`:   Dashboard/state/supervisor.json
Log:                                  Dashboard/state/supervisor.log
Switches, as files in Dashboard/state/:
    auto_final.off     exists: do not start the final analysis automatically
    force_final.flag   exists: start the final analysis now (removed when read)
    stop.flag          exists: stop the children and exit (removed when read)

Usage, on the GPU host, from the repository root:
    nohup python Dashboard/supervisor.py > Dashboard/state/supervisor.out 2>&1 &
    python Dashboard/supervisor.py --once        # one pass, to see what it would do
Dashboard/run_dashboard.sh starts it together with the panel.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Sequence

# The repository has no root .gitignore: do not leave __pycache__ folders in Dashboard/ and Analysis/
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monitor  # noqa: E402

RUN_ANALYSIS = os.path.join("Analysis", "run_analysis.sh")
DEFAULT_COMMANDS = {
    "extract": ["bash", RUN_ANALYSIS, "vivo-extrair"],
    "tables": ["bash", RUN_ANALYSIS, "vivo-tabelas"],
    "figures": ["bash", RUN_ANALYSIS, "vivo-figuras"],
    "final": ["bash", RUN_ANALYSIS, "tudo"],
}
POSIX = os.name == "posix"


EXTRACTION_STAGES = ("tudo", "extrair", "vivo-extrair")
# what analyze_faces.py --extractors takes, and the CSV each one appends to in the extraction folder
EXTRACTOR_CSV = {"deepface": "deepface.csv", "vlm": "vlm.csv"}
EVERY_EXTRACTOR = frozenset(EXTRACTOR_CSV)


def analysis_stage(proc: monitor.Proc) -> str:
    """The stage a run_analysis.sh process was given (tudo when none)."""
    index = next(i for i, token in enumerate(proc.cmdline) if token.endswith("run_analysis.sh"))
    return proc.cmdline[index + 1] if len(proc.cmdline) > index + 1 else "tudo"


def writes_extraction(proc: monitor.Proc) -> bool:
    """Whether a process appends (or will append) to the extraction CSVs."""
    if proc.script == "analyze_faces.py":
        return not {"--check", "--dry-run"} & set(proc.cmdline)
    if proc.script == "run_analysis.sh":
        return analysis_stage(proc) in EXTRACTION_STAGES
    return proc.script == "wait_pid.sh"   # armed from a terminal: wait_pid.sh ... run_analysis.sh


def parse_extractors(text: Optional[str]) -> frozenset:
    return frozenset(n.strip() for n in (text or "").split(",") if n.strip())


def option(tokens: Sequence[str], name: str) -> Optional[str]:
    """The value of `name X` or `name=X` among the tokens; the last one wins, as in argparse."""
    value = None
    for i, token in enumerate(tokens):
        if token == name and i + 1 < len(tokens):
            value = tokens[i + 1]
        elif token.startswith(name + "="):
            value = token[len(name) + 1:]
    return value


def extractors_of(proc: monitor.Proc, procs: Sequence[monitor.Proc]) -> frozenset:
    """
    The extractors whose CSVs a process appends to, or will; all of them when that cannot be told.
    analyze_faces.py has them on its command line (--extractors; without it, all). A run_analysis.sh
    leaves it to the analyze_faces.py it started, which is listed on its own; before that child exists
    (and after it, during the tables) they are read from the variables the script was started with:
    EXTRA_EXTRAIR and EXTRATORES, or EXTRATORES_VIVO for vivo-extrair.
    """
    if not writes_extraction(proc):
        return frozenset()
    if proc.script == "analyze_faces.py":
        return parse_extractors(option(proc.cmdline, "--extractors")) or EVERY_EXTRACTOR
    if proc.script == "run_analysis.sh":
        below = monitor.descendants(procs, proc.pid)
        if any(p.script == "analyze_faces.py" for p in procs if p.pid in below):
            return frozenset()
        env = monitor.process_environ(proc.pid)
        if env is None:
            return EVERY_EXTRACTOR
        if analysis_stage(proc) == "vivo-extrair":
            return parse_extractors(env.get("EXTRATORES_VIVO")) or frozenset({"deepface"})
        return (parse_extractors(option(env.get("EXTRA_EXTRAIR", "").split(), "--extractors"))
                or parse_extractors(env.get("EXTRATORES")) or EVERY_EXTRACTOR)
    return EVERY_EXTRACTOR    # wait_pid.sh: what its command will extract is not known


def csv_names(extractors: frozenset) -> str:
    return " e ".join(EXTRACTOR_CSV[n] for n in EXTRACTOR_CSV if n in extractors)


def default_threads() -> int:
    """Half the cores for TensorFlow: the generation scripts need the rest (offload, PNG encoding)."""
    return max(2, (os.cpu_count() or 4) // 2)


class Child:
    """One command of the analysis, with its log."""

    def __init__(self, name: str, command: Sequence[str], log_path: str, env: Dict[str, str]):
        self.name, self.log_path = name, log_path
        self.started = time.time()
        self._log = open(log_path, "ab")
        self._log.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(command)} =====\n".encode())
        self._log.flush()
        # A process started with `nohup ... &` from a script has SIGINT ignored, and so would its
        # children: restore it, or stop() could not ask analyze_faces.py to finish its image.
        options = {"preexec_fn": lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)} if POSIX else {}
        self.proc = subprocess.Popen(list(command), cwd=monitor.REPO_ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=self._log, stderr=subprocess.STDOUT, **options)

    @property
    def pid(self) -> int:
        return self.proc.pid

    def poll(self) -> Optional[int]:
        code = self.proc.poll()
        if code is not None and not self._log.closed:
            self._log.close()
        return code

    def stop(self, patience: float = 120.0) -> Optional[int]:
        """Ask it to finish what is in flight (SIGINT, which analyze_faces.py honors), then insist."""
        if self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGINT) if POSIX else self.proc.terminate()
                self.proc.wait(timeout=patience)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            except OSError:
                pass
        return self.poll()


class Supervisor:
    def __init__(self, args, paths: monitor.Paths):
        self.args, self.paths = args, paths
        self.commands = dict(DEFAULT_COMMANDS)
        if args.commands:
            with open(args.commands, encoding="utf-8") as handle:
                self.commands.update(json.load(handle))
        self.children: Dict[str, Child] = {}
        self.started = time.time()
        self.quiet_since: Optional[float] = None    # since when no queue process has been seen
        self.external_seen = False                  # an analysis started outside this process
        self.extract_idle = 0                       # extractions in a row that read nothing new
        self.extract_next = 0.0                     # not before this time
        self.tables_next = 0.0
        self.tables_data: Optional[tuple] = None    # signature of the CSVs the last tables read
        previous = monitor.read_json(paths.supervisor_state)
        self.live = {"extraction": {"runs": 0}, "tables": {}}
        self.final = previous.get("final") or {}
        if self.final.get("ended") is None:
            self.final = {}                         # a final analysis cut short starts over
        self.phase, self.message, self.warnings = "live", "", []
        self.stopping = False

    # ------------------------------------------------------------------ helpers

    def log(self, message: str):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        try:
            with open(self.paths.supervisor_log, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass

    def flag(self, name: str, consume: bool = False) -> bool:
        path = os.path.join(self.paths.state, name)
        if not os.path.exists(path):
            return False
        if consume:
            try:
                os.remove(path)
            except OSError:
                pass
        return True

    def env(self, **extra: str) -> Dict[str, str]:
        env = dict(os.environ)
        env.update({"EXTRATORES_VIVO": self.args.live_extractors, "BOOTSTRAP_VIVO": str(self.args.live_bootstrap),
                    "NICE_VIVO": str(self.args.nice), "THREADS_VIVO": str(self.args.threads),
                    "TR_ANALYSIS_OUT": self.paths.analysis_out, "TR_RESULTS_ROOT": self.paths.results})
        env.update(extra)
        return env

    def start(self, name: str, command_key: str, log_name: str, **env: str) -> Child:
        child = Child(name, self.commands[command_key], os.path.join(self.paths.state, log_name), self.env(**env))
        self.children[name] = child
        return child

    def write_state(self, snapshot: Optional[dict] = None):
        state = {"pid": os.getpid(), "host": socket.gethostname(), "started": self.started,
                 "updated": time.time(), "phase": self.phase, "message": self.message,
                 "warnings": self.warnings, "auto_final": self.auto_final, "live": self.live,
                 "final": self.final, "quiet_since": self.quiet_since,
                 "settings": {"interval": self.args.interval, "grace": self.args.grace,
                              "live_every": self.args.live_every, "live_extractors": self.args.live_extractors,
                              "live_bootstrap": self.args.live_bootstrap, "nice": self.args.nice,
                              "threads": self.args.threads, "live": not self.args.no_live}}
        state.update(snapshot or {})
        tmp = self.paths.supervisor_state + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, ensure_ascii=False)
        os.replace(tmp, self.paths.supervisor_state)

    @property
    def auto_final(self) -> bool:
        return not self.args.no_auto_final and not self.flag("auto_final.off")

    # ------------------------------------------------------------------ live work

    def data_signature(self) -> tuple:
        out = []
        for name, path in monitor.extraction_files(self.paths).items():
            try:
                stat = os.stat(path)
                out.append((name, stat.st_mtime, stat.st_size))
            except OSError:
                pass
        return tuple(out)

    def tick_extraction(self, now: float, present: int, newest: float, hold: bool):
        """Poll the live extraction; start it again when there is something to read and nothing holds it."""
        info = self.live["extraction"]
        child = self.children.get("extraction")
        covered = monitor.extraction_coverage(os.path.join(self.paths.extraction, "deepface.csv"))["final"]
        info.update(read=covered, pending=max(0, present - covered))
        if child and hold and child.poll() is None:
            self.log(f"extração ao vivo: parando (PID {child.pid})")
            child.stop()
        if child:
            code = child.poll()
            if code is None:
                info.update(running=True, pid=child.pid, started=child.started)
                return
            del self.children["extraction"]
            gained = covered - info.get("read_at_start", 0)
            self.extract_idle = 0 if gained > 0 else self.extract_idle + 1
            # a run reads what existed when it began; pause before the next, longer (up to an hour)
            # after runs that found nothing new to read
            self.extract_next = now + min(3600.0, self.args.extract_pause * 2 ** min(self.extract_idle, 6))
            info.update(running=False, pid=None, ended=now, code=code, last_gain=gained)
            self.log(f"extração ao vivo: terminou (código {code}), {gained} imagens lidas nesta execução")
        info["running"] = False
        if hold or self.args.no_live or self.stopping or "final" in self.children:
            return
        # images without a row, or written since the last run began (re-rendered at the same path)
        todo = info["pending"] > 0 or newest > info.get("started", 0.0)
        if todo and now >= self.extract_next:
            child = self.start("extraction", "extract", "live_extraction.log", INCLUIR_HUNYUAN="1")
            info.update(running=True, pid=child.pid, started=child.started, read_at_start=covered,
                        runs=info.get("runs", 0) + 1)
            self.log(f"extração ao vivo: iniciada (PID {child.pid}), {info['pending']} imagens sem leitura")

    def tick_tables(self, now: float, allow_start: bool = True):
        info = self.live["tables"]
        child = self.children.get("tables")
        if child:
            code = child.poll()
            if code is None:
                info.update(running=True, pid=child.pid)
                return
            del self.children["tables"]
            step = info.get("step")
            if code == 0 and step == "tabelas":
                child = self.start("tables", "figures", "live_tables.log")
                info.update(step="figuras", pid=child.pid)
                return
            info.update(running=False, pid=None, ended=now, code=code, seconds=now - info.get("started", now))
            if code != 0:
                self.log(f"tabelas ao vivo: a etapa '{step}' terminou com código {code} (live_tables.log)")
        info["running"] = False
        if self.args.no_live or self.stopping or not allow_start:
            return
        signature = self.data_signature()
        if signature and signature != self.tables_data and now >= self.tables_next:
            child = self.start("tables", "tables", "live_tables.log")
            self.tables_data, self.tables_next = signature, now + self.args.live_every
            info.update(running=True, pid=child.pid, started=now, step="tabelas", code=None)

    # ------------------------------------------------------------------ final analysis

    def start_final(self, jobs: List[dict], forced: bool):
        for name in ("extraction", "tables"):
            child = self.children.pop(name, None)
            if child:
                self.log(f"parando '{name}' (PID {child.pid}) antes da análise final")
                child.stop()
        self.live["extraction"]["running"] = self.live["tables"]["running"] = False
        include = monitor.hunyuan_complete(jobs)
        log_name = f"final_{datetime.now():%Y%m%d_%H%M%S}.log"
        child = self.start("final", "final", log_name, INCLUIR_HUNYUAN="1" if include else "0")
        self.final = {"started": child.started, "ended": None, "code": None, "pid": child.pid,
                      "include_hunyuan": include, "forced": forced,
                      "log": os.path.join(self.paths.state, log_name)}
        self.phase = "final"
        self.log(f"análise final iniciada (PID {child.pid}): {' '.join(self.commands['final'])}, "
                 f"INCLUIR_HUNYUAN={'1' if include else '0'}{', forçada' if forced else ''}")

    # ------------------------------------------------------------------ one pass

    def tick(self) -> bool:
        """One pass. Returns False when there is nothing left to supervise."""
        now = time.time()
        if self.flag("stop.flag", consume=True):
            self.stopping = True
        procs = monitor.list_processes(self.paths)
        mine = monitor.descendants(procs, os.getpid())
        external = [p for p in procs if p.kind == "analysis" and p.pid not in mine and not p.foreign
                    and writes_extraction(p)]
        extracting = [p for p in external if not p.waiting]   # the armed ones are not reading images yet
        # only an extraction into the CSVs the live one writes holds it: a VLM-only run leaves deepface.csv alone
        live_extractors = parse_extractors(self.args.live_extractors)
        clashes = {p.pid: extractors_of(p, procs) & live_extractors for p in extracting}
        clashing = [p for p in extracting if clashes[p.pid]]
        scan = monitor.scan_corpus(self.paths.results)
        newest = float(scan.all_mtimes().max()) if scan.present() else 0.0
        jobs = monitor.build_jobs(self.paths, procs, scan, {}, now)
        alive = monitor.queue_alive(procs)
        self.quiet_since = None if alive else (self.quiet_since or now)
        complete = monitor.corpus_complete(jobs)
        troubled = [j for j in jobs if j["state"] in ("failed", "interrupted")]
        self.warnings = []
        if external:
            self.external_seen = True
            names = ", ".join(f"{p.script} (PID {p.pid})" for p in external)
            text = (f"Há uma análise iniciada fora do supervisor: {names}. Enquanto ela existir o supervisor não "
                    "inicia a análise final")
            if clashing:
                shared = frozenset().union(*(clashes[p.pid] for p in clashing))
                text += f", e não extrai ao mesmo tempo que ela (as duas gravariam {csv_names(shared)})"
            elif extracting:
                text += f"; ela não grava {csv_names(live_extractors)}, então a extração ao vivo continua"
            self.warnings.append(text + "; encerre-a (kill) se quiser que ele cuide disso.")
        for step, name in (("extraction", "extração ao vivo"), ("tables", "tabelas ao vivo")):
            last = self.live[step]
            if not last.get("running") and last.get("code") not in (None, 0):
                self.warnings.append(f"A última execução de '{name}' terminou com código {last['code']}; "
                                     f"veja live_{step}.log.")
        snapshot = {"queue_alive": alive,
                    "corpus": {"present": scan.present(), "expected": monitor.EXPECTED_IMAGES,
                               "complete": complete, "hunyuan_complete": monitor.hunyuan_complete(jobs)},
                    "external_analysis": [{"pid": p.pid, "command": p.command[:200],
                                           "holds_live": bool(clashes.get(p.pid))} for p in external]}
        self.live["extraction"]["held_by"] = [f"{p.script} (PID {p.pid})" for p in clashing]

        if self.stopping:
            for name, child in list(self.children.items()):
                self.log(f"parando '{name}' (PID {child.pid})")
                child.stop()
            if "final" in self.children and self.final.get("ended") is None:
                self.final.update(ended=time.time(), code=self.children["final"].poll(), interrupted=True)
            self.children.clear()
            self.live["extraction"]["running"] = self.live["tables"]["running"] = False
            self.phase, self.message = "stopped", "Supervisor encerrado a pedido."
            self.write_state(snapshot)
            return False

        final = self.children.get("final")
        if final:
            code = final.poll()
            if code is None:
                self.phase = "final"
                self.message = "Análise final em andamento: extração (DeepFace e VLM), tabelas e figuras."
            else:
                del self.children["final"]
                self.final.update(ended=now, code=code, pid=None)
                self.phase = "done" if code == 0 else "failed"
                self.message = ("Análise final concluída." if code == 0 else
                                f"A análise final terminou com código {code}; veja {os.path.basename(self.final['log'])}.")
                self.log(self.message)
        elif self.final.get("ended") is not None and self.final.get("code") == 0 \
                and newest <= self.final["started"] \
                and not self.flag("force_final.flag"):
            self.phase, self.message = "done", "Análise final concluída; nenhuma imagem nova desde então."
        elif self.flag("force_final.flag", consume=True):
            if extracting:
                self.message = "Análise final pedida, mas há uma extração externa rodando; nada foi iniciado."
            else:
                self.start_final(jobs, forced=True)
                self.message = "Análise final iniciada a pedido."
        else:
            quiet = (now - self.quiet_since) if self.quiet_since else 0.0
            missing = monitor.EXPECTED_IMAGES - scan.present()
            if alive:
                self.phase, self.message = "live", "Fila rodando: análise ao vivo na CPU."
            elif quiet < self.args.grace:
                self.phase = "live"
                self.message = (f"Nenhum processo da fila há {int(quiet)} s; esperando {int(self.args.grace)} s "
                                "para ter certeza de que ela terminou.")
            elif not complete:
                self.phase = "waiting"
                self.message = (f"Fila parada com o corpus incompleto (faltam {missing} imagens). A análise final "
                                "espera o corpus completo; a análise ao vivo continua.")
            elif troubled:
                self.phase = "waiting"
                self.message = ("Corpus completo no disco, mas " + ", ".join(
                    f"{j['arm']} · {j['architecture']}" for j in troubled[:4]) +
                    " não terminou com sucesso segundo o log da fila. Confira e use 'análise final agora'.")
            elif self.external_seen:
                self.phase = "waiting"
                self.message = ("Corpus completo. Uma análise foi iniciada fora do supervisor nesta sessão, "
                                "então ele não inicia outra sozinho.")
            elif not self.auto_final:
                self.phase, self.message = "waiting", "Corpus completo. A análise final automática está desligada."
            else:
                self.start_final(jobs, forced=False)
                self.message = "Todas as simulações terminaram: análise final iniciada."

        working = self.phase in ("live", "waiting", "final")
        if self.phase != "final":
            self.tick_extraction(now, scan.present(), newest, hold=bool(clashing) or not working)
        # the partial tables keep following the CSVs while the final extraction runs
        self.tick_tables(now, allow_start=working)
        self.write_state(snapshot)
        return self.phase not in ("done", "failed") or bool(self.children)

    def run(self) -> int:
        self.log(f"supervisor iniciado (PID {os.getpid()}); a cada {self.args.interval} s; "
                 f"análise final automática {'ligada' if self.auto_final else 'desligada'}")
        try:
            while self.tick():
                if self.args.once:
                    break
                until = time.time() + self.args.interval
                # in slices, so that a request to stop is answered within a second
                while time.time() < until and not self.stopping and not self.flag("stop.flag"):
                    time.sleep(min(1.0, self.args.interval))
        except KeyboardInterrupt:
            self.stopping = True
            self.tick()
        if self.args.once:
            for child in self.children.values():
                child.stop(patience=5)
        self.log(f"supervisor encerrado: {self.phase}. {self.message}")
        return 1 if self.phase == "failed" else 0


def other_instance(paths: monitor.Paths) -> Optional[int]:
    for p in monitor.list_processes(paths):
        if p.kind == "supervisor" and p.pid != os.getpid() and p.pid != os.getppid():
            return p.pid
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=30.0, help="seconds between passes (default 30)")
    ap.add_argument("--grace", type=float, default=180.0,
                    help="seconds without any queue process before the queue counts as ended (default 180)")
    ap.add_argument("--live-every", type=float, default=600.0,
                    help="seconds between two rounds of partial tables and figures (default 600)")
    ap.add_argument("--extract-pause", type=float, default=60.0,
                    help="seconds between the end of a live extraction and the next one (default 60; "
                         "doubled after each run that read nothing new)")
    ap.add_argument("--live-extractors", default="deepface",
                    help="extractors of the live analysis: deepface (CPU, default) or deepface,vlm")
    ap.add_argument("--live-bootstrap", type=int, default=1000,
                    help="bootstrap replicates of the partial tables (default 1000; the final ones use 10000)")
    ap.add_argument("--nice", type=int, default=15, help="niceness of the live analysis (default 15)")
    ap.add_argument("--threads", type=int, default=default_threads(),
                    help="TensorFlow threads of the live extraction (default: half the cores)")
    ap.add_argument("--no-live", action="store_true", help="no live analysis: only wait and run the final one")
    ap.add_argument("--no-auto-final", action="store_true",
                    help="never start the final analysis on its own (the flag file still does)")
    ap.add_argument("--once", action="store_true", help="one pass and exit")
    ap.add_argument("--commands", help="JSON {extract|tables|figures|final: [command...]} replacing the "
                                       "stages of Analysis/run_analysis.sh (tests)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    paths = monitor.Paths()
    monitor.ensure_state_dir(paths)
    other = other_instance(paths)
    if other:
        print(f"Já há um supervisor rodando (PID {other}); este não foi iniciado.", file=sys.stderr)
        return 1
    supervisor = Supervisor(args, paths)
    if POSIX:
        def on_term(_signum, _frame):
            supervisor.stopping = True
        signal.signal(signal.SIGTERM, on_term)
    return supervisor.run()


if __name__ == "__main__":
    sys.exit(main())
