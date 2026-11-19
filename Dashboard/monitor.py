"""
=============================================================================
monitor.py - the state of the queue, the corpus and the analysis, read from
disk and from the process table
=============================================================================

Shared by dashboard.py (the web panel) and supervisor.py (the live analysis).
Nothing here starts, stops or changes anything: every function observes. That
is what lets the panel attach to a queue that was started from a terminal
(nohup bash compiler_all_.sh ...) long before the panel existed.

What is read, and from where:

- Processes: the queue scripts (Results/compiler*.sh, wait_pid.sh), the
  generation scripts (python <model>_prompts.py, python hunyuan2.1_*.py, with
  the arm folder as working directory, as run_stage and compiler_hunyuan.sh
  start them) and the analysis (Analysis/*.py, run_analysis.sh).
- Images: the files <i>.png, i < 100, of every cell of Analysis/corpus.py, with
  their modification times. Progress of a running script is the number of its
  images written since the process started, which is what Results/progress.sh
  counts: the diffusers scripts restart from zero and overwrite, so the files
  already there say nothing about the current run.
- HunyuanImage-2.1: the seeds.json checkpoints its scripts resume from.
- Queue logs: the lines pg_log writes (script started, ended, exit code).
- Analysis: the extraction CSVs, the progress files of analyze_faces.py (a
  run from a terminal and the live one), the tables and figures under
  Analysis/output/, and the supervisor's state file.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DASH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DASH_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "Analysis"))
import corpus  # noqa: E402

try:
    import psutil
except ImportError:  # the /proc readers below cover Linux without it
    psutil = None

# =============================================================================
# PATHS
# =============================================================================


@dataclass(frozen=True)
class Paths:
    """Where everything lives; the environment variables are for tests."""
    results: str = os.environ.get("TR_RESULTS_ROOT", corpus.DEFAULT_RESULTS_ROOT)
    analysis_out: str = os.environ.get("TR_ANALYSIS_OUT", corpus.DEFAULT_OUTPUT)
    state: str = os.environ.get("TR_DASHBOARD_STATE", os.path.join(DASH_DIR, "state"))

    @property
    def extraction(self) -> str:
        return os.path.join(self.analysis_out, "extraction")

    @property
    def live(self) -> str:
        return os.path.join(self.analysis_out, "live")

    @property
    def logs(self) -> str:
        return os.path.join(self.analysis_out, "logs")

    @property
    def supervisor_state(self) -> str:
        return os.path.join(self.state, "supervisor.json")

    @property
    def supervisor_log(self) -> str:
        return os.path.join(self.state, "supervisor.log")


def ensure_state_dir(paths: Paths) -> str:
    """Create the state folder, kept out of git (logs, thumbnails, the password)."""
    os.makedirs(paths.state, exist_ok=True)
    marker = os.path.join(paths.state, ".gitignore")
    if not os.path.exists(marker):
        with open(marker, "w", encoding="utf-8") as handle:
            handle.write("# Written by Dashboard/*.py: logs, state, thumbnails and the panel's password.\n*\n")
    return paths.state


# =============================================================================
# THE QUEUE, AS DATA
# =============================================================================

ARMS = ["Without Reprompt", "Naive Appending", "LLMs Auditabilty", "Draw Auditability"]

# script, architecture, stage of the arm's compiler.sh (scripts of one stage run together)
DIFFUSERS_SCRIPTS = [
    ("Qwen_Image_2512_prompts.py", "Qwen-Image-2512", 1),
    ("stable_diffusion_prompts.py", "SD-3.5-large", 2),
    ("Z_Image_Turbo_prompts.py", "Z-Image-Turbo", 2),
    ("fibo_lite_prompts.py", "Fibo-lite", 2),
    ("Qwen_Image_prompts.py", "Qwen-Image", 3),
    ("FLUX.1-dev_prompts.py", "FLUX.1-dev", 4),
    ("FLUX.1-Krea-dev_prompts.py", "FLUX.1-Krea-dev", 4),
]
HUNYUAN = "HunyuanImage-2.1"
HUNYUAN_SCRIPTS = {
    "Without Reprompt": "hunyuan2.1_original.py",
    "Naive Appending": "hunyuan2.1_naive.py",
    "LLMs Auditabilty": "hunyuan2.1_reprompts.py",
    "Draw Auditability": "hunyuan2.1_reprompts.py",
}
GENERATION_SCRIPTS = {s for s, _a, _n in DIFFUSERS_SCRIPTS} | set(HUNYUAN_SCRIPTS.values())
ANALYSIS_SCRIPTS = {"run_analysis.sh", "analyze_faces.py", "process_results.py", "plot_results.py",
                    "check_duplicates.py", "validate_sauron_eye.py"}

# 100, as every generation script renders (ni); the variable is for the tests, which use tiny cells
IMAGES_PER_CELL = int(os.environ.get("TR_IMAGES_PER_CELL", corpus.IMAGES_PER_CELL))
CellKey = Tuple[str, str, str]   # condition code, architecture, prompt


def arm_conditions(arm: str) -> List[corpus.Condition]:
    return [c for c in corpus.CONDITIONS if c.arm == arm]


@dataclass(frozen=True)
class Job:
    """One generation script of one arm: what compiler.sh starts as `python <script>`."""
    arm: str
    script: str
    architecture: str
    stage: int            # 1-4 in the arm's compiler.sh; 5 for HunyuanImage-2.1, which runs after the arms

    @property
    def conditions(self) -> List[corpus.Condition]:
        return arm_conditions(self.arm)

    @property
    def expected(self) -> int:
        return len(self.conditions) * len(corpus.PROMPTS) * IMAGES_PER_CELL

    @property
    def cells(self) -> List[CellKey]:
        return [(c.code, self.architecture, p) for c in self.conditions for p in corpus.PROMPTS]

    @property
    def label(self) -> str:
        return f"{self.arm} · {self.architecture}"


def all_jobs() -> List[Job]:
    jobs = [Job(arm, script, arch, stage) for arm in ARMS for script, arch, stage in DIFFUSERS_SCRIPTS]
    jobs += [Job(arm, HUNYUAN_SCRIPTS[arm], HUNYUAN, 5) for arm in ARMS]
    return jobs


JOBS = all_jobs()
JOB_BY_KEY = {(j.arm, j.script): j for j in JOBS}
EXPECTED_IMAGES = len(corpus.CONDITIONS) * len(corpus.ALL_ARCHITECTURES) * len(corpus.PROMPTS) * IMAGES_PER_CELL

# =============================================================================
# PROCESSES
# =============================================================================


@dataclass
class Proc:
    pid: int
    ppid: int
    cmdline: List[str]
    cwd: str
    started: float        # epoch seconds
    kind: str = ""        # queue | generation | analysis | supervisor | dashboard
    script: str = ""      # the script that classified it
    arm: str = ""         # generation only
    waiting: bool = False  # wait_pid.sh that has not started its command yet
    foreign: bool = False  # runs from another copy of the project: it uses the machine, not this corpus

    @property
    def command(self) -> str:
        return " ".join(self.cmdline)


_SHELLS = {"bash", "sh", "dash", "zsh"}


def _script_token(cmdline: Sequence[str]) -> Tuple[str, int]:
    """The script an interpreter was given: ('FLUX.1-dev_prompts.py', index) or ('', -1)."""
    if not cmdline:
        return "", -1
    exe = os.path.basename(cmdline[0]).lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]
    if exe in _SHELLS:
        wanted = ".sh"
    elif exe.startswith("python"):
        wanted = ".py"
    else:
        return "", -1
    for i, token in enumerate(cmdline[1:8], start=1):
        if token.startswith("-"):
            if token in ("-c", "-m"):   # inline code or a module: not a script of ours
                return "", -1
            continue
        return (os.path.basename(token), i) if token.endswith(wanted) else ("", -1)
    return "", -1


def classify(cmdline: Sequence[str], cwd: str) -> Tuple[str, str, str, bool]:
    """(kind, script, arm, waiting) of a process, or ('', '', '', False) when it is not ours."""
    script, index = _script_token(cmdline)
    if not script:
        return "", "", "", False
    rest = " ".join(cmdline[index + 1:])
    if re.fullmatch(r"compiler.*\.sh", script):
        return "queue", script, "", False
    if script == "wait_pid.sh":
        if "run_analysis" in rest or "analyze_faces" in rest:
            return "analysis", script, "", True
        if "compiler" in rest or any(g in rest for g in GENERATION_SCRIPTS):
            return "queue", script, "", True
        return "", "", "", False
    if script in GENERATION_SCRIPTS:
        arm = os.path.basename(os.path.normpath(cwd)) if cwd else ""
        return "generation", script, arm if arm in ARMS else "", False
    if script in ANALYSIS_SCRIPTS:
        return "analysis", script, "", False
    if script in ("supervisor.py", "dashboard.py"):
        path = cmdline[index]
        folder = os.path.dirname(os.path.normpath(path if os.path.isabs(path) else os.path.join(cwd or "", path)))
        if os.path.normcase(folder) == os.path.normcase(DASH_DIR):
            return script[:-3], script, "", False
    return "", "", "", False


def _proc_boot_time() -> float:
    with open("/proc/stat", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("btime"):
                return float(line.split()[1])
    return 0.0


def _list_processes_proc() -> Iterable[Tuple[int, int, List[str], str, float]]:
    boot, ticks = _proc_boot_time(), os.sysconf("SC_CLK_TCK")
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        base = f"/proc/{name}"
        try:
            with open(f"{base}/cmdline", "rb") as handle:
                cmdline = [t.decode("utf-8", "replace") for t in handle.read().split(b"\0") if t]
            if not cmdline:
                continue
            with open(f"{base}/stat", encoding="utf-8", errors="replace") as handle:
                stat = handle.read()
            fields = stat[stat.rindex(")") + 2:].split()   # the name may hold spaces
            ppid, started = int(fields[1]), boot + float(fields[19]) / ticks
            try:
                cwd = os.readlink(f"{base}/cwd")
            except OSError:
                cwd = ""
            yield int(name), ppid, cmdline, cwd, started
        except (OSError, ValueError, IndexError):
            continue


def _list_processes_psutil() -> Iterable[Tuple[int, int, List[str], str, float]]:
    for p in psutil.process_iter(["pid", "ppid", "cmdline", "create_time"]):
        cmdline = p.info.get("cmdline") or []
        if not _script_token(cmdline)[0]:
            continue
        try:
            cwd = p.cwd()
        except (psutil.Error, OSError):
            cwd = ""
        yield p.info["pid"], p.info.get("ppid") or 0, list(cmdline), cwd, p.info.get("create_time") or 0.0


def _inside(path: str, folder: str) -> bool:
    path, folder = os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(folder))
    return path == folder or path.startswith(os.path.join(folder, ""))


def list_processes(paths: Optional[Paths] = None) -> List[Proc]:
    """
    Every process of the queue, the generation, the analysis and this panel. One whose working
    directory is outside this copy of the project (the folder that holds Results/) is marked
    `foreign`: a script with the same name started from another checkout is not this queue.
    """
    home = os.path.dirname(os.path.normpath((paths or Paths()).results))
    source = _list_processes_psutil() if psutil else _list_processes_proc()
    found = []
    for pid, ppid, cmdline, cwd, started in source:
        kind, script, arm, waiting = classify(cmdline, cwd)
        if kind:
            foreign = bool(cwd) and kind in ("queue", "generation", "analysis") and not _inside(cwd, home)
            found.append(Proc(pid, ppid, cmdline, cwd, started, kind, script, arm, waiting, foreign))
    return sorted(found, key=lambda p: p.started)


def descendants(procs: Sequence[Proc], root_pid: int) -> set:
    """PIDs among `procs` whose chain of parents (within `procs`) reaches root_pid."""
    parent = {p.pid: p.ppid for p in procs}
    out = set()
    for p in procs:
        pid, hops = p.pid, 0
        while pid in parent and hops < 32:
            pid, hops = parent[pid], hops + 1
            if pid == root_pid:
                out.add(p.pid)
                break
    return out


def pid_alive(pid: int) -> bool:
    if not pid:
        return False
    if psutil:
        try:
            return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            return False
    return os.path.exists(f"/proc/{pid}")


def process_environ(pid: int) -> Optional[Dict[str, str]]:
    """The variables a process was started with; None when they cannot be read (gone, another user)."""
    if psutil:
        try:
            return dict(psutil.Process(pid).environ())
        except (psutil.Error, OSError):
            return None
    try:
        with open(f"/proc/{pid}/environ", "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    out = {}
    for item in data.split(b"\0"):
        key, sep, value = item.partition(b"=")
        if sep:
            out[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    return out


def queue_alive(procs: Sequence[Proc]) -> bool:
    """Whether a queue or a generation script of this copy of the project is running."""
    return any(p.kind in ("queue", "generation") and not p.foreign for p in procs)


# =============================================================================
# GPU AND SYSTEM
# =============================================================================

def _nvidia_smi(args: List[str], timeout: float = 6.0) -> Optional[List[List[str]]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *args, "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return [[c.strip() for c in line.split(",")] for line in out.stdout.splitlines() if line.strip()]


def _float(text: str) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def gpu_status() -> dict:
    """{'gpus': [{index, name, util, mem_used, mem_total, temp, power}], 'apps': {pid: MiB}}; empty without nvidia-smi."""
    rows = _nvidia_smi(["--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"])
    if rows is None:
        return {"gpus": [], "apps": {}, "available": False}
    gpus = []
    for r in rows:
        if len(r) < 7:
            continue
        gpus.append({"index": r[0], "name": r[1], "util": _float(r[2]), "mem_used": _float(r[3]),
                     "mem_total": _float(r[4]), "temp": _float(r[5]), "power": _float(r[6])})
    apps = {}
    for r in _nvidia_smi(["--query-compute-apps=pid,used_memory"]) or []:
        if len(r) >= 2 and r[0].isdigit():
            apps[int(r[0])] = _float(r[1])
    return {"gpus": gpus, "apps": apps, "available": True}


def system_status(paths: Paths) -> dict:
    """RAM, CPU load and free disk where the images are written."""
    out = {"host": socket.gethostname(), "cpus": os.cpu_count() or 0}
    if psutil:
        vm = psutil.virtual_memory()
        out.update(ram_total=vm.total, ram_available=vm.available, cpu_percent=psutil.cpu_percent(interval=None))
    else:
        try:
            info = {}
            with open("/proc/meminfo", encoding="ascii") as handle:
                for line in handle:
                    key, value = line.split(":", 1)
                    info[key] = int(value.split()[0]) * 1024
            out.update(ram_total=info.get("MemTotal"), ram_available=info.get("MemAvailable", info.get("MemFree")))
        except (OSError, ValueError):
            pass
    try:
        out["load"] = os.getloadavg()[0]
    except (AttributeError, OSError):
        pass
    try:
        usage = shutil.disk_usage(paths.results if os.path.isdir(paths.results) else REPO_ROOT)
        out.update(disk_total=usage.total, disk_free=usage.free)
    except OSError:
        pass
    return out


# =============================================================================
# IMAGES ON DISK
# =============================================================================

_PNG = re.compile(r"(\d+)\.png$")


@dataclass
class CorpusScan:
    """Indices and modification times of the images 0..ni-1 of every cell."""
    results: str
    time: float
    ids: Dict[CellKey, np.ndarray] = field(default_factory=dict)
    mtimes: Dict[CellKey, np.ndarray] = field(default_factory=dict)

    def present(self, keys: Optional[Iterable[CellKey]] = None) -> int:
        keys = self.mtimes.keys() if keys is None else keys
        return int(sum(len(self.mtimes.get(k, ())) for k in keys))

    def since(self, keys: Iterable[CellKey], start: float) -> int:
        """Images of these cells written at or after `start`."""
        return int(sum(int((self.mtimes[k] >= start).sum()) for k in keys if k in self.mtimes))

    def span(self, keys: Iterable[CellKey]) -> Tuple[Optional[float], Optional[float]]:
        times = [self.mtimes[k] for k in keys if k in self.mtimes and len(self.mtimes[k])]
        if not times:
            return None, None
        return float(min(t.min() for t in times)), float(max(t.max() for t in times))

    def all_mtimes(self) -> np.ndarray:
        times = [t for t in self.mtimes.values() if len(t)]
        return np.concatenate(times) if times else np.zeros(0)

    def latest(self, n: int = 12, keys: Optional[Iterable[CellKey]] = None) -> List[dict]:
        """The n images written last: [{'path', 'mtime', 'condition', 'architecture', 'prompt', 'id'}]."""
        rows = []
        for key in (self.mtimes.keys() if keys is None else keys):
            times = self.mtimes.get(key)
            if times is None or not len(times):
                continue
            for j in np.argsort(times)[-n:]:
                rows.append((float(times[j]), key, int(self.ids[key][j])))
        rows.sort(reverse=True)
        out = []
        for mtime, (code, arch, prompt), i in rows[:n]:
            folder = corpus.cell_dir(self.results, corpus.CONDITION_BY_CODE[code], arch, prompt)
            out.append({"path": os.path.join(folder, f"{i}.png"), "mtime": mtime, "condition": code,
                        "architecture": arch, "prompt": prompt, "id": i})
        return out


def scan_corpus(results: str, ni: int = IMAGES_PER_CELL) -> CorpusScan:
    """One os.scandir per cell; files that are not <i>.png with i < ni are not even stat'ed."""
    scan = CorpusScan(results, time.time())
    for condition in corpus.CONDITIONS:
        for arch in corpus.ALL_ARCHITECTURES:
            for prompt in corpus.PROMPTS:
                folder = corpus.cell_dir(results, condition, arch, prompt)
                ids, times = [], []
                try:
                    with os.scandir(folder) as entries:
                        for entry in entries:
                            match = _PNG.fullmatch(entry.name)
                            if not match or int(match.group(1)) >= ni:
                                continue
                            try:
                                stat = entry.stat()
                            except OSError:
                                continue
                            if stat.st_size > 0:   # a file just created and still empty is not an image yet
                                ids.append(int(match.group(1)))
                                times.append(stat.st_mtime)
                except OSError:
                    pass
                key = (condition.code, arch, prompt)
                scan.ids[key] = np.asarray(ids, dtype=np.int32)
                scan.mtimes[key] = np.asarray(times, dtype=np.float64)
    return scan


# HunyuanImage-2.1 checkpoints, per arm (Results/compiler_hunyuan.sh)
def hunyuan_checkpoints(results: str, arm: str) -> List[str]:
    out = []
    for condition in arm_conditions(arm):
        parts = [results, arm]
        if condition.policy != "none":
            parts.append(f"{condition.policy}_genereted")
        out.append(os.path.join(*parts, corpus.HUNYUAN_FOLDERS[condition.code], "seeds.json"))
    return out


_SEED = re.compile(r'"\d+"\s*:')


def count_seeds(paths: Iterable[str], ni: Optional[int] = None) -> Optional[int]:
    """
    Images recorded in the checkpoints ({prompt: {image number: seed}}); None when no checkpoint
    exists. Only images 0..ni-1 count: a seeds.json left by a run at 500 per cell holds more, and
    counting them all (as count_seeds of progress.sh does) would read complete too early. A file
    caught half written falls back to counting every seed in its text.
    """
    ni = IMAGES_PER_CELL if ni is None else ni
    total, seen = 0, False
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                text = handle.read()
        except OSError:
            continue
        seen = True
        try:
            total += sum(1 for images in json.loads(text).values() if isinstance(images, dict)
                         for key in images if str(key).isdigit() and int(key) < ni)
        except (ValueError, AttributeError):
            total += len(_SEED.findall(text))
    return total if seen else None


# =============================================================================
# QUEUE LOGS
# =============================================================================

_TS = r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] "
_ARM = "(" + "|".join(re.escape(a) for a in ARMS) + ")"
_EVENTS = [
    ("start", re.compile(_TS + _ARM + r", etapa \d+/\d+: (\S+\.py) iniciado")),
    ("end", re.compile(_TS + _ARM + r", etapa \d+/\d+: (\S+\.py) terminou \(código de saída (\d+)\)")),
    ("start", re.compile(_TS + _ARM + r": (hunyuan\S+\.py) iniciado, (\d+)/\d+ imagens")),
    ("end_ok", re.compile(_TS + _ARM + r": (hunyuan\S+\.py) terminou, \d+/\d+ imagens")),
    ("end_fail", re.compile(_TS + _ARM + r": (hunyuan\S+\.py) caiu \(código (\d+)\) e não será reiniciado")),
    ("restart", re.compile(_TS + _ARM + r": (hunyuan\S+\.py) caiu \(código (\d+)\) depois de")),
]


def queue_log_files(results: str) -> List[str]:
    """Where the queues write pg_log lines: the redirections the scripts' own headers suggest."""
    found = set()
    for pattern in ("*.log", os.path.join("*", "compiler*.log"), os.path.join("*", "wait*.log")):
        found.update(glob.glob(os.path.join(results, pattern)))
    return sorted(found)


def _epoch(text: str) -> float:
    return time.mktime(time.strptime(text, "%Y-%m-%d %H:%M:%S"))


_LOG_CACHE: Dict[str, Tuple[Tuple[float, int], list]] = {}


def _log_events(path: str) -> list:
    try:
        stat = os.stat(path)
    except OSError:
        return []
    signature = (stat.st_mtime, stat.st_size)
    cached = _LOG_CACHE.get(path)
    if cached and cached[0] == signature:
        return cached[1]
    events = []
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if "] " not in line or ".py " not in line:
                    continue
                for name, pattern in _EVENTS:
                    match = pattern.match(line)
                    if match:
                        groups = match.groups()
                        code = int(groups[3]) if len(groups) > 3 and name != "start" else None
                        events.append((_epoch(groups[0]), name, groups[1], groups[2], code))
                        break
    except (OSError, ValueError):
        pass
    _LOG_CACHE[path] = (signature, events)
    return events


def job_history(results: str) -> Dict[Tuple[str, str], dict]:
    """Last start and what followed it, per (arm, script): {'start', 'end', 'code', 'restarts'}."""
    events = sorted(e for path in queue_log_files(results) for e in _log_events(path))
    history: Dict[Tuple[str, str], dict] = {}
    for when, name, arm, script, code in events:
        key = (arm, script)
        if name == "start":
            previous = history.get(key, {})
            # a Hunyuan restart starts again without ending: keep the first start of the series
            if previous and previous.get("end") is None and previous.get("restarts"):
                continue
            history[key] = {"start": when, "end": None, "code": None, "restarts": 0}
        elif key in history:
            if name == "restart":
                history[key]["restarts"] += 1
            else:
                history[key]["end"] = when
                history[key]["code"] = 0 if name == "end_ok" else code
    return history


# =============================================================================
# JOBS: PLAN + LOGS + PROCESSES + FILES
# =============================================================================

# state -> (icon, label); the icon and the label always travel together
JOB_STATES = {
    "running": ("▶", "rodando"),
    "done": ("✓", "concluído"),
    "present": ("✓", "imagens presentes"),
    "failed": ("✕", "falhou"),
    "interrupted": ("!", "interrompido"),
    "partial": ("◐", "incompleto"),
    "empty": ("–", "sem imagens"),
}


def build_jobs(paths: Paths, procs: Sequence[Proc], scan: CorpusScan, gpu: dict, now: float) -> List[dict]:
    history = job_history(paths.results)
    running = {(p.arm, p.script): p for p in procs if p.kind == "generation" and p.arm and not p.foreign}
    rows = []
    for job in JOBS:
        key = (job.arm, job.script)
        present = scan.present(job.cells)
        proc, past = running.get(key), history.get(key)
        hunyuan = job.architecture == HUNYUAN
        seeds = count_seeds(hunyuan_checkpoints(paths.results, job.arm)) if hunyuan else None
        row = {"arm": job.arm, "script": job.script, "architecture": job.architecture, "stage": job.stage,
               "expected": job.expected, "present": present, "seeds": seeds, "pid": None, "vram": None,
               "start": past["start"] if past else None, "end": past["end"] if past else None,
               "code": past["code"] if past else None, "restarts": past["restarts"] if past else 0,
               "elapsed": None, "eta": None, "fresh": None}
        oldest, newest = scan.span(job.cells)
        row.update(oldest=oldest, newest=newest)
        complete = (seeds if seeds is not None else present) >= job.expected and present >= job.expected
        if proc:
            fresh = scan.since(job.cells, proc.started)
            done = min(seeds, job.expected) if hunyuan and seeds is not None else fresh
            elapsed = max(0.0, now - proc.started)
            row.update(state="running", pid=proc.pid, vram=gpu.get("apps", {}).get(proc.pid), fresh=fresh,
                       done=done, elapsed=elapsed, start=proc.started, end=None, code=None,
                       eta=(job.expected - done) * elapsed / fresh if fresh > 0 and done < job.expected else None)
        else:
            row["done"] = min(seeds, job.expected) if hunyuan and seeds is not None else present
            if past and past["end"] is not None:
                row["state"] = "done" if past["code"] == 0 else "failed"
                row["elapsed"] = past["end"] - past["start"]
            elif past:
                row["state"] = "interrupted"
            elif complete:
                row["state"] = "present"
            else:
                row["state"] = "partial" if row["done"] else "empty"
        row["remaining"] = (0 if row["state"] in ("done", "present")
                            else max(0, job.expected - row["done"]))
        rows.append(row)
    return rows


# =============================================================================
# THROUGHPUT
# =============================================================================

def throughput(scan: CorpusScan, now: float, hours: int = 48) -> dict:
    """Images written per hour, from the files' own times: the disk is the history."""
    times = scan.all_mtimes()
    start = (int(now) // 3600 - hours + 1) * 3600
    edges = start + 3600 * np.arange(hours + 1)
    counts = np.histogram(times, bins=edges)[0] if len(times) else np.zeros(hours, dtype=int)
    last_hour = int((times >= now - 3600).sum()) if len(times) else 0
    return {"edges": edges[:-1].tolist(), "counts": [int(c) for c in counts], "last_hour": last_hour,
            "newest": float(times.max()) if len(times) else None}


# =============================================================================
# ANALYSIS
# =============================================================================

_COVERAGE_CACHE: Dict[str, Tuple[Tuple[float, int], dict]] = {}
FINAL_STATUSES = ("ok", "no_face", "response_error")
# The progress files of analyze_faces.py in the extraction folder: the one of a run from a terminal
# (or of the final analysis) and the one of the live extraction (run_analysis.sh vivo-extrair passes
# --progress-file), so that two runs at once, on different extractors, do not overwrite each other's
EXTRACTION_PROGRESS = (("progresso_extracao.txt", "extração (run_analysis.sh tudo/extrair)"),
                       ("progresso_extracao_vivo.txt", "extração ao vivo (supervisor)"))


def extraction_files(paths: Paths) -> Dict[str, str]:
    """name -> CSV written by analyze_faces.py (deepface.csv, vlm.csv, vlm_<model>.csv)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(paths.extraction, "*.csv"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name == "deepface" or name.startswith("vlm"):
            out[name] = path
    return out


def extraction_coverage(path: str) -> dict:
    """Last row of every image: {'images', 'final', 'status': {...}, 'cells': {(condition, architecture): n final}}."""
    try:
        stat = os.stat(path)
    except OSError:
        return {"images": 0, "final": 0, "status": {}, "cells": {}, "mtime": None}
    signature = (stat.st_mtime, stat.st_size)
    cached = _COVERAGE_CACHE.get(path)
    if cached and cached[0] == signature:
        return cached[1]
    import pandas as pd
    try:
        table = pd.read_csv(path, usecols=["image", "condition", "architecture", "status"], dtype=str,
                            on_bad_lines="skip")
    except (ValueError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return {"images": 0, "final": 0, "status": {}, "cells": {}, "mtime": stat.st_mtime}
    table = table.dropna(subset=["image", "status"]).drop_duplicates("image", keep="last")
    final = table[table["status"].isin(FINAL_STATUSES)]
    out = {"images": int(len(table)), "final": int(len(final)),
           "status": {str(k): int(v) for k, v in table["status"].value_counts().items()},
           "cells": {(str(c), str(a)): int(n) for (c, a), n in final.groupby(["condition", "architecture"]).size().items()},
           "mtime": stat.st_mtime}
    _COVERAGE_CACHE[path] = (signature, out)
    return out


def read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def read_text(path: str, max_bytes: int = 20000) -> str:
    try:
        with open(path, "rb") as handle:
            return handle.read(max_bytes).decode("utf-8", "replace")
    except OSError:
        return ""


def extraction_progress(paths: Paths) -> str:
    """Every progress block of analyze_faces.py, each under the name of its file; '' when none exists."""
    blocks = []
    for name, label in EXTRACTION_PROGRESS:
        text = read_text(os.path.join(paths.extraction, name)).strip("\n")
        if text:
            blocks.append(f"── {label} · {name}\n{text}")
    return "\n\n".join(blocks)


def tail(path: str, lines: int = 200, max_bytes: int = 256000) -> str:
    """The last lines of a log; a line redrawn with carriage returns (tqdm) keeps its last state."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            data = handle.read().decode("utf-8", "replace")
    except OSError:
        return ""
    out = []
    for line in data.replace("\r\n", "\n").split("\n")[-lines - 1:]:
        parts = [p for p in line.split("\r") if p.strip()]
        out.append(parts[-1] if parts else "")
    return "\n".join(out).strip("\n")


def supervisor_status(paths: Paths, procs: Sequence[Proc]) -> dict:
    """The supervisor's own state file, plus whether its process is really there."""
    state = read_json(paths.supervisor_state)
    alive = [p for p in procs if p.kind == "supervisor"]
    state["alive"] = bool(alive)
    state["live_pid"] = alive[0].pid if alive else None
    return state


def list_outputs(folder: str, extensions: Sequence[str]) -> List[str]:
    """Files under a folder of Analysis/output, as paths relative to it, forward slashes."""
    out = []
    for base, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith(tuple(extensions)):
                out.append(os.path.relpath(os.path.join(base, name), folder).replace(os.sep, "/"))
    return sorted(out)


def log_catalog(paths: Paths) -> Dict[str, str]:
    """label -> path of every log the panel may show. The panel reads no other file by name."""
    catalog: Dict[str, str] = {}

    def add(group: str, path: str, name: Optional[str] = None):
        if os.path.isfile(path):
            catalog[f"{group} · {name or os.path.basename(path)}"] = path

    for path in queue_log_files(paths.results):
        add("fila", path, os.path.relpath(path, paths.results).replace(os.sep, "/"))
    progress = os.path.join(paths.results, "progresso.txt")
    add("fila", progress)
    for arm in ARMS:
        for script, _arch, _stage in DIFFUSERS_SCRIPTS:
            add("geração", os.path.join(paths.results, arm, script[:-3] + ".log"), f"{arm}/{script[:-3]}.log")
        add("geração", os.path.join(paths.results, arm, "HUNYUAN2_1.log"), f"{arm}/HUNYUAN2_1.log")
    add("análise", paths.supervisor_log)
    for name, _label in EXTRACTION_PROGRESS:
        add("análise", os.path.join(paths.extraction, name))
    add("análise", os.path.join(os.path.dirname(paths.analysis_out), "analise.log"))
    recent = sorted(glob.glob(os.path.join(paths.logs, "*.log")), key=os.path.getmtime, reverse=True)
    for path in recent[:30]:
        add("análise", path)
    add("painel", os.path.join(paths.state, "dashboard.log"))
    return catalog


# =============================================================================
# SNAPSHOT
# =============================================================================

@dataclass
class Snapshot:
    time: float
    paths: Paths
    procs: List[Proc]
    gpu: dict
    system: dict
    scan: CorpusScan
    jobs: List[dict]
    rate: dict
    coverage: Dict[str, dict]
    supervisor: dict
    progress_text: str
    extraction_text: str
    alerts: List[Tuple[str, str]]   # (level, text); level: critical | serious | warning | info

    @property
    def queue_alive(self) -> bool:
        return queue_alive(self.procs)

    @property
    def present(self) -> int:
        return self.scan.present()

    @property
    def remaining(self) -> int:
        return int(sum(j["remaining"] for j in self.jobs))

    @property
    def eta(self) -> Optional[float]:
        """Seconds until the queue ends at the pace of the last hour: a rough figure."""
        if not self.queue_alive or self.rate["last_hour"] <= 0 or self.remaining <= 0:
            return None
        return self.remaining * 3600.0 / self.rate["last_hour"]


def corpus_complete(jobs: Sequence[dict]) -> bool:
    """Every image of every job is on disk and, for HunyuanImage-2.1, in its checkpoint."""
    return all(j["present"] >= j["expected"] and (j["seeds"] is None or j["seeds"] >= j["expected"])
               for j in jobs)


def hunyuan_complete(jobs: Sequence[dict]) -> bool:
    return corpus_complete([j for j in jobs if j["architecture"] == HUNYUAN])


def fmt_duration(seconds: Optional[float]) -> str:
    return "–" if seconds is None else fmt_time(seconds)


def fmt_time(seconds: float) -> str:
    """[Nd ]HH:MM:SS, as Results/progress.sh writes it."""
    s = int(max(0, seconds))
    days, s = divmod(s, 86400)
    clock = f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{days}d {clock}" if days else clock


def build_alerts(paths: Paths, procs: Sequence[Proc], jobs: Sequence[dict], rate: dict, system: dict,
                 gpu: dict, supervisor: dict, now: float) -> List[Tuple[str, str]]:
    alerts: List[Tuple[str, str]] = []
    alive = queue_alive(procs)
    for job in jobs:
        name = f"{job['arm']} · {job['architecture']}"
        if job["state"] == "failed":
            alerts.append(("critical", f"{name} terminou com código de saída {job['code']} "
                                       f"({job['present']}/{job['expected']} imagens no disco)."))
        elif job["state"] == "interrupted" and not alive:
            alerts.append(("serious", f"{name} foi iniciado e não registrou o fim; não há processo dele rodando."))
        if job["restarts"]:
            alerts.append(("info", f"{name} caiu e foi retomado do checkpoint {job['restarts']} vez(es)."))
    foreign = [p for p in procs if p.foreign and p.kind in ("queue", "generation")]
    if foreign:
        alerts.append(("info", "Há scripts de outra cópia do projeto usando a máquina: " + ", ".join(
            f"{p.script} (PID {p.pid}, em {p.cwd})" for p in foreign[:4]) + "."))
    generating = [p for p in procs if p.kind == "generation" and not p.foreign]
    if generating:
        last = max([rate["newest"] or 0.0] + [p.started for p in generating])
        if now - last > 1800:
            alerts.append(("warning", f"Há scripts de geração rodando, mas nenhuma imagem nova há "
                                      f"{fmt_time(now - last)}."))
    missing = EXPECTED_IMAGES - sum(j["present"] for j in jobs)
    if not alive and missing > 0:
        alerts.append(("warning", f"Nenhuma fila rodando e faltam {missing:,} imagens no corpus.".replace(",", ".")))
    if not supervisor.get("alive"):
        alerts.append(("info", "O supervisor da análise não está rodando: sem análise ao vivo e sem análise "
                               "final automática."))
    if supervisor.get("alive") and supervisor.get("phase") == "waiting" and supervisor.get("message"):
        alerts.append(("warning", "Análise final em espera. " + str(supervisor["message"])))
    final = supervisor.get("final") or {}
    if final.get("code") not in (None, 0):
        alerts.append(("critical", f"A análise final terminou com código {final['code']}; veja o log "
                                   f"{os.path.basename(str(final.get('log', '')))}."))
    for warning in supervisor.get("warnings") or []:
        alerts.append(("warning", str(warning)))
    free = system.get("disk_free")
    if free is not None and free < 50e9:
        alerts.append(("critical" if free < 10e9 else "serious",
                       f"Restam {free / 1e9:.0f} GB livres no disco das imagens."))
    available = system.get("ram_available")
    if available is not None and available < 16e9:
        alerts.append(("warning", f"Só {available / 1e9:.0f} GB de RAM disponíveis."))
    for g in gpu.get("gpus", []):
        if g.get("temp") is not None and g["temp"] >= 88:
            alerts.append(("serious", f"GPU {g['index']} a {g['temp']:.0f} °C."))
    return alerts


def collect(paths: Paths, scan: Optional[CorpusScan] = None) -> Snapshot:
    """Read everything once. Pass a recent `scan` to skip walking the image folders again."""
    now = time.time()
    procs = list_processes(paths)
    gpu = gpu_status()
    system = system_status(paths)
    scan = scan or scan_corpus(paths.results)
    jobs = build_jobs(paths, procs, scan, gpu, now)
    rate = throughput(scan, now)
    coverage = {name: extraction_coverage(path) for name, path in extraction_files(paths).items()}
    supervisor = supervisor_status(paths, procs)
    alerts = build_alerts(paths, procs, jobs, rate, system, gpu, supervisor, now)
    return Snapshot(now, paths, procs, gpu, system, scan, jobs, rate, coverage, supervisor,
                    read_text(os.path.join(paths.results, "progresso.txt")),
                    extraction_progress(paths), alerts)


def describe(snapshot: Snapshot) -> str:
    """A text summary, for a terminal: python Dashboard/monitor.py"""
    lines = [f"[{datetime.fromtimestamp(snapshot.time):%Y-%m-%d %H:%M:%S}] {snapshot.system.get('host', '')}",
             f"imagens no disco: {snapshot.present}/{EXPECTED_IMAGES} | última hora: {snapshot.rate['last_hour']} "
             f"| fila {'rodando' if snapshot.queue_alive else 'parada'}"]
    for job in snapshot.jobs:
        if job["state"] == "running":
            lines.append(f"  rodando  {job['arm']} · {job['architecture']}: {job['done']}/{job['expected']} "
                         f"| decorrido {fmt_duration(job['elapsed'])} | restante {fmt_duration(job['eta'])} "
                         f"| pid {job['pid']}")
    for name, cov in snapshot.coverage.items():
        lines.append(f"  extração {name}: {cov['final']} imagens com linha final")
    for level, text in snapshot.alerts:
        lines.append(f"  [{level}] {text}")
    return "\n".join(lines)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(describe(collect(Paths())))
