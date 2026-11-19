"""
=============================================================================
test_dashboard.py - checks of Dashboard/: the monitor, the supervisor, the
actions and the panel
=============================================================================

    python Dashboard/test_dashboard.py          # exits non-zero on a failure

Everything runs on a synthetic tree in a temporary folder: tiny PNGs in the real
layout (3 images per cell instead of 100), stand-ins for the generation scripts
(a `python FLUX.1-dev_prompts.py` that only sleeps, started from the arm folder
as run_stage starts the real one), a queue log written the way pg_log writes it,
and stand-ins for the four stages of Analysis/run_analysis.sh and for Gradio's
tunnel binary (frpc). Nothing touches Results/ or Analysis/output/, no GPU is used
and no public link is opened.

What it covers:
 1. which processes are taken for the queue, the generation and the analysis
 2. the queue log read back as starts, ends, exit codes and restarts
 3. images counted on disk, since a moment, per hour
 4. the state of every script: running, done, failed, interrupted, incomplete
 5. the views: every one renders, and text read from files is escaped
 6. the supervisor from the first pass to the final analysis, and what holds it
 7. the actions: what is refused, what is stopped, which tunnels stop-dashboard takes
 8. the panel: accounts, what the read-only account may do, which files it serves,
    and its tunnel ended with it

TR_KEEP_TEST_OUTPUT=1 keeps the temporary folder for a look.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

WORK = tempfile.mkdtemp(prefix="trd_")
ROOT = os.path.join(WORK, "repo", "Results")
os.environ.update(TR_RESULTS_ROOT=ROOT, TR_ANALYSIS_OUT=os.path.join(WORK, "repo", "Analysis", "output"),
                  TR_DASHBOARD_STATE=os.path.join(WORK, "state"), TR_IMAGES_PER_CELL="3",
                  GRADIO_ANALYTICS_ENABLED="False", PYTHONDONTWRITEBYTECODE="1")

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import control  # noqa: E402
import monitor  # noqa: E402
import supervisor  # noqa: E402
import views  # noqa: E402
from monitor import corpus  # noqa: E402

PATHS = monitor.Paths()
NI = monitor.IMAGES_PER_CELL
FAILURES = []
STARTED = []          # every process the tests start, so that none outlives them
LOOSE = []            # PIDs of those started in the background by a shell, which no Popen holds


def check(ok, what):
    print(f"   {'ok    ' if ok else 'FALHOU'} {what}")
    if not ok:
        FAILURES.append(what)


def wait_for(condition, timeout=40.0, step=0.25):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(step)
    return condition()


def spawn(command, cwd, **kwargs):
    proc = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, **kwargs)
    STARTED.append(proc)
    return proc


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


# A valid 1x1 PNG; the monitor only counts and dates the files
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415408d763f8"
                    "cfc000000301010018dd8db00000000049454e44ae426082")


def write_image(key, index, mtime=None):
    code, arch, prompt = key
    folder = corpus.cell_dir(ROOT, corpus.CONDITION_BY_CODE[code], arch, prompt)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{index}.png")
    with open(path, "wb") as handle:
        handle.write(PNG)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def stamp(seconds_ago):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - seconds_ago))


def job(jobs, arm, architecture):
    return next(j for j in jobs if j["arm"] == arm and j["architecture"] == architecture)


def snapshot():
    return monitor.collect(PATHS)


# =============================================================================
# THE SYNTHETIC TREE
# =============================================================================

DRAW = "Draw Auditability"


def make_tree():
    """
    Arms 1-3 complete, long ago. Draw Auditability: five models complete, the two FLUX with the files
    of an earlier corpus (to be rewritten). HunyuanImage-2.1: the first arm half done, with its checkpoint.
    """
    now = time.time()
    for condition in corpus.CONDITIONS:
        for arch in corpus.ALL_ARCHITECTURES:
            for prompt in corpus.PROMPTS:
                key = (condition.code, arch, prompt)
                os.makedirs(corpus.cell_dir(ROOT, condition, arch, prompt), exist_ok=True)
                if arch == monitor.HUNYUAN:
                    if condition.code == "C1" and corpus.PROMPTS.index(prompt) < 4:
                        for i in range(NI):
                            write_image(key, i, now - 5 * 86400)
                    continue
                age = 20 * 86400 if (condition.arm == DRAW and arch.startswith("FLUX")) else 3 * 86400
                for i in range(NI):
                    write_image(key, i, now - age)
    seeds = {p: {str(i): 7 for i in range(NI)} for p in corpus.PROMPTS[:4]}
    with open(monitor.hunyuan_checkpoints(ROOT, "Without Reprompt")[0], "w", encoding="utf-8") as handle:
        json.dump(seeds, handle, indent=4)
    # stand-ins for the generation scripts
    for arm in monitor.ARMS:
        for script in [s for s, _a, _n in monitor.DIFFUSERS_SCRIPTS] + [monitor.HUNYUAN_SCRIPTS[arm]]:
            with open(os.path.join(ROOT, arm, script), "w", encoding="utf-8") as handle:
                handle.write("import time\ntime.sleep(900)\n")
    os.makedirs(PATHS.extraction, exist_ok=True)


def write_log(lines):
    with open(os.path.join(ROOT, "compiler_restante.log"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


# =============================================================================
# 1. PROCESSES
# =============================================================================

def test_classify():
    print("1. processos reconhecidos")
    arm = os.path.join(ROOT, DRAW)
    cases = [
        (["python", "FLUX.1-dev_prompts.py"], arm, ("generation", "FLUX.1-dev_prompts.py", DRAW, False)),
        (["/opt/conda/envs/diffusers/bin/python3.10", "-u", "hunyuan2.1_reprompts.py"], arm,
         ("generation", "hunyuan2.1_reprompts.py", DRAW, False)),
        (["python", "FLUX.1-dev_prompts.py"], WORK, ("generation", "FLUX.1-dev_prompts.py", "", False)),
        (["bash", "compiler_all_.sh"], ROOT, ("queue", "compiler_all_.sh", "", False)),
        (["/bin/bash", "Draw Auditability/compiler.sh"], ROOT, ("queue", "compiler.sh", "", False)),
        (["bash", "wait_pid.sh", "123", "bash compiler_restante.sh > compiler_restante.log 2>&1"], ROOT,
         ("queue", "wait_pid.sh", "", True)),
        (["bash", "Results/wait_pid.sh", "1,2", "bash Analysis/run_analysis.sh tudo"], WORK,
         ("analysis", "wait_pid.sh", "", True)),
        (["bash", "Results/wait_pid.sh", "1", "echo fim"], WORK, ("", "", "", False)),
        (["python", "Analysis/analyze_faces.py", "--extractors", "deepface"], WORK,
         ("analysis", "analyze_faces.py", "", False)),
        (["bash", "Analysis/run_analysis.sh", "tudo"], WORK, ("analysis", "run_analysis.sh", "", False)),
        (["vim", "compiler_all_.sh"], ROOT, ("", "", "", False)),
        (["tail", "-f", "compiler_all.log"], ROOT, ("", "", "", False)),
        (["python", "-c", "print('FLUX.1-dev_prompts.py')"], arm, ("", "", "", False)),
        (["python", "outro_script.py"], arm, ("", "", "", False)),
        (["python", os.path.join(HERE, "supervisor.py")], WORK, ("supervisor", "supervisor.py", "", False)),
        (["python", "supervisor.py"], WORK, ("", "", "", False)),
    ]
    for cmdline, cwd, expected in cases:
        check(monitor.classify(cmdline, cwd) == expected, " ".join(cmdline)[:60] + f" -> {expected[0] or 'ignorado'}")

    flux = spawn([sys.executable, "FLUX.1-dev_prompts.py"], arm)
    foreign_dir = os.path.join(WORK, "outra_copia", "Results", DRAW)
    os.makedirs(foreign_dir)
    shutil.copy(os.path.join(arm, "FLUX.1-dev_prompts.py"), foreign_dir)
    other = spawn([sys.executable, "FLUX.1-dev_prompts.py"], foreign_dir)

    def both():
        found = {p.pid: p for p in monitor.list_processes(PATHS) if p.pid in (flux.pid, other.pid)}
        return found if len(found) == 2 else None

    procs = wait_for(both) or {}
    mine, theirs = procs.get(flux.pid), procs.get(other.pid)
    check(mine is not None and mine.kind == "generation" and mine.arm == DRAW and not mine.foreign
          and abs(mine.started - time.time()) < 60,
          "script de geração real: braço pelo diretório de trabalho, hora de início lida")
    check(theirs is not None and theirs.foreign, "o mesmo script em outra cópia do projeto é marcado como de fora")
    check(mine is not None and theirs is not None and monitor.queue_alive([mine]) and not monitor.queue_alive([theirs]),
          "só os processos desta cópia contam como fila rodando")
    stop(other)

    # what an analysis started outside the supervisor writes: only the same CSV holds the live extraction
    def analysis(cmdline, pid=0, ppid=0):
        kind, script, _arm, waiting = monitor.classify(cmdline, WORK)
        return monitor.Proc(pid, ppid, cmdline, WORK, time.time(), kind, script, "", waiting)

    faces, both = ["python", "Analysis/analyze_faces.py"], {"deepface", "vlm"}
    for cmdline, expected in [(faces + ["--extractors", "vlm"], {"vlm"}),
                              (faces + ["--extractors=deepface,vlm"], both),
                              (faces + ["--include-hunyuan"], both),
                              (faces + ["--extractors", "deepface", "--extractors", "vlm"], {"vlm"}),
                              (faces + ["--extractors", "vlm", "--dry-run"], set()),
                              (["bash", "Analysis/run_analysis.sh", "tabelas"], set())]:
        check(supervisor.extractors_of(analysis(cmdline), []) == expected,
              f"{' '.join(cmdline[1:])[:50]} grava {sorted(expected) or 'nada'}")
    parent = analysis(["bash", "Analysis/run_analysis.sh", "tudo"], pid=10)
    child = analysis(faces + ["--extractors", "vlm"], pid=11, ppid=10)
    check(supervisor.extractors_of(parent, [parent, child]) == set()
          and supervisor.extractors_of(child, [parent, child]) == {"vlm"},
          "run_analysis.sh tudo: quem diz o que grava é o analyze_faces.py que ele iniciou")
    sleep = [sys.executable, "-c", "import time; time.sleep(120)"]
    vlm_env = spawn(sleep, WORK, env=dict(os.environ, EXTRATORES="vlm"))
    extra_env = spawn(sleep, WORK, env=dict(os.environ, EXTRATORES="vlm", EXTRA_EXTRAIR="--extractors=deepface"))
    started_as = {p.pid: supervisor.extractors_of(analysis(["bash", "Analysis/run_analysis.sh", "tudo"], pid=p.pid), [])
                  for p in (vlm_env, extra_env)}
    check(started_as[vlm_env.pid] == {"vlm"}, "run_analysis.sh tudo com EXTRATORES=vlm, antes do analyze_faces.py: só o VLM")
    check(started_as[extra_env.pid] == {"deepface"}, "--extractors em EXTRA_EXTRAIR vence EXTRATORES, como no script")
    stop(vlm_env)
    stop(extra_env)
    gone = analysis(["bash", "Analysis/run_analysis.sh", "extrair"], pid=vlm_env.pid)
    check(supervisor.extractors_of(gone, []) == both, "sem as variáveis do processo: todos os extratores")
    return flux


# =============================================================================
# 2. QUEUE LOG
# =============================================================================

def test_log():
    print("2. log da fila")
    write_log([
        f"[{stamp(9000)}] Fila, diffusers 2/2: Draw Auditability",
        f"[{stamp(9000)}] Draw Auditability: início (7 modelos do diffusers, 1600 imagens cada)",
        f"[{stamp(9000)}] Draw Auditability, etapa 1/4: Qwen_Image_2512_prompts.py iniciado (log em x.log)",
        f"[{stamp(8000)}] Draw Auditability, etapa 1/4: Qwen_Image_2512_prompts.py terminou (código de saída 0)",
        f"[{stamp(8000)}] Draw Auditability, etapa 2/4: fibo_lite_prompts.py iniciado (log em y.log)",
        f"[{stamp(7000)}] Draw Auditability, etapa 2/4: fibo_lite_prompts.py terminou (código de saída 1)",
        f"[{stamp(6000)}] Draw Auditability, etapa 4/4: FLUX.1-Krea-dev_prompts.py iniciado (log em z.log)",
        "  FLUX.1-Krea-dev            [###---] 10/1600 0.6% | decorrido 00:01:00 | restante ~02:00:00",
        f"[{stamp(5000)}] Naive Appending: hunyuan2.1_naive.py iniciado, 0/800 imagens já no checkpoint (log em h.log)",
        f"[{stamp(4000)}] Naive Appending: hunyuan2.1_naive.py caiu (código 137) depois de 40 imagens novas; "
        "retomando do checkpoint em 60 s (reinício 1/50)",
        f"[{stamp(3900)}] Naive Appending: hunyuan2.1_naive.py iniciado, 40/800 imagens já no checkpoint (log em h.log)",
        f"[{stamp(3000)}] Naive Appending: hunyuan2.1_naive.py terminou, 800/800 imagens no checkpoint",
        f"[{stamp(2900)}] LLMs Auditabilty: hunyuan2.1_reprompts.py iniciado, 0/1600 imagens já no checkpoint (log em h.log)",
        f"[{stamp(2000)}] LLMs Auditabilty: hunyuan2.1_reprompts.py caiu (código 1) e não será reiniciado; veja h.log",
    ])
    history = monitor.job_history(ROOT)
    done = history.get((DRAW, "Qwen_Image_2512_prompts.py"), {})
    check(done.get("code") == 0 and abs((done.get("end") or 0) - done.get("start", 0) - 1000) < 2,
          "script concluído: início, fim e código 0")
    check(history.get((DRAW, "fibo_lite_prompts.py"), {}).get("code") == 1, "código de saída diferente de zero")
    open_job = history.get((DRAW, "FLUX.1-Krea-dev_prompts.py"), {})
    check(open_job.get("start") and open_job.get("end") is None, "script iniciado e sem fim registrado")
    hy = history.get(("Naive Appending", "hunyuan2.1_naive.py"), {})
    check(hy.get("restarts") == 1 and hy.get("code") == 0 and abs(hy["end"] - hy["start"] - 2000) < 2,
          "HunyuanImage-2.1: uma queda, retomada e fim; o início é o da primeira tentativa")
    check(history.get(("LLMs Auditabilty", "hunyuan2.1_reprompts.py"), {}).get("code") == 1,
          "HunyuanImage-2.1 que desistiu depois das quedas conta como falha")


# =============================================================================
# 3-4. IMAGES AND JOBS
# =============================================================================

def test_images_and_jobs(flux):
    print("3. imagens no disco")
    scan = monitor.scan_corpus(ROOT)
    diffusers = len(corpus.CONDITIONS) * 7 * len(corpus.PROMPTS) * NI
    hunyuan = 4 * NI
    check(scan.present() == diffusers + hunyuan, f"{diffusers + hunyuan} imagens contadas")
    check(monitor.EXPECTED_IMAGES == len(corpus.CONDITIONS) * 8 * len(corpus.PROMPTS) * NI, "total esperado do corpus")
    cell = ("C5", "FLUX.1-dev", corpus.PROMPTS[0])
    folder = os.path.dirname(write_image(cell, 0))
    for name in (f"{NI}.png", "nota.txt", "x.png"):                  # past the cell, not an image, not numbered
        with open(os.path.join(folder, name), "wb") as handle:
            handle.write(PNG)
    with open(os.path.join(folder, "1.png"), "wb"):                   # created and still empty
        pass
    scan = monitor.scan_corpus(ROOT)
    check(scan.present([cell]) == NI - 1, "arquivo vazio, índice além da célula e outros nomes não contam")
    write_image(cell, 1)
    scan = monitor.scan_corpus(ROOT)
    check(scan.since([cell], time.time() - 60) == 2, "imagens gravadas desde um instante")
    rate = monitor.throughput(scan, time.time())
    check(rate["last_hour"] == 2 and sum(rate["counts"]) == 2 and len(rate["counts"]) == 48,
          "ritmo: duas imagens na última hora, as antigas fora das 48 h")
    latest = scan.latest(2)
    check({os.path.basename(i["path"]) for i in latest} == {"0.png", "1.png"} and latest[0]["condition"] == "C5",
          "últimas imagens gravadas")

    print("4. estado de cada script")
    s = snapshot()
    running = job(s.jobs, DRAW, "FLUX.1-dev")
    check(running["state"] == "running" and running["pid"] == flux.pid, "FLUX.1-dev rodando, com o PID")
    check(running["done"] == 2 and running["present"] == running["expected"] == 2 * 8 * NI,
          "rodando: conta o que gravou desde o início, não os arquivos da rodada anterior")
    check(running["eta"] is not None and running["remaining"] == running["expected"] - 2, "restante e previsão")
    check(job(s.jobs, DRAW, "Qwen-Image-2512")["state"] == "done", "concluído pelo log")
    check(job(s.jobs, DRAW, "Fibo-lite")["state"] == "failed", "falhou pelo log")
    check(job(s.jobs, DRAW, "FLUX.1-Krea-dev")["state"] == "interrupted", "iniciado no log, sem fim e sem processo")
    check(job(s.jobs, "Without Reprompt", "SD-3.5-large")["state"] == "present", "sem log: imagens presentes")
    half = job(s.jobs, "Without Reprompt", monitor.HUNYUAN)
    check(half["state"] == "partial" and half["seeds"] == half["done"] == 4 * NI, "Hunyuan pela metade, pelo checkpoint")
    check(job(s.jobs, DRAW, monitor.HUNYUAN)["state"] == "empty", "Hunyuan sem imagens")
    check(s.queue_alive and not monitor.corpus_complete(s.jobs), "fila rodando, corpus incompleto")
    levels = {level for level, _text in s.alerts}
    texts = " | ".join(text for _level, text in s.alerts)
    check("critical" in levels and "Fibo-lite" in texts, "aviso crítico para o script que falhou")
    check("supervisor" in texts, "aviso de que o supervisor não está rodando")
    return s


# =============================================================================
# 5. VIEWS
# =============================================================================

def test_views(s):
    print("5. o que o painel desenha")
    hostile = '<script>alert(1)</script> & "aspas"'
    with open(os.path.join(ROOT, "progresso.txt"), "w", encoding="utf-8") as handle:
        handle.write(hostile + "\n")
    s = snapshot()
    rendered = {name: getattr(views, name)(s) for name in
                ("stamp", "tiles", "alerts", "running", "matrix", "throughput", "jobs_table", "supervisor_panel",
                 "system_panel")}
    check(all(v.startswith('<div class="trd">') for v in rendered.values()), "todas as vistas renderizam")
    check("FLUX.1-dev" in rendered["running"] and "PID" in rendered["running"], "o script rodando aparece")
    check("is-run" in rendered["matrix"] and all(a in rendered["matrix"] for a in corpus.ALL_ARCHITECTURES),
          "grade condição × arquitetura, com a célula em geração marcada")
    for mode in views.MATRIX_MODES:
        check(views.matrix(s, mode).count("<tr>") == 1 + len(corpus.CONDITIONS), f"grade no modo '{mode}'")
    check(rendered["jobs_table"].count("<tr>") == 1 + len(monitor.JOBS), "uma linha por script")
    mono = views.mono(s.progress_text, "vazio")
    check("<script>" not in mono and "&lt;script&gt;" in mono, "texto lido de arquivo é escapado")
    page = views.standalone(s)
    check("<script" not in page, "a página não contém script")
    for name, label in monitor.EXTRACTION_PROGRESS:
        with open(os.path.join(PATHS.extraction, name), "w", encoding="utf-8") as handle:
            handle.write(f"[2026-10-14 12:00:00] Extração de faces | {label}\n  deepface [###---]\n")
    text, logs = snapshot().extraction_text, monitor.log_catalog(PATHS)
    check(text.index("· progresso_extracao.txt") < text.index("· progresso_extracao_vivo.txt")
          and all(f"análise · {name}" in logs for name, _label in monitor.EXTRACTION_PROGRESS),
          "os dois arquivos de progresso da extração, a de um terminal e a ao vivo, aparecem e estão nos logs")
    for name, _label in monitor.EXTRACTION_PROGRESS:
        os.remove(os.path.join(PATHS.extraction, name))
    check(snapshot().extraction_text == "", "sem arquivo de progresso: texto vazio")
    check("Ainda não há tabelas" in views.analysis_summary(os.path.join(PATHS.live, "tables")),
          "resumo das tabelas sem tabelas")
    import pandas as pd
    tables = os.path.join(PATHS.live, "tables")
    os.makedirs(tables, exist_ok=True)
    rows = [{"extractor": "deepface", "condition": c.code, "architecture": a, "prompt": corpus.PROMPTS[0],
             "dimension": d, "n_scored": 10, "JSD": 0.1 * c.number, "above_null_band": c.number > 3,
             "n_detected": 9, "n_no_face": 1}
            for c in corpus.CONDITIONS for a in ("Fibo-lite", "ALL") for d in ("race", "age")]
    pd.DataFrame(rows).to_csv(os.path.join(tables, "cells.csv"), index=False)
    summary = views.analysis_summary(tables)
    check("0,600" in summary and "10,0 %" in summary and "seq" in summary, "resumo: JSD mediana e imagens sem rosto")
    check(views.table_extractors(tables) == ["deepface"], "instrumentos presentes nas tabelas")
    os.remove(os.path.join(tables, "cells.csv"))
    os.remove(os.path.join(ROOT, "progresso.txt"))


# =============================================================================
# 6. SUPERVISOR
# =============================================================================

STUBS = {
    # reads two more images on every run; stops when asked
    "extract": '''
import csv, os, sys, time
sys.path.insert(0, r"%(here)s")
import monitor
paths = monitor.Paths()
scan = monitor.scan_corpus(paths.results)
out = os.path.join(paths.extraction, "deepface.csv")
done = set()
if os.path.exists(out):
    done = {row["image"] for row in csv.DictReader(open(out, encoding="utf-8"))}
new = not os.path.exists(out)
with open(out, "a", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    if new:
        writer.writerow(["image", "condition", "architecture", "status"])
    limit = int(os.environ.get("STUB_LIMIT", "40"))
    for (code, arch, prompt), ids in scan.ids.items():
        for i in ids:
            image = f"{code}/{arch}/{prompt}/{i}"
            if image not in done and limit > 0:
                writer.writerow([image, code, arch, "ok"]); handle.flush(); limit -= 1
open(os.path.join(paths.state, "extract.ran"), "a").write(os.environ.get("INCLUIR_HUNYUAN", "?") + "\\n")
time.sleep(float(os.environ.get("STUB_SLEEP", "0.3")))
''',
    "tables": 'import os, sys\nsys.path.insert(0, r"%(here)s")\nimport monitor\n'
              'open(os.path.join(monitor.Paths().state, "tables.ran"), "a").write("x")\n',
    "figures": 'import os, sys\nsys.path.insert(0, r"%(here)s")\nimport monitor\n'
               'open(os.path.join(monitor.Paths().state, "figures.ran"), "a").write("x")\n',
    "final": 'import os, sys, time\nsys.path.insert(0, r"%(here)s")\nimport monitor\ntime.sleep(1.5)\n'
             'open(os.path.join(monitor.Paths().state, "final.ran"), "a").write(os.environ.get("INCLUIR_HUNYUAN", "?"))\n'
             'sys.exit(int(os.environ.get("STUB_FINAL_CODE", "0")))\n',
}


def supervisor_command(*extra):
    return [sys.executable, os.path.join(HERE, "supervisor.py"), "--interval", "0.5", "--grace", "2",
            "--live-every", "1", "--extract-pause", "0.5", "--commands", os.path.join(WORK, "commands.json"),
            *extra]


def state():
    return monitor.read_json(PATHS.supervisor_state)


def ran(name):
    path = os.path.join(PATHS.state, name)
    return open(path, encoding="utf-8").read() if os.path.exists(path) else ""


def complete_corpus():
    """Write what is missing: the rest of HunyuanImage-2.1, with its checkpoints."""
    for condition in corpus.CONDITIONS:
        for prompt in corpus.PROMPTS:
            for i in range(NI):
                write_image((condition.code, monitor.HUNYUAN, prompt), i, time.time() - 30)
    seeds = {p: {str(i): 7 for i in range(NI)} for p in corpus.PROMPTS}
    for arm in monitor.ARMS:
        for path in monitor.hunyuan_checkpoints(ROOT, arm):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(seeds, handle)


def test_supervisor(flux):
    print("6. supervisor: da primeira passada à análise final")
    monitor.ensure_state_dir(PATHS)
    commands = {}
    for name, body in STUBS.items():
        path = os.path.join(WORK, f"stub_{name}.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(body % {"here": HERE})
        commands[name] = [sys.executable, path]
    with open(os.path.join(WORK, "commands.json"), "w", encoding="utf-8") as handle:
        json.dump(commands, handle)

    # a) the queue is rendering: live extraction and partial tables, no final analysis
    sup = spawn(supervisor_command(), monitor.REPO_ROOT)
    check(wait_for(lambda: state().get("phase") == "live" and ran("extract.ran") and ran("figures.ran")),
          "fila rodando: extração ao vivo e tabelas parciais feitas")
    check(ran("extract.ran").split()[0] == "1", "a extração ao vivo inclui o HunyuanImage-2.1 parcial")
    live = state()
    check(live.get("queue_alive") and not live["corpus"]["complete"] and not ran("final.ran"),
          "nenhuma análise final enquanto a fila roda")
    check(wait_for(lambda: state()["live"]["extraction"].get("runs", 0) >= 2), "a extração recomeça enquanto há imagens sem leitura")
    second = spawn(supervisor_command(), monitor.REPO_ROOT)
    check(second.wait(timeout=30) == 1, "um segundo supervisor é recusado")

    # b) somebody starts an extraction of the VLM alone from a terminal: it writes vlm.csv, not
    #    deepface.csv, so the live DeepFace extraction goes on beside it
    script = os.path.join(WORK, "repo", "analyze_faces.py")
    with open(script, "w", encoding="utf-8") as handle:
        handle.write("import time\ntime.sleep(900)\n")

    def listed(proc):
        return [e for e in state().get("external_analysis", []) if e["pid"] == proc.pid]

    vlm_only = spawn([sys.executable, "analyze_faces.py", "--extractors", "vlm"], os.path.dirname(script))
    check(wait_for(lambda: listed(vlm_only)) and not listed(vlm_only)[0]["holds_live"]
          and not state()["live"]["extraction"].get("held_by"),
          "extração externa só do VLM: listada, sem segurar a extração ao vivo")
    runs = state()["live"]["extraction"].get("runs", 0)
    check(wait_for(lambda: state()["live"]["extraction"].get("runs", 0) > runs and listed(vlm_only)),
          "e a extração ao vivo do DeepFace recomeça enquanto ela roda")
    check(any("extração ao vivo continua" in w for w in state().get("warnings", [])),
          "o aviso diz que ela segura só a análise final")
    stop(vlm_only)

    # c) an extraction that writes deepface.csv too: the supervisor steps aside
    outside = spawn([sys.executable, "analyze_faces.py"], os.path.dirname(script))
    check(wait_for(lambda: state().get("external_analysis") and not state()["live"]["extraction"].get("running")),
          "extração iniciada fora: o supervisor não extrai ao mesmo tempo e avisa")
    check(any("fora do supervisor" in w and "gravariam deepface.csv" in w for w in state().get("warnings", [])),
          "o aviso diz por quê")
    check(listed(outside) and listed(outside)[0]["holds_live"] and "em espera" in views.supervisor_panel(snapshot()),
          "o painel diz que a extração ao vivo está em espera, e por quem")
    stop(outside)
    control_stop = control.stop_supervisor(PATHS, patience=30)
    check(control_stop[0] and sup.wait(timeout=30) == 0 and state().get("phase") == "stopped",
          "parada pedida pelo arquivo: filhos encerrados, estado 'stopped'")

    # d) the queue stops with images missing: it waits, and says so
    stop(flux)
    for name in ("extract.ran", "tables.ran", "figures.ran"):
        os.remove(os.path.join(PATHS.state, name))
    sup = spawn(supervisor_command(), monitor.REPO_ROOT)
    check(wait_for(lambda: state().get("phase") == "waiting" and "incompleto" in state().get("message", "")),
          "fila parada com o corpus incompleto: espera, sem análise final")
    check(ran("extract.ran") != "", "a análise ao vivo continua com a fila parada")

    # e) every image is there, but the log says two scripts did not end well
    complete_corpus()
    check(wait_for(lambda: "não terminou com sucesso" in state().get("message", "")) and not ran("final.ran"),
          "corpus completo mas script com falha no log: não inicia sozinho")
    blamed = state().get("message", "")
    check("Fibo-lite" in blamed and "FLUX.1-Krea-dev" in blamed, "a mensagem nomeia os scripts")

    # f) the switch: automatic start off
    write_log([f"[{stamp(900)}] Draw Auditability, etapa 1/4: Qwen_Image_2512_prompts.py iniciado (log em x.log)",
               f"[{stamp(800)}] Draw Auditability, etapa 1/4: Qwen_Image_2512_prompts.py terminou (código de saída 0)"])
    control.set_auto_final(PATHS, False)
    check(wait_for(lambda: "automática está desligada" in state().get("message", "")) and not ran("final.ran"),
          "tudo pronto e início automático desligado: espera")

    # g) switched on: the final analysis runs, with HunyuanImage-2.1, and the supervisor ends
    control.set_auto_final(PATHS, True)
    check(wait_for(lambda: state().get("phase") == "final"), "todas as simulações terminaram: análise final iniciada")
    check(sup.wait(timeout=40) == 0 and state().get("phase") == "done", "análise final concluída, supervisor encerra com 0")
    final = state()["final"]
    check(ran("final.ran") == "1" and final["include_hunyuan"] and final["code"] == 0 and not final["forced"],
          "rodou uma vez, com INCLUIR_HUNYUAN=1")
    check(not state()["live"]["extraction"].get("running"), "a extração ao vivo foi parada antes")

    # h) started again with nothing new: nothing to do
    again = spawn(supervisor_command(), monitor.REPO_ROOT)
    check(again.wait(timeout=30) == 0 and ran("final.ran") == "1", "reiniciado sem imagem nova: não repete a análise final")

    # i) asked for by hand with an image missing: runs, without HunyuanImage-2.1; a failure is reported
    os.remove(os.path.join(corpus.cell_dir(ROOT, corpus.CONDITION_BY_CODE["C6"], monitor.HUNYUAN, corpus.PROMPTS[0]),
                           "0.png"))
    write_image(("C1", "Fibo-lite", corpus.PROMPTS[0]), 0)       # and one image rendered again since
    env = dict(os.environ, STUB_FINAL_CODE="3")
    forced = spawn(supervisor_command(), monitor.REPO_ROOT, env=env)
    check(wait_for(lambda: state().get("phase") == "waiting"), "imagem faltando outra vez: volta a esperar")
    check(control.request_final(PATHS)[0], "pedido de análise final agora, registrado")
    check(forced.wait(timeout=40) == 1 and state().get("phase") == "failed", "análise final com erro: estado 'failed', saída 1")
    final = state()["final"]
    check(final["forced"] and not final["include_hunyuan"] and final["code"] == 3 and ran("final.ran") == "10",
          "forçada: sem o HunyuanImage-2.1 incompleto, código de saída registrado")
    s = snapshot()
    check(any(level == "critical" and "análise final" in text for level, text in s.alerts),
          "o painel avisa da análise final que falhou")
    check("falhou" in views.supervisor_panel(s), "e o estado aparece no painel")


# =============================================================================
# 7. ACTIONS
# =============================================================================

def test_control():
    print("7. ações do painel")
    s = snapshot()
    report = control.overwrite_report(s, ["Naive Appending", DRAW])
    check(len(report) == 2 and str(7 * 8 * NI) in report[0], "o que um braço regravaria: os sete modelos do diffusers")
    check(control.start_queue(s, [], [])[0] is False, "sem braço marcado: recusado")
    check("compiler_fila.sh não encontrado" in control.start_queue(s, [DRAW], [])[1], "sem o script da fila: recusado")
    with open(os.path.join(ROOT, "compiler_fila.sh"), "w", encoding="utf-8") as handle:
        handle.write("#!/bin/bash\nexit 0\n")      # never run: the start below is refused before that
    arm = os.path.join(ROOT, DRAW)
    flux = spawn([sys.executable, "FLUX.1-Krea-dev_prompts.py"], arm)
    wait_for(lambda: monitor.queue_alive(monitor.list_processes(PATHS)))
    ok, message = control.start_queue(snapshot(), [DRAW], [])
    check(not ok and "Já há" in message and any(p.pid == flux.pid for p in snapshot().procs),
          "com script de geração rodando: recusado")
    ok, message = control.stop_queue(PATHS)
    check(ok and wait_for(lambda: flux.poll() is not None, 20), "parar a fila encerra o script de geração")
    check(control.stop_queue(PATHS)[0] is False, "nada rodando: nada a parar")
    check(control.request_final(PATHS)[0] is False, "análise final sem supervisor rodando: recusado")
    check(control.stop_supervisor(PATHS)[0] is False, "parar o supervisor que não roda")
    ok, message = control.start_supervisor(PATHS, ["--interval", "0.5", "--commands", os.path.join(WORK, "commands.json"),
                                                   "--no-live", "--no-auto-final"])
    check(ok and wait_for(lambda: any(p.kind == "supervisor" for p in monitor.list_processes(PATHS))),
          "supervisor iniciado pelo painel, solto dele")
    check(control.start_supervisor(PATHS)[0] is False, "segundo início: recusado")
    check(control.stop_supervisor(PATHS, patience=30)[0]
          and wait_for(lambda: not any(p.kind == "supervisor" for p in monitor.list_processes(PATHS))),
          "e encerrado pelo painel")
    if control.POSIX:
        test_loose_tunnels()


FRPC = "frpc_linux_amd64_v0.3"


def loose_tunnel(cwd):
    """A stand-in for a Gradio tunnel whose app is gone: started in the background by a shell that exits."""
    out = subprocess.run(["bash", "-c", f"exec -a {FRPC} sleep 300 < /dev/null > /dev/null 2>&1 & echo $!"],
                         cwd=cwd, capture_output=True, text=True, timeout=10)
    LOOSE.append(int(out.stdout))
    return LOOSE[-1]


def test_loose_tunnels():
    # stopping a panel by a signal leaves its frpc behind, still serving the old link: stop-dashboard takes
    # it even with no panel running, and leaves alone the tunnels of other projects and of a live Gradio app
    mine, theirs = loose_tunnel(monitor.REPO_ROOT), loose_tunnel(WORK)
    app = subprocess.Popen([sys.executable, "-c", "import subprocess; p = subprocess.Popen(['bash', '-c', "
                            f"'exec -a {FRPC} sleep 300']); print(p.pid, flush=True); p.wait()"],
                           cwd=monitor.REPO_ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    STARTED.append(app)
    LOOSE.append(int(app.stdout.readline()))
    live = LOOSE[-1]
    ok, message = control.stop_dashboard(PATHS)
    check(ok and str(mine) in message and wait_for(lambda: not monitor.pid_alive(mine), 10),
          "sem painel: o túnel (frpc) que um painel encerrado deixou órfão, iniciado desta pasta, é encerrado")
    check(monitor.pid_alive(theirs) and monitor.pid_alive(live) and str(theirs) not in message and str(live) not in message,
          "o túnel órfão de outro projeto e o de um app Gradio vivo, mesmo nesta pasta, continuam")
    check(control.stop_dashboard(PATHS)[0] is False, "e não há mais painel nem túnel a parar")
    for pid in (theirs, live):
        control._kill(pid)
    stop(app)


# =============================================================================
# 8. THE PANEL
# =============================================================================

def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_panel():
    print("8. painel")
    try:
        import gradio  # noqa: F401
        import httpx
        from gradio_client import Client
    except ImportError as error:
        print(f"   pulado: {error} (o ambiente de environment-dashboard.yml tem os três)")
        return
    import dashboard
    first = dashboard.load_credentials(PATHS)
    check(set(first) == {"operador", "visitante"} and first == dashboard.load_credentials(PATHS)
          and all(len(v) >= 12 for v in first.values()), "duas contas, com senhas geradas e guardadas")
    check(dashboard.main(["--no-auth", "--share"]) == 2, "--no-auth com link público: recusado")
    check(dashboard.main(["--no-auth", "--host", "0.0.0.0"]) == 2, "--no-auth aberto à rede: recusado")

    # --share against a stand-in for Gradio's tunnel binary, which it looks for in $HF_HOME/gradio/frpc and runs
    # as the real one: it prints the line Gradio waits for and stays, without opening any link
    command = [sys.executable, os.path.join(HERE, "dashboard.py"), "--refresh", "2"]
    env, tunnel_pid = dict(os.environ), os.path.join(WORK, "frpc.pid")
    if control.POSIX:
        from gradio import tunneling
        binary = os.path.join(WORK, "hf", "gradio", "frpc", tunneling.BINARY_FILENAME)
        os.makedirs(os.path.dirname(binary))
        with open(binary, "w", encoding="utf-8") as handle:
            handle.write(f'#!/bin/bash\necho $$ > "{tunnel_pid}"\necho "start proxy success: https://teste.gradio.live"\n'
                         'exec -a "$0" sleep 300\n')
        os.chmod(binary, 0o755)
        env.update(HF_HOME=os.path.join(WORK, "hf"), GRADIO_SHARE_SERVER_ADDRESS="127.0.0.1:9")
        command.append("--share")
    port = free_port()
    log = open(os.path.join(WORK, "dashboard.log"), "wb")
    panel = subprocess.Popen(command + ["--port", str(port)], cwd=monitor.REPO_ROOT, env=env,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    STARTED.append(panel)
    url = f"http://127.0.0.1:{port}/"

    def up():
        try:
            return httpx.get(url + "config", timeout=3).status_code in (200, 401)
        except httpx.HTTPError:
            return False

    if not wait_for(up, timeout=90, step=1.0):
        check(False, "o painel subiu (veja dashboard.log na pasta do teste)")
        return
    check(httpx.get(url + "config").status_code == 401, "sem login não se lê nada")
    shown = open(os.path.join(WORK, "dashboard.log"), encoding="utf-8", errors="replace").read()
    check(first["operador"] not in shown and first["visitante"] not in shown, "as senhas não vão para o log")

    viewer = Client(url, auth=("visitante", first["visitante"]), verbose=False)
    operator = Client(url, auth=("operador", first["operador"]), verbose=False)
    out = viewer.predict("Imagens geradas", None, "deepface", "deepface", api_name="/tick")
    check(len(out) == 14 and "Corpus gerado" in out[1], "a conta de leitura recebe o painel")
    denied = "operador"
    answers = [viewer.predict([DRAW], [], 2, True, api_name="/start_queue")[0],
               viewer.predict("PARAR", api_name="/stop_queue")[0],
               viewer.predict(True, api_name="/final_now")[0],
               viewer.predict(False, api_name="/set_auto"),
               viewer.predict(api_name="/run"), viewer.predict(api_name="/run_1"),
               viewer.predict([DRAW], [], api_name="/check_queue")]
    check(all(denied in str(a) for a in answers), "a conta de leitura não inicia nem para nada (7 ações recusadas)")
    check(control.auto_final_enabled(PATHS), "e o que ela tentou não mudou nada")
    check("Marque a confirmação" in operator.predict([DRAW], [], 2, False, api_name="/start_queue")[0],
          "operador: iniciar a fila exige a confirmação")
    check("PARAR" in operator.predict("parar", api_name="/stop_queue")[0], "operador: parar exige a palavra PARAR")
    check("regravad" in operator.predict([DRAW], [], api_name="/check_queue"), "operador: confere o que seria regravado")

    figures = os.path.join(PATHS.live, "figures", "deepface")
    os.makedirs(figures, exist_ok=True)
    with open(os.path.join(figures, "jsd_vs_null.png"), "wb") as handle:
        handle.write(PNG)
    secret = os.path.join(PATHS.state, "credentials.json")
    with httpx.Client(follow_redirects=True) as http:
        http.post(url + "login", data={"username": "visitante", "password": first["visitante"]})

        def fetch(path):
            return http.get(url + "gradio_api/file=" + path.replace("\\", "/")).status_code

        check(fetch(os.path.join(figures, "jsd_vs_null.png")) == 200, "uma figura é servida a quem entrou")
        blocked = {"as senhas": secret, "um log da fila": os.path.join(ROOT, "compiler_restante.log"),
                   "uma imagem original": os.path.join(corpus.cell_dir(ROOT, corpus.CONDITIONS[0], "Fibo-lite",
                                                                       corpus.PROMPTS[0]), "0.png"),
                   "um arquivo do repositório": os.path.join(HERE, "monitor.py")}
        for label, path in blocked.items():
            check(os.path.exists(path) and fetch(path) == 403, f"{label}: não é servido pela rota de arquivos")

    frpc = 0
    if control.POSIX:
        links = wait_for(lambda: monitor.read_json(os.path.join(PATHS.state, "links.json")).get("pid") == panel.pid
                         and os.path.exists(tunnel_pid) and monitor.read_json(os.path.join(PATHS.state, "links.json")))
        frpc = int(open(tunnel_pid, encoding="utf-8").read()) if os.path.exists(tunnel_pid) else 0
        LOOSE.append(frpc)
        check(bool(links) and "teste.gradio.live" in (links.get("public") or "") and monitor.pid_alive(frpc),
              "com --share, o túnel (um frpc de mentira) abre e o link público vai para links.json")
    ok, message = control.stop_dashboard(PATHS)
    check(ok and str(panel.pid) in message and wait_for(lambda: panel.poll() is not None, 20), "parar o painel o encerra")
    if control.POSIX:
        check(frpc and str(frpc) in message and wait_for(lambda: not monitor.pid_alive(frpc), 10),
              "e encerra o túnel do link público, filho dele, que ficaria órfão servindo o link antigo")
    stop(panel)
    log.close()


# =============================================================================

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # The tests stop "the supervisor" and "the panel" by what the monitor finds, and the real ones of
    # this folder would be found too: refuse instead of stopping them
    real = [p for p in monitor.list_processes(PATHS) if p.kind in ("supervisor", "dashboard")]
    if real:
        shutil.rmtree(WORK, ignore_errors=True)
        print("Há um supervisor ou painel desta pasta rodando (" + ", ".join(f"{p.script}, PID {p.pid}" for p in real)
              + "); os testes os parariam. Pare-os, ou rode os testes de uma cópia de Dashboard/ e Analysis/.")
        return 2
    t0 = time.time()
    try:
        make_tree()
        flux = test_classify()
        test_log()
        s = test_images_and_jobs(flux)
        test_views(s)
        test_supervisor(flux)
        test_control()
        test_panel()
    finally:
        control.stop_dashboard(PATHS)                     # a test panel and its tunnel, if a check stopped short
        for proc in STARTED:
            stop(proc)
        for pid in LOOSE:
            if monitor.pid_alive(pid):
                control._kill(pid)
        for p in monitor.list_processes(PATHS):          # anything started detached
            if p.kind == "supervisor":
                control.stop_supervisor(PATHS, patience=10)
        if os.environ.get("TR_KEEP_TEST_OUTPUT"):
            print(f"pasta do teste mantida: {WORK}")
        else:
            shutil.rmtree(WORK, ignore_errors=True)
    print(f"\n{'TODOS OS TESTES PASSARAM' if not FAILURES else 'FALHARAM: ' + '; '.join(FAILURES)} "
          f"({time.time() - t0:.0f} s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
