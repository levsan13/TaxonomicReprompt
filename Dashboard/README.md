# Dashboard — the queue, the corpus and the analysis, followed from a browser

A web panel for the image generation and its analysis: what `watch cat progresso.txt` shows, plus the rest of the picture, behind a link that works from outside the lab. Beside it runs a supervisor that reads the images with DeepFace on the CPU while the queue is still rendering and, once every simulation has ended, runs the analysis scripts as they are run by hand.

```
Results/…/<i>.png, seeds.json ─┐
queue logs, progresso.txt ─────┤                                        ┌─► http://127.0.0.1:7860
process table, nvidia-smi ─────┼─► monitor.py ─► views.py ─► dashboard.py ┤
Analysis/output/** ────────────┤        ▲                               └─► https://….gradio.live
state/supervisor.json ─────────┘        │
                                   supervisor.py ─► run_analysis.sh vivo-extrair │ vivo-tabelas │ vivo-figuras
                                                 └► run_analysis.sh tudo          (every simulation ended)
```

> **14 October 2026: the live stages are back in `Analysis/run_analysis.sh`.** The copy brought back from the GPU host that morning had lost `vivo-extrair`, `vivo-tabelas` and `vivo-figuras`, so from 15:24 every live round ended with the usage message (code 1) and the panel showed the warning. They were written again the same afternoon and run on the real corpus: `vivo-tabelas` in 9 s (DeepFace on 33,600 images, the VLM on 412), `vivo-figuras` in 34 s (105 PNG). `vivo-extrair` was checked with `--dry-run` only (3,896 images to read, all HunyuanImage-2.1), because an extraction started from a terminal (`run_analysis.sh tudo`, `EXTRATORES=vlm`) was running and held it.
>
> **14 October 2026, later: an outside extraction holds the live one only when both write the same CSV.** That VLM-only run writes `vlm.csv`, not `deepface.csv`, so holding DeepFace for it was needless. The supervisor now compares extractors (see *An analysis started outside the supervisor*), and `vivo-extrair` writes its progress to its own `progresso_extracao_vivo.txt`. A supervisor and a panel started before this change keep the old behaviour until they are restarted.
>
> **Status (14 October 2026): running on the GPU host.** The supervisor and the panel have run there since 15:23, with the public link open, beside the queue (HunyuanImage-2.1) and the VLM extraction started from a terminal; at 17:14 the panel counted 37,508 of the 38,400 images. The live tables and figures were drawn from the real corpus, as above. Not exercised yet: DeepFace under the supervisor — at 17:14 the live extraction had not run once, held by that outside extraction under the rule since relaxed — and the monitor's `/proc` reader, which is used only when `psutil` is missing. On 9 October the panel was written and tested on a synthetic tree, on Windows with Gradio 6.19, and opened in a browser against a synthetic corpus of 33,937 images; `test_dashboard.py` has grown from 105 checks to 127 since (see *Tests*).
>
> **19 October 2026: the live stages are in this repository again**, with the host's `Analysis/run_analysis.sh`. Here they still inherit the host-layout defaults of `Analysis/` — the taxonomy and the body classifier are looked for at `<root>/Draw Auditability/Reprompts/` and `<root>/Without Reprompt/` — so a supervisor started from this checkout cannot run them as they are (`Analysis/README.md`). On the host the corpus is complete since 16 October, and the final analysis was started from a terminal on 19 October, chained with `wait_pid.sh`, not by the supervisor. It ended on 20 October at 09:11; the supervisor's live extraction, run right after, found nothing left to read.

The panel **observes**. It reads files and the process table, so it can be opened on a queue that was started from a terminal days ago, closed, and opened again, and nothing it shows depends on it having been running. The two things it can start — a queue and the supervisor — are detached from it.

## Files

| File | What it does |
|---|---|
| `monitor.py` | Reads the state: processes, GPU, memory and disk, the images of every cell with their times, the HunyuanImage-2.1 checkpoints, the queue logs, the extraction CSVs, the supervisor's state. Changes nothing. `python Dashboard/monitor.py` prints a summary |
| `views.py` | Turns that state into the HTML the panel shows. No Gradio; `python Dashboard/views.py page.html` writes the page on its own |
| `dashboard.py` | The Gradio panel: six tabs, refreshed every 10 s, accounts, the operator's actions |
| `supervisor.py` | The live analysis on the CPU and the start of the final analysis |
| `control.py` | The actions: start and stop the queue and the supervisor, the supervisor's switches. Also a command line (`status`, `start-supervisor`, `stop-supervisor`, `stop-dashboard`, `final-now`, `auto-final-on`, `auto-final-off`) |
| `run_dashboard.sh` | Starts the supervisor and the panel in the background and prints the link and the accounts |
| `test_dashboard.py` | The checks (see *Tests*) |
| `state/` | Created on the first run and kept out of git by its own `.gitignore`: logs, the supervisor's state, thumbnails, `credentials.json` |

Outside this folder: `Results/compiler_fila.sh`, the queue the panel starts; three stages added to `Analysis/run_analysis.sh` (`vivo-extrair`, `vivo-tabelas`, `vivo-figuras`); `environment-dashboard.yml` at the repository root.

## Starting it

On the GPU host, from the repository root:

```bash
bash install_envs.sh dashboard          # once: the conda environment (gradio, pandas, psutil; no GPU)
bash Dashboard/run_dashboard.sh         # the supervisor and the panel, in the background
```

The second command prints what is running, the two addresses and the two accounts:

```
Fila:        rodando (3 processo(s): FLUX.1-Krea-dev_prompts.py, FLUX.1-dev_prompts.py, compiler_restante.sh)
Supervisor:  rodando (PID 41234) — live: Fila rodando: análise ao vivo na CPU.
Painel:      rodando (PID 41250)
  local:     http://127.0.0.1:7860/
  público:   https://xxxxxxxxxxxx.gradio.live   (criado em 2026-10-09T16:02:11; vale 1 semana)
  conta:     operador / ……   (inicia e para a fila e o supervisor)
  conta:     visitante / ……   (só leitura)
```

| Command | Effect |
|---|---|
| `bash Dashboard/run_dashboard.sh` | Starts whatever is not running; safe to repeat |
| `bash Dashboard/run_dashboard.sh estado` | What is running, the link, the accounts (passwords are printed to a terminal only) |
| `bash Dashboard/run_dashboard.sh link` | Restarts the panel alone, for a new public link |
| `bash Dashboard/run_dashboard.sh parar` | Stops the panel and the supervisor. **The queue is not touched** |

`DASHBOARD_SHARE=0` keeps the panel local, `DASHBOARD_PORT` changes the port, `DASHBOARD_SUPERVISOR=0` leaves the supervisor out, `DASHBOARD_PASSWORD` and `DASHBOARD_VIEWER_PASSWORD` choose the passwords, and `SUPERVISOR_ARGS` / `DASHBOARD_ARGS` pass options through (`SUPERVISOR_ARGS="--threads 16"`). The script activates `dashboard` through `/home/ncdia/miniconda3` (`CONDA_SH`, `CONDA_ENV`).

**The public link** is a Gradio tunnel (`share=True`) from `gradio.live` to the panel on this host. It lasts one week; `run_dashboard.sh link` gives a new one, and neither the queue nor the supervisor notices. The first use downloads Gradio's tunnel binary, so the host needs to reach the internet then; when the tunnel cannot be opened the panel still runs locally and says so, and `ssh -L 7860:127.0.0.1:7860 <user>@<host>` reaches it from another machine.

The tunnel is a separate process, `frpc`, started by the panel. Gradio closes it only when the panel exits normally; a panel ended by a signal leaves it orphaned, still serving the old link, which then points at whatever next listens on the port — the new panel, after `run_dashboard.sh link`. So `control.py stop-dashboard` (which `link` and `parar` call) ends the panel's `frpc` along with it, and also any orphaned `frpc` started from this copy of the project, which a panel stopped some other way (`kill`, a crash) left behind; it does this even when no panel is running. Another project's tunnel, and the tunnel of a Gradio app that is still running, are left alone.

**If an analysis is already armed from a terminal.** `Analysis/README.md` suggests `nohup bash Results/wait_pid.sh "$PIDS" "bash Analysis/run_analysis.sh tudo" …`, which starts the whole analysis when the two FLUX runs end — before HunyuanImage-2.1. The supervisor sees that process, warns about it in the panel, never extracts into the same CSV at the same time as it, and does not start a final analysis of its own in that session. To hand the job over to the supervisor, `kill` the waiting `wait_pid.sh` (the panel shows its PID) and restart the supervisor.

## What the panel shows

| Tab | Content |
|---|---|
| **Visão geral** | Share of the corpus on disk, images in the last hour, expected end of the generation, GPU, memory, disk, the state of the analysis; warnings; each script running now with its own progress, elapsed time and estimate; the corpus as six conditions × eight architectures; images written per hour over 48 hours |
| **Fila** | The block the queue itself rewrites in `Results/progresso.txt`; every script of every arm with its state, images, start, end, duration and exit code; for the operator, starting and stopping the queue |
| **Análise ao vivo** | The supervisor's state, including whether an outside extraction holds the live one; the extraction's progress as `analyze_faces.py` writes it, from both files: `progresso_extracao.txt` (a run from a terminal, or the final analysis) and `progresso_extracao_vivo.txt` (the live extraction), each under its file name; the partial tables as two summaries (median JSD to the target by condition and dimension, and images with no face found by condition and architecture); every partial figure; for the operator, the supervisor's switches |
| **Resultados finais** | The same two summaries, the figures and the tables of `Analysis/output/`, with the tables downloadable |
| **Imagens** | Thumbnails of the images written last, or of any cell |
| **Logs e sistema** | The last 200 lines of any log of the queue, of the generation scripts, of the analysis and of the panel; the processes; GPU and machine |

Warnings cover: a script that ended with a non-zero code or started and never logged its end; generation running with no new image for 30 minutes; no queue running while images are missing; the supervisor not running, or holding the final analysis, and why; a failed final analysis; less than 50 GB of disk or 16 GB of memory; a GPU at 88 °C or more; scripts of another copy of the project using the machine.

## How progress is measured

Nothing is asked of the queue; everything is read from what it leaves behind.

- **A running script** is a process `python <model>_prompts.py` (or `hunyuan2.1_*.py`) whose working directory is an arm folder of this repository, which is how `run_stage` and `compiler_hunyuan.sh` start them. Its progress is the number of its images written **since the process started**: the diffusers scripts restart from zero and overwrite, so the files already in the folder say nothing about the current run. This is the count `Results/progress.sh` makes. For HunyuanImage-2.1, which resumes, it is the number of seeds in its `seeds.json` checkpoints, counting images `0` to `99` only: a checkpoint left by a run at 500 per cell holds more, and `progress.sh`, which counts them all, can read complete early.
- **A script that is not running** takes its state from the queue's log when the log has it — `pg_log` writes the start, the end and the exit code of every script — and from the files otherwise. Hence the states besides *rodando*: *concluído* and *falhou* (from the log), *interrompido* (a start in the log, no end, no process), and *imagens presentes*, *incompleto* or *sem imagens* (no log, files only).
- **The grid** counts the files `<i>.png`, `i < 100`, of each cell. A cell being rewritten shows what the current run has written, with a blue outline, not the files of the run before.
- **Images per hour** are counted from the modification times of the files on disk, so the chart needs no history of its own and is right from the first minute. An image overwritten since is counted at its last write.
- **The expected end** divides what is left by the pace of the last hour. Models differ in speed by an order of magnitude, so across a change of stage it is a rough figure, and the panel labels it as an estimate.
- **A process of another copy of the project** — same script name, working directory outside this repository — is listed as such. It does not count as this queue, and stopping the queue does not touch it; starting a queue is still refused while it runs, since it holds the same GPU.

## The supervisor

```bash
nohup python Dashboard/supervisor.py > Dashboard/state/supervisor.out 2>&1 &   # run_dashboard.sh does this
python Dashboard/supervisor.py --once                                          # one pass: what it would do now
cat Dashboard/state/supervisor.json                                            # its state; the log is beside it
```

**While the queue renders**, every 30 seconds:

- It keeps `bash Analysis/run_analysis.sh vivo-extrair` running: `analyze_faces.py --extractors deepface --deepface-device cpu --include-hunyuan`, at niceness 15 and with TensorFlow limited to half the cores, so the generation scripts keep the CPU they need. The rows go to the same `Analysis/output/extraction/deepface.csv` the final analysis resumes from: nothing read live is read again. Its progress goes to `progresso_extracao_vivo.txt` in that folder (`--progress-file`), not to the `progresso_extracao.txt` of a run from a terminal. When a run ends, the next starts 60 seconds later if there are images without a row or images written since it began (a re-rendered image is read again, as `analyze_faces.py` already does). One consequence: a cell the queue has not rewritten yet still holds the previous run's images, which are read as they are and read again after the rewrite. Until then the partial tables include them; `stale_draw_images` in `cells.csv` counts those of conditions 5–6.
- Every 10 minutes, when that CSV has new rows, it runs `vivo-tabelas` and `vivo-figuras`: `process_results.py` with 1,000 bootstrap replicates and `plot_results.py`, both writing under `Analysis/output/live/`. **These are partial by construction** — cells with a fraction of their images, HunyuanImage-2.1 included while incomplete — and exist for the panel. The paper's numbers come from the final run.

**When every simulation has ended**, it stops the live extraction, letting it finish the image it is reading, and runs

```bash
INCLUIR_HUNYUAN=1 bash Analysis/run_analysis.sh tudo
```

the extraction with DeepFace and the VLM, the tables with 10,000 replicates and the figures, exactly as from a terminal. Then it exits.

"Every simulation has ended" means all of the following. Anything short of it holds the final analysis, and the state file and the panel say which condition is missing:

| Condition | Why |
|---|---|
| No queue or generation process of this repository for 180 s (`--grace`) | The gap between two stages of a queue is shorter than that, and `wait_pid.sh` waiting to start a queue counts as a queue |
| Every image on disk: 100 per cell, all eight architectures; and, for HunyuanImage-2.1, in its checkpoints | A queue that stopped halfway has not finished |
| No script *falhou* or *interrompido* in the queue log | The files of the run before would make a crashed arm look complete |
| No analysis started outside the supervisor during its session | Two extractions would write the same CSV |
| The automatic start is on | `auto_final.off` in `state/`, the panel's checkbox or `--no-auto-final` turn it off |

The operator's button *Análise final agora* — or `python Dashboard/control.py final-now` — runs it regardless, with HunyuanImage-2.1 only if that architecture is complete.

**An analysis started outside the supervisor** — `analyze_faces.py`, or `run_analysis.sh tudo`, `extrair` or `vivo-extrair` from a terminal, of this copy of the project — holds two things differently:

- **The final analysis**, whatever it extracts: the final one writes `deepface.csv` and `vlm.csv`, and its tables and figures too.
- **The live extraction**, only when the outside run appends to a CSV the live one appends to. The supervisor compares the outside run's extractors with `--live-extractors` (`deepface` by default): `analyze_faces.py` has them on its command line (`--extractors`; without it, both). A `run_analysis.sh` leaves it to the `analyze_faces.py` it started. Before that child exists, and after it ends while the script does the tables, they are read from the variables the script was started with: the `--extractors` inside `EXTRA_EXTRAIR`, else `EXTRATORES`, else both (`EXTRATORES_VIVO` for `vivo-extrair`). When those variables cannot be read, it counts as both. A `wait_pid.sh` still waiting reads no images and holds nothing yet.

So `EXTRATORES=vlm bash Analysis/run_analysis.sh tudo` runs beside the live DeepFace extraction: the warning in the panel says the final analysis is held and the live extraction goes on. An outside DeepFace run stops the live one (it finishes its image) until the outside run ends. The panel's *Extração ao vivo* row then reads *em espera* and names the process, and `external_analysis[].holds_live` in `supervisor.json` says which process holds it. `--out` and `--vlm-csv` are not compared: a VLM run into another CSV still counts as writing `vlm.csv`, which errs on the side of holding.

Two `analyze_faces.py` at once also used to share one progress file, `<out>/progresso_extracao.txt`, each rewriting it every few seconds. `vivo-extrair` passes `--progress-file …/progresso_extracao_vivo.txt`, and the panel shows both files (and lists both under *Logs*).

| Option | Default | Meaning |
|---|---|---|
| `--interval` | 30 | Seconds between passes |
| `--grace` | 180 | Seconds without a queue process before the queue counts as ended |
| `--live-every` | 600 | Seconds between two rounds of partial tables and figures |
| `--extract-pause` | 60 | Seconds between two live extractions; doubles, up to an hour, after runs that read nothing new |
| `--live-extractors` | `deepface` | `deepface,vlm` adds the VLM to the live extraction; it then uses the GPU the queue is using, and an outside VLM run holds it too |
| `--live-bootstrap` | 1000 | Replicates of the partial tables |
| `--nice`, `--threads` | 15, half the cores | Priority and TensorFlow threads of the live extraction |
| `--no-live` | off | Only wait and run the final analysis |
| `--no-auto-final` | off | Never start the final analysis on its own |

**What to expect on the first day.** The supervisor starts with every image already rendered still unread — about 33,600 if the seven diffusers architectures are done. DeepFace with the body classifier took 4 s per image on a 2-core machine (`Analysis/README.md`); the host's pace is not measured yet, so the catch-up is somewhere between several hours and more than a day. The extraction takes image 0 of every cell, then image 1, and so on, so the partial tables cover every cell from the start and sharpen as it goes. The partial tables took 10 s and the 52 figures 38 s on a synthetic corpus of 14,000 rows.

## Starting and stopping the queue from the page

The operator's box in the *Fila* tab starts `Results/compiler_fila.sh`: `compiler_all_.sh` with the arms as arguments.

```bash
bash Results/compiler_fila.sh --diffusers todos --hunyuan todos                  # compiler_all_.sh
bash Results/compiler_fila.sh --diffusers "LLMs Auditabilty" "Draw Auditability" \
                              --hunyuan todos                                    # compiler_restante.sh
bash Results/compiler_fila.sh --hunyuan "Naive Appending"                        # one arm's HunyuanImage-2.1
bash Results/compiler_fila.sh --listar --diffusers todos                         # what would run, and exit
```

It sources the same `progress.sh` and calls the same `compiler.sh` and `compiler_hunyuan.sh`; the existing queue scripts are untouched.

- **Starting** is refused while any queue or generation script runs. *Conferir o que seria regravado* lists, per arm, how many images of the seven diffusers models the run would write over; the start needs the confirmation box ticked after that. The log goes to `Results/compiler_fila_<date>_<time>.log`.
- **Stopping** needs the word `PARAR` typed. It ends the queue scripts first, oldest first, so that none starts its next stage, then the generation scripts. A diffusers script stopped this way starts from zero the next time; HunyuanImage-2.1 resumes from its checkpoint.

## Access

With `--share` the panel is reachable by anyone who has the link, so it always asks for a user and a password there. Two accounts are created on the first run, with random passwords kept in `state/credentials.json`, readable by the owner only:

| Account | Can |
|---|---|
| `operador` | See everything; start and stop the queue and the supervisor |
| `visitante` | See everything; change nothing |

The actions are checked on the server, not hidden in the page: the read-only account calling them directly is refused. `--no-auth` is accepted only on `127.0.0.1` without `--share`.

**What an account sees:** the numbers, the logs (which hold paths, and command lines in the process table), thumbnails of the generated images, the tables and the figures. **What the page serves as files:** the thumbnails, the figures and the tables — not the original images, not the extraction CSVs, not `state/`, nothing else of the repository. The tests fetch the password file, a queue log, an original image and the root README through the page's file route as the read-only account and require a refusal.

The operator's password starts and stops jobs on the GPU. Send colleagues the `visitante` account.

## Tests

```bash
conda activate dashboard
python Dashboard/test_dashboard.py      # about a minute; exits non-zero on a failure
```

**Not while the real supervisor or panel runs from this folder.** The tests stop "the supervisor" and "the panel" as the monitor finds them, and the real ones would be found too, so the script refuses to start (exit code 2) and names them. To run the tests while they run, copy the code and run the copy, which does not take the real processes for its own:

```bash
D=$(mktemp -d); mkdir "$D/Dashboard" "$D/Analysis"
cp Dashboard/*.py Dashboard/run_dashboard.sh "$D/Dashboard/"; cp Analysis/*.py Analysis/run_analysis.sh "$D/Analysis/"
(cd "$D" && python Dashboard/test_dashboard.py)
```

They build a synthetic tree in a temporary folder — one-pixel PNGs in the real layout, three images per cell — with stand-ins for the generation scripts (a `python FLUX.1-dev_prompts.py` that sleeps, started from the arm folder as the real one is), a queue log in `pg_log`'s format and stand-ins for the four stages of `run_analysis.sh`. 127 checks:

1. Which command lines are taken for the queue, the generation and the analysis, and which are not (`vim compiler_all_.sh`, `tail -f compiler_all.log`); a real process found with its arm and start time; the same script in another copy of the project marked as foreign; which CSVs an outside analysis writes (`--extractors`, the `analyze_faces.py` a `run_analysis.sh` started, `EXTRATORES` and `EXTRA_EXTRAIR` read from a real process).
2. The queue log read back: start, end, exit code, a HunyuanImage-2.1 restart, a HunyuanImage-2.1 arm given up.
3. Images counted, since a moment and per hour; an empty file, an index past the cell and other names left out.
4. The state of every script, and the warnings.
5. Every view renders; text read from a file is escaped; both progress files of the extraction shown and listed.
6. The supervisor from its first pass to the end: live extraction and partial tables while the queue runs; an outside VLM-only extraction left to run beside the live one, which goes on; stepping aside for an outside extraction that writes `deepface.csv`, with the panel saying so; a queue stopped with images missing; a complete corpus with a failed script in the log; the automatic start switched off, then on; the final analysis run once, with HunyuanImage-2.1; nothing repeated on a restart; a forced run with an image missing, without HunyuanImage-2.1, and its failure reported.
7. The actions: what is refused, what is stopped; `stop-dashboard` with no panel running ends an orphaned tunnel started from this folder and leaves alone one from another folder and one whose Gradio app is still running (stand-ins named like `frpc`, POSIX only).
8. The panel, started on a free port with `--share` against a stand-in for Gradio's tunnel binary (in a temporary `HF_HOME`, so no link is opened; POSIX only): no reading without a login; passwords absent from the log; seven actions refused to the read-only account; the operator's confirmations; the file route; the public link written to `links.json`; `stop-dashboard` ends both the panel and its tunnel.

`TR_KEEP_TEST_OUTPUT=1` keeps the temporary folder.

## Not covered

- **The GPU host.** Paths of conda, `nvidia-smi` with the RTX Pro 6000, the real logs of this campaign: the first run there is the first test of each. `python Dashboard/monitor.py` and `python Dashboard/supervisor.py --once` show what the monitor and the supervisor make of the real state without starting anything.
- **The public link**, and Gradio's tunnel from the lab's network.
- **Gradio 5 or 7.** `environment-dashboard.yml` pins the series the panel was written with.
- **The log format of earlier weeks.** Start, end and exit code are read from lines as `progress.sh` writes them today; a script run before `progress.sh` existed has no such lines and shows as *imagens presentes*.
- **Stale files after a crash.** A diffusers script that crashes leaves the previous run's images in the cells it did not reach. The supervisor relies on the queue log to notice; where the log has no line for that script, a crashed arm is indistinguishable from a finished one, in the grid and for the automatic start.
