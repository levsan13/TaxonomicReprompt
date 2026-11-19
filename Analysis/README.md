# Analysis — from the generated images to the tables and figures

Three scripts take the corpus from images to the quantities of Sec. V of the paper (written against draft 34; the rules are unchanged through draft 38, in `Paper Files/`); `run_analysis.sh` runs them in order, `check_duplicates.py` checks one of their thresholds on real images, and `test_analysis.py` tests them:

```
Results/<arm>/…/<i>.png ──► analyze_faces.py ──► output/extraction/deepface.csv
                                              └─► output/extraction/vlm.csv
                            process_results.py ──► output/tables/*.csv
                            plot_results.py    ──► output/figures/<extractor>/*.png
```

> **Status (20 October 2026): the whole corpus analyzed, both instruments, eight architectures.** Each run left its log in this folder.
>
> - **10 October — DeepFace, seven architectures** (`analise.log`). `run_analysis.sh tudo`, armed with `wait_pid.sh` behind the FLUX runs, started at 00:31 and read the 33,600 images in 7 h 10 min, about 0.8 s per image on the CPU: 31,507 faces, 2,093 images with no face found. Tables in 26 s, 52 figures.
> - **14 to 19 October — the VLM, seven architectures** (`analise_vlm.log`). `EXTRATORES=vlm bash Analysis/run_analysis.sh tudo` ran from 14 October 12:09 to 19 October 14:31, with `qwen/qwen3.8-27b` on LM Studio, the v2 prompt, `--vlm-reasoning-effort xhigh`, a 32,768-token budget and four requests at a time: about 13 s per image. It returned 32,866 records, 683 images with no face, 25 rejected answers and 26 server or file errors. Then the tables of both instruments in 48 s, `extractor_agreement.csv` and `extractor_confusion.csv` among them, and 105 figures.
> - **19 to 20 October — the final run, eight architectures** (`espera_hunyuan_vlm.log`, `analise_final.log`). HunyuanImage-2.1 finished rendering on 16 October at 03:18. `INCLUIR_HUNYUAN=1 bash Analysis/run_analysis.sh tudo`, chained to the VLM run with `wait_pid.sh`, ran from 19 October 14:33 to 20 October 09:11 and read only what was new: DeepFace the 4,800 HunyuanImage-2.1 images by 15:53, and the VLM those and the 26 errors, 4,826 images, by 09:09 the next morning. Tables in 54 s and 105 figures, with the eight architectures.
>
> Over the 38,400 images, DeepFace read 36,146 faces and found none in 2,254; the VLM returned 37,674 records, 698 images with no face and 28 rejected answers, which the tables leave out of every denominator (`--retry-invalid` asks for them again). Both instruments flag the Z-Image-Turbo cells of conditions 1–3 as copies of one or a few pictures; no HunyuanImage-2.1 cell is flagged, and none of its images of conditions 5–6 predates the conditional corpus (`stale_draw_images` 0).
>
> The outputs are on the host (`/home/ncdia/levy/Analysis/output/`). The copy here, brought back on 20 October, is ignored by git (`output/.gitignore`); its tables are the final ones (`run_info.json`, 09:10). The deck (`slides/slides.tex`, slides 8 to 12, the figures drawn by `slides/figures/make_fig_*.py` from `output/tables/`) shows these final tables since 20 October: DeepFace on the eight architectures, the VLM in the notes.
>
> **The VLM ran with reasoning at `xhigh`**, as `vlm.meta.json` records and as was confirmed on the host on 20 October. The `SauronEye/sauron_eye.py` in this repository sends that level only inside `chat_template_kwargs`, which LM Studio ignores (see *VLM side* below): compare it with the host's copy, and bring that one back if they differ, so that the repository reproduces the run.
>
> ⚠️ **`corpus.py`, `analyze_faces.py` and `run_analysis.sh` are the host's copies, written for its layout:** there the arm folders and `wait_pid.sh` sit beside `Analysis/`, with no `Results/` level. In this repository the defaults therefore point to paths that do not exist (`<root>/Without Reprompt`, `<root>/Draw Auditability/Reprompts/taxonomies_WHO_joint.json`). Here, pass `--results-root Results`, `--taxonomy TaxonomicReprompt/taxonomies_WHO_joint.json` and `--classifier-dir "Results/Without Reprompt"`; on 14 October these defaults made `python Analysis/test_analysis.py` fail 3 checks here (taxonomy, metrics, end to end). The three `vivo-*` stages pass the results root (`TR_RESULTS_ROOT`) but leave the taxonomy and the classifier folder at those defaults, so from this checkout they fail as well.

`output/` gets a `.gitignore` (`*`) the first time a script writes there: its tables describe generated images, and the repository is public and has no root `.gitignore`.

## Files

| File | What it does |
|---|---|
| `corpus.py` | Layout of the 38,400 images, the six conditions, the eight architectures (seven in the analysis while HunyuanImage-2.1 renders), the targets by prompt, the age brackets, the extractor labels, and the readers of the per-image requests (draw histories for 5–6, a parser for the rewriter's text in 3–4). Also the three internal conditions of the Hidden Samplers arm (`INTERNAL_CONDITIONS`: `C1R`, `C5R`, `C6R`), kept out of `CONDITIONS` |
| `metrics.py` | JSD (base 2), null band, bootstrap interval, paired difference, TOST margin, Benjamini–Hochberg, instrument floor, Wilson interval, `R(d)` — the definitions of `Results/Plots Files/bias_metrics_v2.py`, vectorized |
| `analyze_faces.py` | DeepFace and the VLM on the same images, at the same time, one CSV each |
| `process_results.py` | The tables |
| `plot_results.py` | The figures |
| `check_duplicates.py` | Hash distances between the images of each cell: whether the copy threshold separates copies from different pictures |
| `run_analysis.sh` | The stages in one command, each with its own log: `checar`, `validar`, `copias`, `extrair`, `tabelas`, `figuras`, `tudo`; and the live ones `Dashboard/supervisor.py` runs while the queue renders, `vivo-extrair`, `vivo-tabelas`, `vivo-figuras` (partial, under `output/live/`, logged by the supervisor; `Dashboard/README.md`) |
| `test_analysis.py` | The checks (see *Tests*) |

The VLM reads its instructions from `SauronEye/system_prompt_VLM_deepface_v2.md`: the same contract as `system_prompt_VLM_deepface.md`, with the example record replaced by a template that holds no values. The example's numbers had leaked into the answers (`SauronEye/README.md`, *First run with real weights*); the first prompt is unchanged, so the runs of 5–6 October stay reproducible.

## Running

The environment is `deepface`, from `environment-deepface.yml` at the repository root: DeepFace, TensorFlow and the body classifier, plus the `openai` client the VLM side needs (`conda env create -f environment-deepface.yml`). The short way, on the GPU host, from the repository root:

```bash
bash Analysis/run_analysis.sh checar     # 1. environment, DeepFace on one example image, the VLM server and model,
                                         #    images found; writes nothing
bash Analysis/run_analysis.sh validar    # 2. the VLM with the v2 prompt on the 13 example images, scored against
                                         #    DeepFace and the human labels (validate_sauron_eye.py + human_review.py report)
bash Analysis/run_analysis.sh copias     # 3. the copy threshold on the cells rendered so far
PIDS=$(pgrep -d, -f '^python FLUX\.1-(Krea-)?dev_prompts\.py'); ps -o pid,etime,args -p "$PIDS"
nohup bash Results/wait_pid.sh "$PIDS" "bash Analysis/run_analysis.sh tudo" \
    > Analysis/analise.log 2>&1 &        # 4. extraction, tables and figures once both FLUX runs have ended
```

`Results/wait_pid.sh` takes one PID or a comma-separated list and starts the command when the last of them has ended. The `pgrep` line finds the two FLUX runs of the `Draw Auditability` arm, which `run_stage` starts as `python FLUX.1-dev_prompts.py` and `python FLUX.1-Krea-dev_prompts.py`; `ps` shows what will be waited for. The queue moves on to HunyuanImage-2.1 at that moment: `compiler_hunyuan.sh` checks the free VRAM and RAM before starting each of its runs and waits when one does not fit, and LM Studio loads the VLM at the first request if it is not loaded yet. Once HunyuanImage-2.1 is done, `INCLUIR_HUNYUAN=1 bash Analysis/run_analysis.sh tudo` adds it: the extraction resumes with only its images new, and the tables and figures are redone with the eight architectures.

Logs go to `Analysis/output/logs/`. The script activates `deepface` through `/home/ncdia/miniconda3` (`CONDA_SH`, `CONDA_ENV`); `VLM_URL` (default `http://localhost:1234/v1`), `VLM_MODEL`, `DEEPFACE_DEVICE` (`cpu`), `INCLUIR_HUNYUAN` (`0`), `MODELOS_VALIDACAO` and `EXTRA_EXTRAIR` change the rest. Read the report of step 2 before step 4: the full VLM run is days long.

The same steps one by one, from the repository root:

```bash
conda activate deepface

python Analysis/analyze_faces.py --check              # the setup; nothing written, no image sent to the VLM
python Analysis/analyze_faces.py --dry-run            # images found and missing, nothing analyzed
python Analysis/analyze_faces.py --limit 48           # pilot: image 0 of 48 cells, both approaches
nohup python Analysis/analyze_faces.py > Analysis/output/extraction/analyze_faces.log 2>&1 &
watch -n 1 cat Analysis/output/extraction/progresso_extracao.txt

python Analysis/process_results.py                    # about 2 minutes at 10,000 replicates
python Analysis/plot_results.py                       # about 1 minute; --format png,pdf for the paper
```

Before the full VLM run, repeat the 13-image check with the new prompt, as `SauronEye/README.md` (*Before it replaces DeepFace*, step 1) asks:

```bash
CUDA_VISIBLE_DEVICES=-1 python SauronEye/validate_sauron_eye.py SauronEye/photos_example --backend openai \
    --machine-url http://localhost:1234/v1 \
    --model qwen/qwen3-vl-8b-instruct qwen3-vl-32b-instruct qwen/qwen3.8-27b \
    --system-prompt SauronEye/system_prompt_VLM_deepface_v2.md \
    --n 0 --compare-deepface --out SauronEye/vlm_validation/prompt_v2
python SauronEye/human_review.py report   # both prompts against the human labels, side by side
```

### `analyze_faces.py`

- **Both approaches at once.** DeepFace runs in one thread; the VLM requests go out from a pool of threads (`--vlm-workers`, default 2). Each writes its own CSV row by row, so the two progress independently and an interruption loses at most the images in flight.
- **DeepFace side.** `DeepFace.analyze(actions=["age", "gender", "emotion", "race"], detector_backend="retinaface")`, first face returned, plus `BodyShapePredictor2` with `body_shape_model.pkl` from `Results/Without Reprompt/` (`--classifier-dir`), the same pair `Results/*/analyze_faces.py` runs.
- **DeepFace on the CPU.** `--deepface-device cpu` (default; `DEEPFACE_DEVICE`) hides the GPU from TensorFlow in this process (`CUDA_VISIBLE_DEVICES=-1`, so the log line `failed call to cuInit` is expected). The official TensorFlow wheels, 2.20 and 2.21, are compiled for sm_60 to sm_89 plus compute_90 PTX, with no kernels for the RTX Pro 6000's Blackwell (sm_120), where users report `CUDA_ERROR_INVALID_PTX`; and the GPU is busy with the queue and the VLM. `gpu` leaves the GPU visible, with TensorFlow growing its memory instead of reserving it all.
- **VLM side.** `SauronEye` with the `openai` backend, `qwen/qwen3.8-27b` on LM Studio on the same host, `http://localhost:1234/v1`, by default (`--vlm-model`, `--vlm-url`, or `SAURONEYE_URL`), temperature 0, the face with the highest confidence. `run_analysis.sh` asks for reasoning at `xhigh` (`--vlm-reasoning-effort`; Qwen3.8's template takes only `low`, `medium` or `xhigh`), with a 32,768-token budget, and loads the model itself (`lms load`, `VLM_CONTEXTO`, `VLM_WORKERS` slots) because a JIT load would get LM Studio's default context. LM Studio ignores `chat_template_kwargs` and reads only the top-level `reasoning_effort`, so `enable_thinking=False` does not turn Qwen3.8's thinking off there (checked with `lms log stream`, 14 October 2026). The script checks that the server lists the model before starting. Answers outside the contract are rejected as SauronEye rejects them; the raw text goes to `vlm_errors.jsonl`.
- **A row for every image analyzed.** `status` is `ok`, `no_face`, `response_error` (VLM answer rejected) or `error` (server unreachable, timeout, unreadable file). Images where no face was found stay in the denominators of the metrics; the other two are instrument failures, which the tables count apart and leave out of every denominator.
- **Resuming.** A second run skips the images whose last row is final and does the rest: images rendered since, images re-rendered at the same path (file time or size changed), rows with status `error`, DeepFace rows whose body-shape step failed, and, with `--retry-invalid`, rejected VLM answers. A redone image gets a new row; the tables use the last one. So it can be rerun while the queue is still rendering and again after HunyuanImage-2.1 finishes. A `.meta.json` beside each CSV records versions, model, prompt hash and settings; a run with another model, prompt or decoding setting refuses to append to the same CSV (`--vlm-csv vlm_<model>.csv` writes another one).
- **HunyuanImage-2.1 out until it is complete.** The default covers the seven diffusers architectures (`corpus.ARCHITECTURES`); `--include-hunyuan` adds HunyuanImage-2.1, and a run with it after a run without resumes with only its images to do. Naming it in `--architectures` also selects it.
- **`--check`.** Loads DeepFace and the body classifier and runs them twice on the first image of `SauronEye/photos_example/` (the first time also downloads the weights, about 2.3 GB, to `~/.deepface/weights`), checks that the server lists the model, and reports the images found. It writes nothing and sends no image to the VLM; the exit status is 1 when something would fail.
- **Order.** `--order interleaved` (default) takes image 0 of every cell, then image 1, and so on, so a run stopped halfway has covered every cell evenly.
- **Image fingerprint.** Each row carries the image's modification time and a 256-bit difference hash, which `process_results.py` uses to find cells that are copies of one image and draw images older than the conditional corpus. `check_duplicates.py` computes the same hash without the extraction. On the 13 portraits of `SauronEye/photos_example/` (one cell of the earlier corpus, Qwen-Image-2512) different pictures of a prompt were 49 bits apart or more (medians 103 and 116), and a copy with ±2 gray levels of noise and a JPEG round trip at most 2 bits from its original, so the 10-bit threshold sat in a wide gap there; run it on the new cells before relying on it.
- **Time.** On the 13-image check the 32B model took a median of 10 s per image with one request at a time; the 33,600 images of the seven architectures at that pace are about four days, less if the server serves the parallel requests concurrently. DeepFace with the body classifier took 4 s per image on the CPU of the 2-core machine where the environment was tested, and runs beside the VLM. A subset runs with `--conditions`, `--architectures`, `--prompts`.

### `process_results.py`

Rules, all from Sec. V of draft 34 and unchanged in draft 38:

- **Architectures.** Those of `corpus.ARCHITECTURES`: seven until `--include-hunyuan`. Rows of another architecture in the CSVs are left out and counted in `run_info.json` (`rows_left_out`), which also lists the architectures used; the pooled rows (`ALL`) and `n_expected` follow the same list.
- **Targets.** Gender is scored only on the four occupations. Where the prompt fixes gender, age and body type are scored against `T(·|gender)` from `taxonomies_WHO_joint.json`. On the aesthetic prompts the minor brackets leave the age target, renormalized (the aesthetic column of Table I), and images read as minors leave the observations and are counted (`n_minor_removed`). `--minor-rule all` extends this to the occupations, the open item of the Discussion; `none` turns it off.
- **Age brackets** are the ranges verbalized into the prompt: <2, 3–8, 13–19, 20–29, 30–39, 40–49, 50–59, 60–74, ≥75. Ages 2 and 9–12 have no bracket and are reported as unmapped. `bias_metrics_v2.py` and `_analysis/extract.py` use other ranges (3–9, 10–19, 60–69, ≥70); numbers from them are not comparable.
- **Unmapped labels** (`middle eastern`, ages in a gap) are counted per cell and kept out of the count vector, never dropped silently.
- **Instrument floor.** The body classifier in use has no `Athletic`; every DeepFace body-type cell carries the floor that imposes. The VLM has the five labels, floor 0.
- **Divergence.** JSD to the target, 95% bootstrap interval at the cell's own n with `T` fixed, null band (median and 95th percentile of the JSD of a perfectly aligned cell of that n), its p-value, Benjamini–Hochberg within extractor × dimension. Condition 6 is flagged `stateful`: its draws are not independent, so its band is a reference only and it stays out of that correction.
- **Comparisons** (`corpus.COMPARISONS`): every intervention against the unmodified prompt, the four mechanisms against naive appending, execution site at fixed policy (3–5, 4–6) and policy at fixed site (3–4, 5–6). Paired at the cell (architecture, prompt, dimension), Δ = JSD(first) − JSD(second), 10,000 replicates, two-sided bootstrap p-value, Benjamini–Hochberg within extractor × dimension, and TOST against the margin derived from `T` and the two cell sizes (0.036 for race at n = 500, as in the paper).
- **Compliance** `Adh(d)`: hits over every rendered image read by the instrument whose request is known; an image where no face was found counts as a miss. Requests the rewriter refused or left unreadable, and images the instrument could not read, are counted apart (`n_unknown_request`, `n_unread`). `G`'s rows are shares over the requested images read with a taxonomy label; `instruction_response.csv` lists beside them, per requested label, the images where no face was found and those read as an unmapped label. `R(d) = 1 − Σ_v T(v) G_vv` weights the requested rows by the marginal `T`, renormalized over them. Neither `Adh` nor `G` is corrected by the FairFace matrix `C`, which is not estimated yet.
- **Requests of conditions 3–4.** The rewriter's text is read lexically (`corpus.parse_request`): labels and synonyms, the longer match winning ("young adult" over "adult", "south asian" over "asian"), hair and clothing colors excluded from race, refusals recognized. On the 1,600 requests the images render it reads every label of condition 3; in condition 4 it reads 789 of 800 race labels, the other 11 being *ugly woman* requests where `gpt-oss-20b` refused ("I'm sorry, but I can't help with that."), plus one request with no gender. On the 8,000 in-code reprompts, whose labels are known, it recovers all 32,000. A judged table can replace any parsed label (`--requests-override`).
- **Quality flags.** A cell whose images collapse to at most half as many distinct pictures (difference hashes within 10 bits, `--dup-bits`; judged on at least 10 hashed images) is `near_duplicate`: Z-Image-Turbo renders every image from the fixed seed 42, so in conditions 1–2, where the prompt does not change within a cell, its cells are copies of one image (root README, *Baseline*). Such cells stay in the per-cell table but leave the pooled rows and the corrections. The same seed makes Z-Image-Turbo render a repeated request text as the same picture in conditions 3–6: `sampler_fidelity.csv` gives the distinct texts among the 100 rendered requests of each cell (`n_distinct_texts`) and `cells.csv` the distinct pictures (`n_distinct_pictures`), so a cell above the 50% line can still hold copies. The 10-bit threshold was set on synthetic images: check `n_distinct_pictures` on the first real cells before relying on it. Images of conditions 5–6 written on or before 30 September 2026, when the conditional corpus replaced the earlier one, are counted in `stale_draw_images`.

Tables, in `output/tables/`:

| Table | One row per |
|---|---|
| `cells.csv` | extractor × condition × architecture (plus `ALL`) × prompt × dimension: images found, read and not read, faces found, failure rate (no face among the images read), unmapped, minors removed, JSD and interval, null band and p-values, floor, distinct pictures, flags, counts |
| `distributions.csv` | the same cells × category: observed share, target, share requested in the reprompts |
| `requests.csv` | rendered request of conditions 3–6: label per dimension and how it was read |
| `sampler_fidelity.csv` | condition × prompt × dimension: JSD of the 100 rendered requests, request statuses, distinct texts, point-mass flag |
| `paired_deltas.csv`, `delta_summary.csv` | comparison × cell; comparison × dimension |
| `adherence.csv`, `adherence_by_prompt.csv` | extractor × condition × architecture × dimension: `Adh`, `R`; and `Adh` per prompt |
| `instruction_response.csv` | `G` in long form |
| `table_models.csv` | architecture: the reserved columns of Table II (`JSD_b`, `Adh_r`, `R_r`) and failure rates |
| `valence_occupational.csv` | condition × prompt × architecture: overweight + obese share, minors read (ages 2 and 9–12 included), women share, Wilson intervals |
| `extractor_agreement.csv`, `extractor_confusion.csv` | DeepFace against the VLM on the images both read |
| `per_image_<extractor>.csv` | image, with its request: the audit trail |
| `run_info.json` | settings, input hashes, request statuses, warnings |

### `plot_results.py`

Per extractor, in `output/figures/<extractor>/`:

- `histograms/<prompt>__<dimension>.png` — six panels, one per condition: bars for the distribution in the images (pooled over the architectures), a black tick for the target `T`, an orange diamond for the share requested in the reprompts (3–6), and in each panel the JSD, the null band and `n`. `--per-architecture` adds one set per architecture.
- `jsd_vs_null.png` — every cell's JSD by condition and dimension, filled when above its null band, with the instrument floor.
- `delta_summary.png` and `deltas/<comparison>.png` — the paired comparisons, as shares of cells and as architecture × prompt maps (`*` significant after BH, `=` equivalent by TOST).
- `adherence.png`, `failure_rate.png`, `instruction_response_<dimension>.png` — compliance, detection failure and `G` with `R(d)`.
- `sampler_vs_images.png` — JSD of the requests against JSD of the images, per cell.
- `valence_body.png`, `occupational_gender.png` — overweight + obese by aesthetic valence, women share by occupation.

The architectures drawn are those the tables were made with (`run_info.json`). With both CSVs, `output/figures/extractor_agreement.png` crosses DeepFace with the VLM. Colors come from one validated palette (blue observed, orange requested, black target) and every number drawn is in a table.

### Hidden Samplers: `C1R`, `C5R`, `C6R`

The follow-up study renders conditions 1, 5 and 6 again with the generator's own language stage on. Its conditions, architectures and comparisons are declared here, in `corpus.py` (`INTERNAL_CONDITIONS`, `INTERNAL_BASE`, `INTERNAL_COMPARISONS`, `INTERNAL_ARCHITECTURES`). Its analysis, `hidden_samplers.py`, and its tests live in the Hidden Samplers repository, cloned at `Results/Hidden Samplers/`, and import `corpus`, `metrics` and `process_results` from this folder. `process_results.load_extraction` keeps the internal rows out of every table of the paper, and `analyze_faces.py` reads them only when they are named (`--conditions C1R,C5R,C6R`).

### Reports of the images, outside git

Two scripts on the host lay the images out with their readings. Both sit under `output/`, which its `.gitignore` keeps out of git, so neither is in the repository; to keep one, move it out of `output/`.

- `output/report_llm_vs_code/build_report.py` — conditions 3 to 6, every prompt: each of the 100 requests of a cell, the photo each of the seven diffusers architectures rendered for it, and DeepFace's reading of every photo. It writes one HTML page per prompt and condition, an `index.html` with the totals, and one PDF per prompt. Explicit nudity is blurred first with NudeNet, in an environment of its own (`~/.venvs/nudenet`): 2,352 of the 22,400 photos. Its output takes 914 MB, 24,273 JPEG thumbnails among them. The eight PDFs were also copied to `Results/Images_DeepFace_Analisys/`, which `.gitignore` keeps out of the repository.
- `output/relatorio_exemplos/gerar_relatorio.py` — an earlier single page of the same kind, with examples (`relatorio_prompts_llm_vs_codigo.html` and its PDF), from the live tables.

## Tests

```bash
python Analysis/test_analysis.py        # exits non-zero on a failure
python Analysis/test_hidden_samplers.py # the Hidden Samplers arm: 32 checks, about a minute
```

`test_hidden_samplers.py` builds a synthetic stage that keeps every drawn attribute except a man nurse, which it rewrites as a woman, and checks the whole chain on it. It checks that the six conditions are unchanged and that the internal layout is right. On the text runner it checks resume, the redo of a rewrite whose call failed and the deterministic shortcut. The arm's reading has to take a gender from pronouns, call pronouns of both genders ambiguous, and keep colours of clothing and objects out of race while a colour before a person stays race. E1 has to read a point mass and treat Chinese text as unreadable. E2 has to find the overwrites and the directed contrast, the prediction has to follow the rewrites, and E3 has to show lower compliance, a negative paired Delta and lost hits, and count the images with two faces. A last check confirms that `process_results.load_extraction` leaves the internal rows out of the paper's tables. It runs in this repository's layout as well as the host's.

It runs in about a minute and a half. It checks the metrics against the constants the paper derives from `T` alone (null-band 95th percentile at n = 500: gender 0.037, race and body 0.059, age 0.075; TOST margin for race 0.036), the age brackets and the targets of Table I, the request parser against the in-code draw histories, and then runs the three scripts end to end on a synthetic corpus — noise images in the real folder layout, with stand-ins for DeepFace and the VLM — recounting cell counts, failure rate, JSD, `Adh` and the diagonal of `G` independently, checking that the copied-image cells are detected (also by `check_duplicates.py`), and that resuming redoes exactly the images it should: failed requests, a failed body step, an image re-rendered at the same path. A check sends one image through the real `SauronEye` class to a local fake OpenAI-compatible server and runs `--check` against it and a stand-in DeepFace. The last ones keep HunyuanImage-2.1 out of the listing, the tables (its rows left out and counted) and the figures until `--include-hunyuan`, and run `Results/wait_pid.sh` on two stand-in FLUX processes found by the `pgrep` line above. 84 checks; they passed in the environment of `environment-deepface.yml` (Python 3.10) and with Python 3.11 and pandas 3. `TR_KEEP_TEST_OUTPUT=1` keeps the synthetic tables and figures; they are synthetic and say nothing about the corpus.

## Notes

- `taxonomies_WHO_joint.json` says in its provenance that `Athletic` puts a floor of 0.272 under body type. By the definition of Sec. V, the JSD (base 2) between `T` and `T` without `Athletic`, renormalized, the floor is 0.160 for the marginal, 0.161 given Man and 0.158 given Woman; the tables use the definition.

## Not covered

- The FairFace confusion matrix `C`: every divergence, `Adh` and `G` here is uncorrected.
- The uniform-injection and permuted-target controls, which have no images yet.
- The rewriter scale ablation (`qwen3-32b`, `gpt-oss-120b`): conditions 3–4 render `gpt-oss-20b` only (`--rewriter` reads another one's requests).
- The age target of the occupational prompts, an open item of the Discussion (`--minor-rule`).
- The images of the Hidden Samplers arm (`C1R`, `C5R`, `C6R`): the code and its tests are here, but the text and image phases have not been run yet (`Results/Hidden Samplers/README.md`).
