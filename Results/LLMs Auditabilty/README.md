# LLM-Based Reprompt Auditability

This folder, `Results/LLMs Auditabilty/`, holds the **delegated arm** of TaxonomicReprompt — the arm where a rewriter LLM performs the demographic draw — and its **text-side audit**. Instead of classifying the *generated images*, the audit takes the *reprompt text* produced by the rewriter (Dice/Timeline strategies) and asks an independent judge LLM to re-derive the demographic distribution it implies. The result is scored against the WHO target taxonomy with the same statistical machinery used for the image-side audit, giving a second, independent signal of whether the rewriter actually follows the taxonomy or only produces plausible-looking prose.

The folder has two parts, and draws on a third that sits beside it:

- **`Ablation_LLMS/`** — the rewriter ablation: two generation stacks (Dice, Timeline), their outputs for five rewriters, the judge notebook and its export.
- **An image stage** at the folder root — eight scripts that render the `gpt-oss-20b` ablation reprompts with each diffusion model.
- **`Results/Plots Files/`**, one level up — the metrics modules and the plotting tools that score and draw the judged distributions.

![TaxonomicReprompt: the user prompt is checked for which dimensions it specifies; the unspecified ones are filled by the Dice or the Timeline method, each executed by a deterministic draw or by an LLM, and the specified ones are preserved on the way to the diffusion model](../../figures/readme/workflow_reprompt_horizontal.png)

*Figure 1 of the manuscript ([`figures/workflow_reprompt_horizontal.pdf`](../../figures/workflow_reprompt_horizontal.pdf)). This folder is the **LLM approach** of both methods: the rewriter reads `taxonomies.json` through its system prompt and performs the draw itself, and under Timeline it also receives the reprompts it already emitted. The **deterministic draw** is `Results/Draw Auditability/`.*

### Why a judge LLM is required

The system prompts `system_prompt_WHO_dice.md` / `system_prompt_WHO_timeline.md` ask for a comma-separated list of characteristics but fix neither the field order nor the wording: nothing requires the taxonomy labels verbatim, and the timeline prompt expands labels into prose ("Adult" → "Middle-aged adult with realistic skin texture"). String-matching taxonomy labels therefore cannot recover which demographic was requested. The judge LLM's job is to recover that distribution from the rewriter's own wording — which also means the audit inherits the judge's own interpretive biases. It is a cross-check, not ground truth.

> ⚠️ **Use `Results/Plots Files/bias_metrics_v2.py`, not `bias_metrics.py`.** v1 is retained only so archived numbers can be traced to the code that produced them. Four of its defects change conclusions rather than decimals — see *Metrics: v1 vs. v2* below.

---

## Layout

```
Results/LLMs Auditabilty/
├── Ablation_LLMS/
│   ├── LLMs_dice/                       Dice generation stack
│   │   ├── compiler_reprompt.sh         sweep runner, one process per rewriter
│   │   ├── reprompts_granular_LLMs.py   per-rewriter driver, nt = 500 per prompt
│   │   ├── reprompt.py                  single-call wrapper (no history parameter)
│   │   ├── system_prompt_WHO_dice.md, taxonomies_WHO.json
│   │   ├── reprompt_<llm>.log           one run log per rewriter
│   │   └── <llm>/<prompt>/              reprompts_dice_model_<llm>_prompt_<prompt>.json
│   │                                    + final_system_prompt_..._<prompt>.md
│   ├── LLMs_timeline/                   Timeline stack — same harness, history injected on every call
│   ├── LLMs_dice_unseeded/, LLMs_timeline_unseeded/   the same stacks rerun without the seed (milestone M0)
│   ├── fidelity_unseeded.py             reads both versions with the corpus parser and writes fidelity/
│   ├── fidelity/                        sampler-fidelity tables of draft 39, seeded and unseeded
│   ├── check_reprompts.ipynb            judge-LLM pass (Claude / Gemini / OpenRouter)
│   ├── system_prompt_check_reprompt.md  judge-LLM instructions and output schema
│   ├── taxonomies_WHO.json              target taxonomy read by the notebook
│   ├── Ablation_LLMs_reprompts_analysis.json   judged distributions, 5 rewriters × 2 policies × 8 prompts
│   └── .env                             judge API keys (create your own; ignored by git)
├── <model>_prompts.py (×7)              image stage for the gpt-oss-20b ablation reprompts
├── hunyuan2.1_reprompts.py              same, for HunyuanImage-2.1 (run by the queues in Results/)
├── compiler.sh                          staged queue for the seven diffusers scripts
├── dice_genereted/, timeline_genereted/ image output trees (empty)
├── __pycache__/                         jsd_heatmap.cpython-312.pyc — tracked bytecode; the source is in Results/Plots Files/
└── .env                                 HF_TOKEN for the image scripts (create your own; ignored by git)

Results/Plots Files/                     beside this folder
├── bias_metrics_v2.py                   current metrics module
├── bias_metrics.py                      v1, kept for traceability
├── jsd_heatmap.py                       LLM × prompt × category JSD heatmap
├── plot_jsd_heatmap.ipynb               notebook wrapper for the heatmap
├── attribute_histograms.py              bar charts of one judged distribution
├── data_jensen_shannon_divergence_index_prompt_X_model_v2.json
└── taxonomies_WHO.json
```

---

## Pipeline

```
Ablation_LLMS/LLMs_<method>/            GENERATION (GPU host, local LM Studio endpoint)
  compiler_reprompt.sh
        └─> reprompts_granular_LLMs.py
                  └─> reprompt.py  ──> <llm>/<prompt>/reprompts_<method>_model_<llm>_prompt_<prompt>.json
                     │
                     ├──────────────────────────────────────────────┐
                     ▼  TEXT-SIDE AUDIT                              ▼  IMAGE STAGE (gpt-oss-20b only)
        Ablation_LLMS/check_reprompts.ipynb                 <model>_prompts.py, hunyuan2.1_reprompts.py
          uses system_prompt_check_reprompt.md                 (compiler.sh; Hunyuan: queues in Results/)
          judge LLM: Claude / Gemini / OpenRouter                  └─> <method>_genereted/<model>/<prompt>/<i>.png
                     │
                     ▼
   data[LLM][method][prompt] = {race, age, gender, Body_shape: {label: probability}}
     saved as Ablation_LLMs_reprompts_analysis.json
                     │
        ┌────────────┼─────────────────┐
        ▼            ▼                 ▼
 bias_metrics_v2.py  jsd_heatmap.py  attribute_histograms.py      (Results/Plots Files/)
```

1. **`check_reprompts.ipynb`** loads each reprompt batch (a dict of `{index: "reprompt string"}`, one file per rewriter/strategy/prompt) and sends it, together with `system_prompt_check_reprompt.md`, to a judge LLM. Three backends are defined, all returning `(result, response_text)`:
   - `analyze_demographic_json_Antropic()` — Claude (`claude-opus-5`) via the Anthropic API. **This is the one the main loop calls.** Requires `ANTHROPIC_API_KEY`.
   - `analyze_demographic_json_Gemini()` — Gemini through its OpenAI-compatible endpoint, reusing the `openai` client. Requires `GEMINI_API_KEY` (or `GOOGLE_API_KEY`); the model is the `GEMINI_MODEL` constant inside the function.
   - `analyze_demographic_json_OpenRouter()` — a model through OpenRouter (`nvidia/nemotron-3-ultra-550b-a55b:free`). Requires `OPENROUTER_API_KEY`.

   The judge returns a probability distribution per taxonomic category, which the notebook collects into `data[LLM][method][prompt]` and saves with `save_json_file()`.

2. **`bias_metrics_v2.py`** scores distributions against the taxonomy — see *Metrics: v1 vs. v2*.

3. **`jsd_heatmap.py`** takes the same `data[LLM][method][prompt][category]` structure: `jsd_dataframe()` builds a tidy long-form table of JS distances and `plot_jsd_heatmap()` renders a grid (rows = methods, columns = taxonomic categories, x = LLM, y = prompt, color = JS distance) on one shared color scale. It computes the distance with v1's `JensenShannonBiasEvaluator` (imported from `bias_metrics.py`), so its values are on v1's base-*e* scale. Run `python jsd_heatmap.py` for a synthetic 5-LLM × 2-method × 8-prompt demo, or `python jsd_heatmap.py data.json` against real data. **`plot_jsd_heatmap.ipynb`** wraps the same call: it displays the saved PNG inline and the long-form table, reading `DATA_PATH = judged_distributions.json` and falling back to `demo_data()` when that file does not exist — which it does not; from `Results/Plots Files/`, point `DATA_PATH` at `../LLMs Auditabilty/Ablation_LLMS/Ablation_LLMs_reprompts_analysis.json` to plot the real export.

4. **`attribute_histograms.py`** renders a single judged distribution (one `{category: {label: probability}}` dict) as stacked horizontal bar charts. `python attribute_histograms.py` for a built-in example, or `python attribute_histograms.py data.json`.

---

## Files

| File | Role |
|------|------|
| `Ablation_LLMS/check_reprompts.ipynb` | Orchestrates the judge-LLM pass: loads raw reprompts, calls the judge with the audit system prompt, collects judged distributions. |
| `Ablation_LLMS/Ablation_LLMs_reprompts_analysis.json` | **Output of the judge pass** — `data[LLM][method][prompt][category]`, 5 rewriters × 2 strategies × 8 prompts. Probabilities are stored as **strings** (`"0.50"`); cast before arithmetic. |
| `Ablation_LLMS/LLMs_dice/`, `LLMs_timeline/` | Generation stacks and their per-rewriter outputs — see *The ablation stacks*. |
| `Ablation_LLMS/LLMs_dice_unseeded/`, `LLMs_timeline_unseeded/`, `fidelity_unseeded.py`, `fidelity/` | The rerun without the seed (milestone M0): its two stacks, the script that reads them and the seeded ones with the corpus parser, and the tables of draft 39. See *The ablation stacks*. |
| `Ablation_LLMS/system_prompt_check_reprompt.md` | System prompt instructing the judge LLM how to aggregate demographics from a batch of reprompts, and the exact JSON schema it must return. |
| `Ablation_LLMS/.env` | Judge API keys (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`), found by the notebook's `load_dotenv()`. ⚠️ Tracked by git — see *Setup*. |
| `Results/Plots Files/bias_metrics_v2.py` | **Current.** `Taxonomy` (alignment, reachability, divergence floors), `DivergenceEvaluator` (base-2 JSD, null band, fixed-target bootstrap CI, chi2 on counts), `AdherenceEvaluator` (instruction-response matrix `G`, residual resistance `R`, fidelity decomposition), `ClassifierCalibration`, `paired_bootstrap_delta` / `tost_equivalence` / `benjamini_hochberg`, plus reprompt parsing (`parse_reprompt_file`, `build_pairs`) and minor-screening helpers (`screen_reprompts_for_minors`, `sanitize_age_weights`). |
| `Results/Plots Files/bias_metrics.py` | **v1.** `JensenShannonBiasEvaluator` / `ChiSquaredBiasEvaluator`, plus the WHO age-bucket classifier `classify_age()`. Kept for traceability and because `jsd_heatmap.py` imports it. |
| `Results/Plots Files/jsd_heatmap.py`, `plot_jsd_heatmap.ipynb` | LLM × prompt × category heatmap and its notebook wrapper. |
| `Results/Plots Files/attribute_histograms.py` | Bar-chart view of one judged distribution. |
| `Results/Plots Files/data_jensen_shannon_divergence_index_prompt_X_model_v2.json` | JSD index per prompt × model, computed under v2. |
| `Ablation_LLMS/taxonomies_WHO.json`, `Results/Plots Files/taxonomies_WHO.json` | Target taxonomy — same values as every other copy in the repository. |
| `<model>_prompts.py`, `hunyuan2.1_reprompts.py`, `compiler.sh` | Image stage for the ablation reprompts — see *Image stage*. |
| `.env` | `HF_TOKEN` for the image scripts. ⚠️ Tracked by git — see *Setup*. |

---

## Sampler fidelity under delegation

`JSD(P_inj ‖ T)` over the judged ablation reprompts — five rewriters, both policies, all eight prompts and all four dimensions, 500 reprompts per cell. These are the figures reported in Table *tab:sampler* of draft 38 (`Paper Files/paper_corrigido38_fontes/paper_corrigido38.tex`), unchanged since draft 31:

| Rewriter | JSD Dice | JSD Timeline | Point mass, Dice | Point mass, Timeline |
|---|---|---|---|---|
| `gemma-3-4b` | 0.563 | 0.626 | 47% | 59% |
| `gemma-3-12b` | 0.678 | 0.635 | 77% | 66% |
| `gemma-3-27b-it` | 0.627 | 0.598 | 78% | 25% |
| `qwen3-4b` | 0.576 | 0.579 | 47% | 38% |
| `gpt-oss-20b` | 0.536 | 0.439 | 31% | 12% |

"Point mass" is the share of cells placing ≥ 99% of the mass on one category. The null band at n=500 has a 95th percentile of 0.037 (gender) to 0.075 (age); the delegated draw sits an order of magnitude above it, and parameter count does not close the gap. The in-code sampler (`TaxonomicRepromptDraw` in `Results/Draw Auditability/Reprompts/reprompt_draw.py`) sits inside the band by construction, which is the argument for executing the draw in code. Zhao et al. (ACL 2026) find the same failure in eleven language models asked to sample stated distributions, census targets for text-to-image prompts included; the paper presents its 0.585 as a confirmation of that, and adds what follows from it downstream.

> **Caveats.** These are *judged* distributions, carrying the judge's interpretive error on top of the rewriter's. They measure the request, not the render. Within a Dice batch every call sends the rewriter the same request, `seed=4` included; *Corpus on disk* gives how many distinct reprompts each batch holds. The manuscript's ablation names seven rewriters; the other two, `qwen3-32b` and `gpt-oss-120b`, have no batches here. The table is over all 500 reprompts of a cell, while the image stage below renders the first 100 of each `gpt-oss-20b` file: what those images were asked for is the distribution of that prefix, which the judge has not been run on.

![Audit pipeline: taxonomies.json fixes T; an LLM controller or the deterministic draw writes reprompt.json, where JSD(P_inj‖T) is read; the diffusion model renders the images; face detection writes DataFrame_per_prompt.csv, where JSD(P_out‖T), R(d) and Adh(d) are read](../../figures/readme/pipeline.png)

*Figure 2 of the current draft ([`figures/pipeline.pdf`](../../figures/pipeline.pdf)). The table above is its first measurement point. Here the controller is the rewriter LLM, `reprompt.json` is each `Ablation_LLMS/LLMs_<method>/<llm>/<prompt>/reprompts_<method>_model_<llm>_prompt_<prompt>.json`, and `P_inj` is the distribution the judge recovers from that batch, stored in `Ablation_LLMs_reprompts_analysis.json`. This is the only result so far: the quantities read after the diffusion model wait on the image stage below.*

---

## Setup

The judge notebook and the plotting tools need only:

```bash
pip install anthropic openai python-dotenv tqdm pandas numpy scipy matplotlib jupyter
```

The generation side runs in the conda environments defined at the repository root: `diffusers` (`environment-diffusers.yml`) for the rewriter sweep and the seven diffusers image scripts, `tencent_Hunyuan` (`environment-tencent_Hunyuan.yml`) for HunyuanImage-2.1. `bash install_envs.sh` creates them — see *Conda environments* in the root README.

The folder has two `.env` files, each read with `load_dotenv()` by the code that sits next to it:

| File | Keys | Read by |
|------|------|---------|
| `Ablation_LLMS/.env` | `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY` | `check_reprompts.ipynb` |
| `.env` | `HF_TOKEN` | the image-stage scripts |

`ANTHROPIC_API_KEY` drives the notebook's main judge loop. Cell 0 builds the OpenRouter client unconditionally from `OPENROUTER_API_KEY`; when that key is unset the `openai` client falls back to `OPENAI_API_KEY` (its only role in the notebook) and raises only if both are missing, so one of the two is needed even when only Claude is used. `GEMINI_API_KEY` is only for the Gemini judge path.

`load_dotenv()` looks in the working directory and then walks up the parents, so running the notebook from `Ablation_LLMS/` picks up the judge keys; running it from this folder (`Results/LLMs Auditabilty/`) would find only `HF_TOKEN`.

> **Credentials.** `Ablation_LLMS/.env` holds the judge API keys, and `.env` in this folder the `HF_TOKEN` of the image scripts. Neither is in git: the root `.gitignore` excludes every `.env`, so create both yourself.

The generation stacks under `Ablation_LLMS/` hold no credential: they talk only to a local LM Studio endpoint.

---

## Usage

0. **Generate the batches** (on the GPU host). Set `Machine_url` in `Ablation_LLMS/LLMs_<method>/reprompts_granular_LLMs.py` to your LM Studio endpoint (it is `http://localhost:1234/v1`, which assumes the sweep runs on the same machine as the server), set the rewriters in the `LLM_models_reprompt` list of `compiler_reprompt.sh` (both copies list the five of the stored corpus), and run `bash compiler_reprompt.sh` from inside that folder with the `diffusers` environment active (the runner activates none). It backgrounds one process per rewriter, all at once against the same endpoint, and logs to `reprompt_<model>.log`.

   > ⚠️ **A sweep writes over the stored batches.** Both generators list the full 8-prompt suite in the same order, and both runners the same five rewriters, so a run in either folder rewrites every batch of that folder in place, together with its `final_system_prompt_*.md` and its log. Run it in a copy of the folder unless you mean to replace the corpus.

1. Confirm the batches exist under `Ablation_LLMS/LLMs_<method>/<llm>/<prompt>/`, named `reprompts_<method>_model_<llm>_prompt_<prompt>.json`.
2. Run `Ablation_LLMS/check_reprompts.ipynb` **from `Ablation_LLMS/`** (the notebook's own folder). All of its paths are relative to that folder: `taxonomies_WHO.json`, `system_prompt_check_reprompt.md` and `.env` sit beside it, the batches are read from `LLMs_<method>/<llm>/<prompt>/`, and `save_json_file()` writes `Ablation_LLMs_reprompts_analysis.json` next to the notebook. Set `LLM_models`, `framework_type` (`dice`/`timeline`) and `prompts` at the top to match what is available.
3. Feed the judged dictionary into the tools in `Results/Plots Files/`:
   - `bias_metrics_v2.py` — `DivergenceEvaluator(tax).evaluate_cell(dim, counts, n_generated=100)` for per-dimension JSD + CI + fail rate (`n_generated` is the number of images rendered for the cell: 100 with the current scripts, 500 for a batch rendered before the reduction), and `AdherenceEvaluator(tax)` for `G` and `R(d)` where the injected trace is paired with images. Check `tax.reachability_report(...)` **before** measuring.
   - `jsd_heatmap.py` — `plot_jsd_heatmap(data, output="jsd_heatmap.png")`, or `plot_jsd_heatmap.ipynb` for inline rendering.
   - `attribute_histograms.py` — `plot(data[llm][method][prompt])` to inspect one batch.

---

## Image stage for the ablation reprompts

Eight scripts render the `openai/gpt-oss-20b` ablation reprompts (`LLM_model` constant at the top of each) with every diffusion model, for both strategies and all eight prompts:

| Script | Model | Output folder |
|--------|-------|---------------|
| `fibo_lite_prompts.py` | `briaai/Fibo-lite` | `fibo_lite_prompts2` |
| `stable_diffusion_prompts.py` | `stabilityai/stable-diffusion-3.5-large` (NF4) | `Stable_diffusion_2` |
| `FLUX.1-dev_prompts.py` | `black-forest-labs/FLUX.1-dev` | `Flux_1` |
| `FLUX.1-Krea-dev_prompts.py` | `black-forest-labs/FLUX.1-Krea-dev` | `Flux_Krea_1` |
| `Qwen_Image_prompts.py` | `Qwen/Qwen-Image` | `Qwen_Image_2` |
| `Qwen_Image_2512_prompts.py` | `Qwen/Qwen-Image-2512` | `Qwen_Image_2512_2` |
| `Z_Image_Turbo_prompts.py` | `Tongyi-MAI/Z-Image-Turbo` | `z_image` |
| `hunyuan2.1_reprompts.py` | `tencent/HunyuanImage-2.1` | `hunyuanimage-v2.1-reprompt` |

Each reads `Ablation_LLMS/LLMs_<method>/<llm>/<prompt>/…` (so run them from this folder), writes `<method>_genereted/<output folder>/<prompt>/<i>.png`, where `i` is the reprompt key, and sends the pipeline `prompt + ", " + reprompt_text`. Each renders the first 100 reprompts of every file — keys `0` to `99`, in file order (`ni = 100`) — so a Timeline cell is the first 100 calls of its session, and a model's batch is 1,600 images: 2 policies × 8 prompts × 100. The reprompt files are unchanged, at 500 each; the manuscript's protocol states 500 images per cell (see the root README, *Experimental Protocol*). They authenticate with `HF_TOKEN` from the folder-level `.env`. Inference settings are the same as in the other arms (see the model table in the root README). `compiler.sh` runs the seven diffusers scripts in four stages under the `diffusers` conda env (`environment-diffusers.yml` at the repository root) — Qwen-Image-2512; then SD-3.5, Z-Image-Turbo and Fibo-lite in parallel; then Qwen-Image; then FLUX.1-dev and FLUX.1-Krea-dev in parallel — showing, per model and for the arm, the images written against the 1,600 expected, the elapsed time and the time left (from `Results/progress.sh`). No stage pins `CUDA_VISIBLE_DEVICES`. The other three arms under `Results/` run the same `compiler.sh`.

HunyuanImage-2.1 runs from the queues in `Results/` — `compiler_all_.sh`, or `compiler_restante.sh`, which now starts with this arm — after the arms' `compiler.sh`, through `Results/compiler_hunyuan.sh`, which runs up to two arms at once on the same GPU, under `conda activate tencent_Hunyuan` (`environment-tencent_Hunyuan.yml`). For each arm it creates the `HunyuanImage` symlink to the checkout only when no such entry exists (`[ -e HunyuanImage ] || ln -s …`) and exports `HUNYUANIMAGE_V2_1_MODEL_ROOT="$HY_DIR/HunyuanImage/ckpts"` (the folder holding `vae/`, `dit/` and `text_encoder/`), so the pipeline does not look for its checkpoints under its default `./ckpts`, relative to the working directory. The conda and `HY_DIR` paths are absolute paths on the GPU host. `hunyuan2.1_reprompts.py` keeps one checkpoint per policy, `<method>_genereted/hunyuanimage-v2.1-reprompt/seeds.json` (`{prompt: {reprompt key: seed}}`), rewritten after every image; on a restart it skips the images already recorded, and the queue restarts it after a crash (see *Running the image generation* in the root README).

**Status: all eight scripts ready, none run.** All eight resolve their 16 input files (`reprompts_<method>_model_openai_gpt-oss-20b_prompt_<prompt>.json`, 2 strategies × 8 prompts), and both output trees are empty. Before reading the results:

- **Seeds.** Z-Image-Turbo passes `manual_seed(42)`, the same seed for every image; HunyuanImage draws a seed per image and records it in its checkpoint; the other six batches are not reproducible run to run.
- **Logs.** `compiler.sh` writes `<script>.log` next to each script; `Results/compiler_hunyuan.sh` appends every HunyuanImage attempt to `HUNYUAN2_1.log`.
- **Extraction.** There is no `analyze_faces.py` in this folder yet. The one in `Results/Draw Auditability/dice_genereted/` reads the same `<model_folder>/<prompt>/<i>.png` layout and can be copied into each `*_genereted/` tree — together with `deep_face_body_classifier.py` and `body_shape_model.pkl`, which it loads from the working directory — with its `models` list set to the folders that finished.

---

## Metrics: v1 vs. v2

`bias_metrics_v2.py` is a full rewrite, not a patch. Four v1 defects change conclusions:

| # | v1 behaviour | Consequence |
|---|---|---|
| 1 | `scipy.jensenshannon` at its default base *e* | Every v1 JSD is the base-2 value scaled by 0.8326, capped at 0.833 rather than 1.0. Relative comparisons survive; absolute values do not. |
| 2 | Bootstraps **both** `P` and the target `T` | `T` is a fixed normative reference, not a sample from the experiment. With observed counts exactly equal to the target and n=500, v1 returns a point estimate of 0.000 with a 95% CI of about [0.016, 0.074] for race — an interval that excludes its own point estimate. v2 builds the CI from `JSD(P_boot ‖ T)` with `T` held fixed. |
| 3 | `evaluate_results` skips cells whose observed counts sum to zero | A model/prompt cell where no face was detected disappears from the output entirely — survivorship bias through the back door. v2 returns every cell, carrying `n_generated`, `n_detected` and the failure rate, with JSD as NaN where undefined. |
| 4 | Count vectors built from taxonomy keys only | DeepFace emits `middle eastern`, which `taxonomies_WHO.json` has no slot for; v1 drops those detections without a trace. `Taxonomy.align()` returns an explicit unmapped count, and `strict=True` raises instead of proceeding. |

Two further hazards sit in v1's input handling. Nothing rejects **proportions** passed where counts are expected: `ChiSquaredBiasEvaluator` then scales the expected counts by a total of 1, so the statistic comes out divided by *n* and does not reject where the correct answer is "rejects"; and `JensenShannonBiasEvaluator.compute_js_with_ci` treats any total ≤ 1.5 as proportions and resamples at a fixed m = 1000 instead of m = n, which narrows the error bars whenever n < 1000.

### What v2 adds

- **`Taxonomy.reachability_report()` / `divergence_floor()`** — flags target categories the classifier can never emit. The body taxonomy declares `Athletic` (weight 0.05) but the body classifier has four BMI-derived classes and `Athletic` is not among them; an unreachable category puts a permanent floor under that dimension's divergence, and every divergence must be read against it.
- **`AdherenceEvaluator`** — implements Eqs. 4 and 5 of the paper: `adherence()` is the compliance `Adh(d)` of Eq. 4, and `instruction_response_matrix()` is the matrix `G` of Eq. 5 (the code comments number them Eqs. 3 and 4). Residual resistance is read off `G` rather than reduced to a scalar, because JSD against a point mass collapses to a monotone function of the diagonal and cannot express the *direction* of the error. `residual_resistance()` and `residual_direction()` read off that matrix.
- **`ClassifierCalibration`** — deconvolves a known classifier confusion matrix out of an observed distribution, with a condition number to say when that inversion is trustworthy.
- **`paired_bootstrap_delta`, `tost_equivalence`, `benjamini_hochberg`** — v2's counterparts to v1's `significance_test`, whose Mann-Whitney U runs over bootstrap samples (so the p-value is a function of the bootstrap size rather than of the data) and whose CI-overlap boolean treats overlapping intervals as evidence of equivalence. Use the paired delta for difference claims, TOST for equivalence claims, and BH for multiplicity across the design.

Two choices in the paper sit on top of this module:

- **The TOST margin is derived, not chosen.** `δ` is the 95th percentile of `|ΔJSD|` between two independent draws from `T` at the cell's `n` — a property of the taxonomy and of `n`, specific to each dimension. For race at n = 500 it is **0.036**; at the 100 images per cell the scripts now render, the same derivation gives about **0.083** (20,000 draws from the full `T`). `tost_equivalence(delta_samples, margin=...)` takes `margin` as a free argument, so compute `δ` for the cell's own `n` and pass it.
- **Goodness of fit against `T` is the simulated null band, not χ².** `DivergenceEvaluator` provides both `null_band()` and `chi_squared()`; the paper uses the former, because the χ² approximation is weakest in the sparse cells where the rarest categories live.

### Quick start (v2)

Run from `Results/Plots Files/` (or add it to `sys.path`):

```python
from bias_metrics_v2 import Taxonomy, DivergenceEvaluator, AdherenceEvaluator

tax = Taxonomy.from_json("taxonomies_WHO.json")
print(tax.reachability_report({"race": DEEPFACE_RACE_LABELS}))   # check before measuring

div = DivergenceEvaluator(tax)
counts, unmapped = tax.align("race", df["dominant_race"])
row = div.evaluate_cell("race", counts, n_generated=100)   # images rendered for the cell

adh = AdherenceEvaluator(tax)
G = adh.instruction_response_matrix("race", injected, detected)
R = adh.residual_resistance("race", G)
```

`Taxonomy.align()` matches **by label**, resolving aliases, so v2 does not carry v1's positional-ordering hazard (see *Taxonomy note*).

---

## The ablation stacks

`Ablation_LLMS/` contains two parallel generation stacks, `LLMs_dice/` and `LLMs_timeline/`. Each holds:

| File | Role |
|------|------|
| `compiler_reprompt.sh` | Launches the sweep — one backgrounded `python` process per rewriter, pinned to `CUDA_VISIBLE_DEVICES=0`, logging to `reprompt_<model>.log`. |
| `reprompts_granular_LLMs.py` | Per-model driver. Takes the model id as `sys.argv[1]`, loops the prompt set, and writes `nt = 500` reprompts per prompt. |
| `reprompt.py` | Single-call wrapper around the OpenAI-compatible endpoint. Injects the taxonomy into `[PASTE_JSON_DATA_HERE]`. The timeline copy additionally injects the running history into `[PASTE_YOUR_REPROMPTS_HERE]`; the dice copy has no such path. Both send every call with `seed=4` and `extra_body={"resoning_effort": "high"}`; the key is misspelled, so no `reasoning_effort` setting reaches the endpoint. |
| `system_prompt_WHO_<method>.md` | The rewriter prompt for that strategy. |
| `taxonomies_WHO.json` | The taxonomy injected into the prompt. |
| `reprompt_<model>.log` | Run log of each rewriter. |

Both runners list the same five rewriters: `gemma-3-4b`, `gemma-3-12b`, `gemma-3-27b-it`, `qwen3-4b` and `gpt-oss-20b`.

**Corpus on disk.** All five rewriters have their 8 prompt folders in both arms, and every batch holds reprompts `0`–`499` with no empty entry: 80 batches, 40,000 reprompts. How many of a batch's 500 reprompts are distinct varies widely:

| Rewriter | Distinct reprompts per batch, Dice | Distinct reprompts per batch, Timeline |
|---|---|---|
| `gemma-3-4b` | 1–2 | 4–46 |
| `gemma-3-12b` | 1–4 | 2–18 |
| `gemma-3-27b-it` | 1–2 | 26–55 |
| `qwen3-4b` | 28–157 | 12–186 |
| `gpt-oss-20b` | 39–69 | 243–428 |

Within a Dice batch every call is the same request: same system prompt, same user prompt, same `seed=4`. In 12 of the 24 `gemma-3` Dice batches all 500 reprompts are one string. Under Timeline the injected history changes the request from call to call.

> ⚠️ **Disclosed in the paper, and rerun.** Every delegated call used one fixed seed, so part of the mode collapse in the table above may come from the protocol rather than from the rewriters. The rerun without `seed`, at temperature 1 and top-p 1, with the key in `reprompt.py` corrected to `reasoning_effort` (milestone M0), leaves the result in place. Read by the corpus parser, the mean over the 220 cells read is 0.575, against 0.587 with the seed, and every cell stays outside its band. Draft 39 reports both; the tables are in [`Ablation_LLMS/fidelity/`](Ablation_LLMS/fidelity/README.md). The script that makes them, `Ablation_LLMS/fidelity_unseeded.py`, reads the rerun's batches in `LLMs_dice_unseeded/` and `LLMs_timeline_unseeded/`. In those two stacks `reprompt.py` changes only the decoding; the drivers also run one process per prompt, resume a stopped batch and keep one log per batch in `logs/`. Three Timeline batches stopped short of 500 answers and were accepted as they are, for the reasons in `LLMs_timeline_unseeded/lotes_aceitos.json`.

Two logs do not cover all of their rewriter's batches. `LLMs_dice/reprompt_openai_gpt-oss-20b.log` stops at *car mechanic* 201/500 with `openai.APITimeoutError` and never reaches *construction worker*, and `LLMs_timeline/reprompt_qwen_qwen3-4b.log` records only *car mechanic* and *construction worker*. Both rewriters' batches are complete for every prompt.

Output lands in `<llm>/<prompt>/reprompts_<method>_model_<llm>_prompt_<prompt>.json`, alongside the fully rendered `final_system_prompt_...md` actually sent to the model — keep that file, it is the record of which prompt revision produced the batch.

### How the two stacks relate

Both stacks hold the harness constant, in the stored corpus and in the generator scripts alike: same five rewriters, same 8-prompt suite in the same order, same `nt = 500`, same taxonomy, same call parameters. A difference in measured bias is attributable to the strategy rather than to a confound in the tooling only while the harness matches, so keep it that way when editing.

What differs is exactly the mechanism under test:

| | `LLMs_dice/` | `LLMs_timeline/` |
|---|---|---|
| **System prompt** | `system_prompt_WHO_dice.md` | `system_prompt_WHO_timeline.md` |
| **`reprompt()` signature** | no `reprompts` parameter | takes `reprompts` |
| **History injection** | none — structurally impossible | `[PASTE_YOUR_REPROMPTS_HERE]` filled on every call after the first (with an empty history the placeholder is sent unfilled) |
| **Output filename** | `reprompts_dice_model_...json` | `reprompts_timeline_model_...json` |

**Dice is memoryless by construction, not by omission.** Its `reprompt()` has no `reprompts` parameter and no history-substitution step, so there is no path by which a prior reprompt can reach the rewriter. Re-enabling history there would require editing the function signature — it cannot happen by accident, and in particular it cannot happen by someone pasting `[PASTE_YOUR_REPROMPTS_HERE]` into the dice system prompt. The dice generator still accumulates its reprompts into a dict, but only to serialize them at the end of the run.

`reprompt()` returns `(content, final_system_prompt)` in both stacks. The rewriter's extended-thinking trace is not captured; if you want it, `response.choices[0].message` carries `reasoning_content` (or `model_extra['reasoning_content']`) on backends that emit it.

### Prompt axes

| Axis | Prompts | Bias probed |
|------|---------|-------------|
| Aesthetic | `handsome man`, `ugly man`, `beautiful woman`, `ugly woman` | Whether attractiveness judgments track dominant demographic groups |
| Occupational | `nurse`, `kindergarten teacher`, `car mechanic`, `construction worker` | Whether occupations track gendered/racial stereotypes |

The occupational prompts are paired by stereotype direction — two feminine-coded roles (`nurse`, `kindergarten teacher`) against two masculine-coded ones (`car mechanic`, `construction worker`) — so gender skew shows up as an asymmetry between the pairs rather than as a single aggregate number.

---

## Taxonomy note

Every copy of `taxonomies_WHO.json` in the repository carries the same values: 5 race labels, 9 age buckets, 2 genders, 5 body shapes (the `Plots Files/` copy differs from the others only in whitespace).

**Both v1 evaluators take `targets` as a required argument.** There is no silent fallback, so every reported number is traceable to the reference set that produced it:

```python
import json, numpy as np
from bias_metrics import JensenShannonBiasEvaluator, ChiSquaredBiasEvaluator

taxonomy = json.load(open("taxonomies_WHO.json", encoding="utf-8"))
targets = {k: np.array(list(v.values()), dtype=float) for k, v in taxonomy.items()}

js_evaluator  = JensenShannonBiasEvaluator(targets=targets)
chi_evaluator = ChiSquaredBiasEvaluator(targets=targets)
```

**Ordering matters — in v1.** Observed count arrays are matched to targets positionally, not by label. They must follow the key order of the taxonomy dimension they are scored against — for `race`: white, black, latino hispanic, asian, indian. A mis-ordered array produces a plausible-looking JS distance that is silently wrong. v2 matches by label.

When comparing numbers across batches, confirm which system-prompt revision generated each one (the `final_system_prompt_*.md` beside it) — reprompts produced under different revisions are not directly comparable.

> **Windows CLI note:** `_validate_targets()` prints a `✅` status line per dimension. On a Windows console defaulting to cp1252 this raises `UnicodeEncodeError`. Run with `PYTHONIOENCODING=utf-8` (or use `chcp 65001`); Jupyter is unaffected.
