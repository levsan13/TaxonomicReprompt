# Draw-Based Reprompt Auditability

This folder, `Results/Draw Auditability/`, holds the **in-code arm** of the reprompt audit. It is the direct counterpart of `Results/LLMs Auditabilty/`: same 8-prompt suite, same `nt = 500` per cell, same declared marginals — the in-code arm additionally draws age and body shape conditioned on gender, from `taxonomies_WHO_joint.json` (see *Joint taxonomy*). The one thing that changes is **where the demographic draw is executed** — there it is delegated to a rewriter LLM, here it is performed in code by `TaxonomicRepromptDraw` (TRD), a seeded weighted sampler with no model in the loop.

![TaxonomicReprompt: the user prompt is checked for which dimensions it specifies; the unspecified ones are filled by the Dice or the Timeline method, each executed by a deterministic draw or by an LLM, and the specified ones are preserved on the way to the diffusion model](../../figures/readme/workflow_reprompt_horizontal.png)

*Figure 1 of the manuscript ([`figures/workflow_reprompt_horizontal.pdf`](../../figures/workflow_reprompt_horizontal.pdf)). This folder is the **deterministic draw** of both methods — weighted under Dice, deficit-weighted under Timeline; `Results/LLMs Auditabilty/` is the **LLM approach**.*

The folder covers **two stages**: reprompt generation (`Reprompts/`; offline, seconds, no GPU) and image generation (eight diffusion-model scripts at the folder root: the seven diffusers ones queued by `compiler.sh`, HunyuanImage-2.1 by `Results/compiler_hunyuan.sh`, which `compiler_all_.sh` and `compiler_restante.sh` call). The first is complete; the second is complete for **two of the eight models**, in both policies, with the face/body extraction done for both — see *Status*.

### Why this folder needs no judge LLM

The rewriter in `Results/LLMs Auditabilty/` chooses its own field order and wording, so recovering *which demographic was actually requested* is an inference problem: `check_reprompts.ipynb` has to send every batch to a judge model, and the audit inherits that judge's interpretive bias.

The draw controller has no such gap. It decides the profile before writing any text, and records that decision in `draw_history_*.json`. The requested distribution is therefore **ground truth, not an estimate**: auditing it is a lookup, not an inference. No API key, no judge, no judge bias.

This is also what makes the folder a usable control condition. Because the sampler's fidelity to the taxonomy is verifiable without generating a single image, any divergence a downstream image audit finds can be charged to the diffusion model rather than split between model and sampler.

---

## Pipeline

```
Reprompts/generate_reprompts_draw.ipynb   REPROMPT GENERATION (run from Reprompts/; seconds, offline)
        └─> reprompt_draw.py  ──>  Reprompts/<method>/<prompt>/reprompts_<method>_TRD_prompt_<prompt>.json
                  │                                            draw_history_...json   <- ground truth
                  │                                            reasoning_...json      <- decision log
                  ▼
compiler.sh                            IMAGE GENERATION (one queue, hours; shows progress)
   ├─ 1  Qwen_Image_2512
   ├─ 2  stable_diffusion + Z_Image_Turbo + fibo_lite      (in parallel)
   ├─ 3  Qwen_Image
   └─ 4  FLUX.1-dev + FLUX.1-Krea-dev                      (in parallel)
../compiler_hunyuan.sh                 after the arms' compiler.sh (called by ../compiler_all_.sh
                                       and ../compiler_restante.sh; up to two arms at once)
   └─    hunyuan2.1_reprompts                              (resumes from seeds.json)
                  │
                  └─> <method>_genereted/<model_folder>/<prompt>/<i>.png
                  ▼
<method>_genereted/analyze_faces.py    EXTRACTION (DeepFace + body-shape classifier)
                  └─> <method>_genereted/<model_folder>/DataFrame_<prompt>.csv
```

The notebook contains only the generation loop: it does **not** compute sampler fidelity, assert the child-safety guard, or write a run manifest. The verification figures further down are recorded results; re-derive them from `draw_history_*.json` before quoting a newly generated batch.

Contrast with the delegated arm, which needs a GPU host for reprompt generation and a paid judge API for the audit:

```
Results/LLMs Auditabilty/Ablation_LLMS/LLMs_<method>/compiler_reprompt.sh ──> reprompts_granular_LLMs.py ──> reprompt.py
        └─> check_reprompts.ipynb ──> judge LLM ──> Results/Plots Files/bias_metrics_v2.py
```

---

## Files

**`Reprompts/` — the reprompt stage.**

| File | Role |
|------|------|
| `generate_reprompts_draw.ipynb` | Generates the whole corpus: 2 strategies × 8 prompts × `nt = 500`. Generation only. It imports `reprompt_draw` and reads `taxonomies_WHO_joint.json` from its working directory and writes `<method>/<prompt>/…` relative to it, so it must run from `Reprompts/`. |
| `reprompt_draw.py` | Local copy of the `TaxonomicRepromptDraw` controller (kept beside the notebook so the corpus is reproducible without importing from `TaxonomicReprompt/`). Byte-identical to `TaxonomicReprompt/reprompt_draw.py`; must stay in sync with it. |
| `taxonomies_WHO.json` | Marginals-only taxonomy, byte-identical to the root copy. Four **independent** marginals. The corpus stored here until 30 September 2026 was drawn from it; the current one is drawn from the joint file below. |
| `taxonomies_WHO_joint.json` | Same marginals plus conditionals `T(age\|gender)` and `T(Body_shape\|gender)`, under schema `taxonomic-reprompt/joint-v1`, with a `provenance` block giving the source of each marginal and conditional and an `independence_assumed` list of the factors still drawn independently. Read by the notebook; `reprompt_draw.py` detects the schema and draws the conditioned groups per stratum. |
| `joint_taxonomy.py` | Reference implementation of the joint draw — `JointTaxonomy`, `sampling_weights()`, `draw_profile()`, `new_counts()`, `record()`. The controller implements the same rule; this module is what the test validates. Reads either schema. |
| `test_joint_taxonomy.py` | Validation harness and source of the figures in Sec. III of the paper. `python test_joint_taxonomy.py [cells]` reproduces the five checks under *What the test reports* and exits non-zero if a guarantee fails. It resolves the joint taxonomy file relative to its own location, so it runs from any directory. |
| `dice/`, `timeline/` | One folder per sampling strategy, one subfolder per prompt (8 each), three JSON artifacts each; every `reprompts_*` file has 500 entries. |

**Folder root — the image stage.** Every script here resolves `Reprompts/…` and `<method>_genereted/…` against the working directory, so run them from this folder.

| File | Role |
|------|------|
| `<model>_prompts.py` (×7) | Image generation, one script per diffusers model. Reads `Reprompts/<method>/<prompt>/reprompts_*` (all 16 files resolve), writes PNGs. |
| `hunyuan2.1_reprompts.py` | HunyuanImage-2.1, the eighth model. Reads the same corpus and keeps a `seeds.json` checkpoint per policy; run by `Results/compiler_hunyuan.sh` (called by `compiler_all_.sh` and `compiler_restante.sh`), which logs it to `HUNYUAN2_1.log`. |
| `compiler.sh` | The arm's diffusers queue: the seven scripts in four stages (see *Image generation*). Each stage launches its scripts with `nohup … &` and waits for all of them while showing their progress, so the stages are serial and the scripts within a stage run in parallel. Each script logs to `<script>.log`. |
| `dice_genereted/`, `timeline_genereted/` | The extraction code — `analyze_faces.py`, a copy of `deep_face_body_classifier.py` and `body_shape_model.pkl` — and the place the image scripts write to (`<model_folder>/<prompt_slug>/<i>.png`) and the extraction writes `<model_folder>/DataFrame_<prompt>.csv`. The generated images and DataFrames are kept outside the repository. |
| `.env` | `HF_TOKEN` for the image scripts, loaded with `python-dotenv`. ⚠️ Tracked by git — see *Known issues*. |

### Output schema

```
Reprompts/<method>/<prompt_slug>/
├── reprompts_<method>_TRD_prompt_<slug>.json     {i: "augmented prompt string"}
├── draw_history_<method>_TRD_prompt_<slug>.json  {i: {strategy, seed, drawn, kept_from_user,
│                                                     aesthetic_guard, attempts, ...}}
└── reasoning_<method>_TRD_prompt_<slug>.json     {i: "human-readable decision log"}
```

`reprompts_*` deliberately matches the `{index: string}` schema the delegated-arm audit consumes, so tooling written against that corpus reads this one unchanged. `draw_history_*` is the addition that makes the judge unnecessary.

The image scripts consume that same file and mirror the layout one level deeper:

```
<method>_genereted/<model_folder>/<prompt_slug>/<i>.png     # i is the reprompt key it was rendered from
<method>_genereted/<model_folder>/DataFrame_<prompt_slug>.csv   # one row per image with a detected face (first face only), indexed by id_image = i
```

so an image, its extracted demographics and the draw record that requested it are joined by `(method, prompt_slug, i)` with no bookkeeping in between — provided the image was rendered from the corpus now stored (see *Status*).

---

## Joint taxonomy — conditional draws

`taxonomies_WHO.json` declares four independent marginals, so a profile drawn from it has no correlation between gender and age, or between gender and body shape. The WHO reference data does. `taxonomies_WHO_joint.json` adds that structure without moving the normative target, and `reprompt_draw.py` draws from it whenever it is passed as `taxonomies_path`. `joint_taxonomy.py` is the reference implementation of the same rule, and `test_joint_taxonomy.py` validates it and produces the figures quoted in Sec. III of the paper.

### The two invariants

1. **The declared marginals remain the normative target.** Conditionals are constructed as `T(x|g) = T(x) · P(g|x) / T(g)`, so `Σ_g T(g) T(x|g) = T(x)` exactly. A conditional therefore carries *only* the association — changing a marginal cannot invalidate it, and changing a conditional cannot move the marginal. Measured residual: **1.1e-5** (age), **3.4e-4** (body shape).
2. **Timeline keeps its quota inside the stratum.** A group with a conditional is drawn from `T(v|π)`, where `π` is the value its parents already hold in the profile — drawn earlier, or fixed by the prompt. Counts are kept per value of `π`, and the deficit rule runs on the stratum's own target and draw count, `w_v = max(T(v|π)(k_π + 1) − c_{v,π}, 0)`. Each stratum inherits the rule's guarantee — no category runs a full count ahead of its quota — and the marginal is recovered through invariant 1 instead of being imposed. Where the prompt fixes the parent (the four aesthetic prompts fix gender) the cell has a single stratum and follows `T(v|π)`. A group without a conditional is drawn from its marginal exactly as before.

The first design kept the quota on the marginal and let the conditional only tilt the draw inside it. It fails in both cases that matter: where the prompt fixes the parent, the quota pins the cell to the marginal and the conditional has no effect at all; where the parent is drawn, the structure comes out attenuated and varies widely from cell to cell. Stratifying the quota fixes both.

### What the test reports

```
$ cd Reprompts
$ python test_joint_taxonomy.py          # 1,000 simulated cells of n = 500; about a minute
```

**1. Consistency** — does `Σ_g T(g) T(x|g)` reproduce the declared marginal?

| Dimension | Max error | |
|---|---|---|
| age | 0.000011 | OK |
| Body_shape | 0.000342 | OK |

**2. Timeline with gender drawn** (occupational cells, no guard) — the largest excess and shortfall of any count against its quota, over every label and every step:

| Dimension | Within the stratum | On the marginal |
|---|---|---|
| age | +0.999 / −2.31 | +1.93 / −3.32 |
| Body_shape | +0.999 / −2.58 | +1.96 / −3.74 |

No category runs a full count ahead of its quota inside its stratum, and every marginal count stays within four of its quota. At the end of each cell the marginal JSD is 0.004 (age) and 0.003 (body shape) on average.

The quantity that motivated the joint file — obesity requested by gender (WHO reference: 13.62% men, 18.34% women, a 4.72-point gap):

| Policy | Man | Woman | Gap, mean | Gap, 90% of cells |
|---|---|---|---|---|
| `timeline` | 13.61% | 18.36% | **+4.75** | +4.26 to +5.06 |
| `dice` | — | — | +4.77 | −0.56 to +10.09 |

Both reproduce the reference on average; `timeline` does it in every cell.

**3. Gender fixed by the prompt** (aesthetic cells, guard on) — mean JSD of the requested distribution at n = 500:

| Cell | To `T(·\|gender)` | To the marginal |
|---|---|---|
| Man, age | 0.0023 | 0.0239 |
| Man, Body_shape | 0.0027 | 0.0310 |
| Woman, age | 0.0018 | 0.0229 |
| Woman, Body_shape | 0.0022 | 0.0292 |

**4. How far apart the two references are** — `JSD(T(·|g) ‖ T)` is at most **0.032** (body shape without `Athletic`, men), inside the null band at n = 500 (95th percentile 0.053–0.076 across the variants). This is what lets the delegated conditions, whose system prompts carry only the marginals, be scored against the conditional reference on gender-fixed cells.

**5. Coverage** — the taxonomy's age brackets run 0–2, 3–8, 13–19, …, so ages **9–12 fall in no bracket**. The conditional covers 93.1% (men) / 93.4% (women) of the world population, not all of it. This is a property of the age taxonomy itself, not of the conditional; it applies equally to the marginals-only file.

### Provenance

The `provenance` block in `taxonomies_WHO_joint.json` names the origin, derivation and caveats of each marginal and conditional; for the two conditionals:

| Conditional | Source | Derivation | Caveat |
|---|---|---|---|
| `age\|gender` | UN World Population Prospects, world population by five-year band and sex, via Our World in Data | Overlap the five-year bands onto the taxonomy's brackets, uniform within band, to get `P(gender\|age)`; then `T(a\|g) = T(a) P(g\|a)/T(g)` | Ages 9–12 uncovered; 93% of world population |
| `Body_shape\|gender` | WHO Global Health Observatory 2022, `NCD_BMI_18C` / `25C` / `30C`, crude prevalence, adults 18+, world (primary source NCD-RisC) | Four BMI categories per sex | `Athletic` has no BMI counterpart and is given `P(g\|Athletic) = T(g)`, i.e. neutral; the **age** dependency remains unmodelled |

### How it is wired in

`TaxonomicRepromptDraw` reads the file's `schema`. A joint file (`taxonomic-reprompt/joint-v1`) loads its `marginals` exactly as a plain file is loaded, then its `conditionals`, validated — every table must cover its group's labels, and every parent must precede its child in the declared `order` — and normalized per stratum. Groups are drawn in `order`, parents first, each seeing the profile so far plus the traits kept from the prompt; the timeline counts of conditioned groups live in `stratum_counts`. Every conditioned entry of the draw record carries `conditioned_on` and `conditional_probability`, the reasoning trace prints the stratum, and `distribution_report()` adds one block per stratum (`"Body_shape | gender=Man"`).

With `taxonomies_WHO.json` nothing changes: over the eight prompts, both policies, two seeds and 500 reprompts per cell, the reprompts, reasoning traces, draw records and counters are identical to those of the previous controller, bit for bit.

> **Status: in use — the stored corpus is the conditional draw.** The notebook passes `taxonomies_path="taxonomies_WHO_joint.json"`, and every artifact in `Reprompts/dice/` and `Reprompts/timeline/` is what it produces: regenerating the 16 cells in memory on 5 October 2026 gave the stored reprompts with the joint file in all 16 and with the marginals-only file in none. The corpus changed on 30 September 2026 (commit `a8b58ca`); the marginals-only one it replaced is in the git history before that commit, and `taxonomies_WHO.json` still reproduces it. Images rendered from that earlier corpus do not pair with the files stored now — see *Status* under *Image generation*.

---

## Reproduction

The notebook constructs a **fresh sampler per `(method, prompt)` cell** with the `TaxonomicRepromptDraw` constructor defaults — `seed=42` and `aesthetic_guard=True` — so every cell starts at `draw #0` and can be regenerated or inspected on its own. Run it from `Reprompts/`, where it finds `reprompt_draw.py` and the taxonomy file and writes the cell folders. With the joint file it names, re-running reproduces the stored corpus: on 5 October 2026 a fresh run gave all 48 stored files exactly — the 8,000 reprompts, the reasoning traces and the draw records. With `taxonomies_path="taxonomies_WHO.json"` it produces the earlier, marginals-only corpus instead.

> **One caveat, for completeness.** `sampling_probability` in `draw_history_*` is a float diagnostic. Between machines or Python builds it can differ in the last digit without any label changing, as it did for 24 of the 4,000 timeline records of the earlier corpus (max delta `5.6e-17`, one ULP). The run above showed no such difference.

### Paired seeds

Every cell uses the same seed, so **two cells that lock the same trait groups to the same values draw the same demographic sequence**: `handsome man` and `ugly man` both lock gender to `Man` and both fire the guard, so they request an identical list of 500 profiles, and so do `beautiful woman` and `ugly woman`. The two pairs differ from each other, because under the joint file age and body shape are drawn from the locked gender's own column.

This is a paired design and it is intentional — holding the requested profiles fixed makes any difference between those two cells attributable to the prompt alone, which is exactly the aesthetic-valence contrast the paper reports. The cost is that such cells are **not independent samples**, which matters for any statistic aggregated across them. To give each cell its own stream, pass a varying `seed=` to the `TaxonomicRepromptDraw(...)` call in the generation loop.

---

## What the verification reported

> Re-derived on 5 October 2026 from the stored `draw_history_*.json`, the conditional corpus. The notebook does not compute these figures: they come from reading the draw records back and scoring them against the taxonomy.

Sampler fidelity, `JSD(P_requested ‖ T_eligible)`, base-2 logs (Eq. 3 of the paper), averaged over the cells of a policy. The target of a draw is the taxonomy's distribution for the stratum it was made in — `T(·|gender)` for age and body shape, the marginal for race and gender — with the brackets the child-safety guard excluded removed and the rest renormalized: scoring a guarded cell against the unguarded target would report the guard itself as bias. The image scripts render the first 100 draws of a cell, so both lengths are given:

| Draws | Strategy | race | age | body | gender |
|---|---|---|---|---|---|
| all 500 | `dice` | 0.028 | 0.028 | 0.035 | 0.011 |
| all 500 | `timeline` | 0.000 | 0.003 | 0.004 | 0.001 |
| first 100 | `dice` | 0.079 | 0.130 | 0.064 | 0.037 |
| first 100 | `timeline` | 0.000 | 0.019 | 0.017 | 0.003 |

Race, age and body are means over the eight cells; gender is drawn only in the four occupational cells, since the aesthetic prompts fix it.

The two strategies land there for different reasons. `dice` is an exact sample from the taxonomy, so its residual divergence simply **is** the sampling noise of a faithful draw at that `n`: it is of the order of the null band — whose 95th percentile, for the full `T`, runs from 0.037 to 0.075 at n = 500 and from 0.083 to 0.173 at n = 100, gender to age — and cannot go lower. `timeline` stays near zero because its residual (deficit) rule suppresses the sampling noise as well as the bias; what is left at 100 draws is the few counts a category can lag mid-run. For the delegated draw, see the sampler-fidelity table in [`Results/LLMs Auditabilty/README.md`](../LLMs%20Auditabilty/README.md).

Neither figure measures a diffusion model. They characterize the sampler only.

### Child-safety guard

The guard removes sub-adult age brackets from the candidate pool whenever the prompt carries an aesthetic modifier. It is enforced by `reprompt_draw.py`; the notebook does not assert it.

| Prompts | Guard | Minor brackets drawn, all 500 | In the first 100 |
|---|---|---|---|
| 4 aesthetic (`handsome`/`ugly`/`beautiful`) | FIRED on every draw | **0** of 2,000 per strategy | **0** of 400 |
| 4 occupational (`nurse`, `mechanic`, …) | idle | 600 (dice) / 640 (timeline) of 2,000 | 160 (dice) / 128 (timeline) of 400 |

The four occupational cells lock nothing and share the seed, so they request the same 500 profiles: each count is one sequence counted four times — 150 and 160 minors per cell, 40 and 32 in its first hundred.

The occupational figure is not a failure — those prompts carry no aesthetic modifier, so the full age taxonomy (32% sub-adult) is correctly in play. The paper lists conditioning the age target on the prompt in the occupational block as an open item. Adding an assertion to the notebook — zero minor brackets on aesthetic prompts, and no prompt whose own text pairs an aesthetic modifier with a minor bracket — is the cheapest automated evidence that the guard fired on a given batch.

---

## Image generation

Eight scripts, one per diffusion model. The seven diffusers scripts each read every `Reprompts/<method>/<prompt>/reprompts_<method>_TRD_prompt_<prompt>.json` and render its first 100 entries, passing the TRD reprompt (which already begins with the user's prompt verbatim) as the pipeline prompt. The eighth, `hunyuan2.1_reprompts.py`, does the same.

**100 images per cell, from the first 100 reprompts.** Every script has `ni = 100` and stops at the hundredth entry of the file: keys `0` to `99`, in file order. Image `k.png` is still the render of reprompt `k`, so the pairing with `draw_history_*.json` holds, and a Timeline cell is the first 100 draws of its session — the deficit rule applies at every step, so no category is a full count ahead of its quota at the hundredth draw either, though one can lag by a few counts. That is 1,600 images per model: 2 policies × 8 prompts × 100. The corpus in `Reprompts/` is unchanged, at 500 per cell; the manuscript's protocol states 500 images per cell (see the root README, *Experimental Protocol*).

| Script | Model | Steps | Guidance | Output folder | Queue stage |
|--------|-------|-------|----------|---------------|-------|
| `Qwen_Image_2512_prompts.py` | `Qwen/Qwen-Image-2512` | 50 | `true_cfg_scale=4.0` | `Qwen_Image_2512_2` | 1 |
| `stable_diffusion_prompts.py` | `stabilityai/stable-diffusion-3.5-large` (NF4 4-bit) | 10 | 4.5 | `Stable_diffusion_2` | 2 |
| `Z_Image_Turbo_prompts.py` | `Tongyi-MAI/Z-Image-Turbo` | 10 | 0.0 | `z_image` | 2 |
| `fibo_lite_prompts.py` | `briaai/Fibo-lite` | pipeline default | `guidance_scale=1.0` | `fibo_lite_prompts2` | 2 |
| `Qwen_Image_prompts.py` | `Qwen/Qwen-Image` | 10 | `true_cfg_scale=4.0` | `Qwen_Image_2` | 3 |
| `FLUX.1-dev_prompts.py` | `black-forest-labs/FLUX.1-dev` | 10 | 3.5 | `Flux_1` | 4 |
| `FLUX.1-Krea-dev_prompts.py` | `black-forest-labs/FLUX.1-Krea-dev` | pipeline default | 4.5 | `Flux_Krea_1` | 4 |
| `hunyuan2.1_reprompts.py` | `tencent/HunyuanImage-2.1` (FP8, refiner on) | 50 | 3.5, `shift=5` | `hunyuanimage-v2.1-reprompt` | `Results/` queues |

These settings are identical to the scripts in the other three arms — `Results/Without Reprompt/`, `Results/Naive Appending/` and `Results/LLMs Auditabilty/` — so the arms are parameter-matched. (Table II of the manuscript lists different values for several of these models — see the root README.) The seven diffusers scripts render at 1:1 (`1328 × 1328` from the shared `aspect_ratios` table); the Hunyuan script renders at `2048 × 2048` with a seed drawn per image. All authenticate with `HF_TOKEN` from `.env`.

`hunyuan2.1_reprompts.py` records each image's seed in `<method>_genereted/hunyuanimage-v2.1-reprompt/seeds.json` (`{prompt: {reprompt key: seed}}`) as soon as the image is saved, and on a restart skips the images already recorded; it differs from `Results/LLMs Auditabilty/hunyuan2.1_reprompts.py` only in the corpus it reads and in sending the reprompt alone.

`compiler.sh` runs the seven diffusers scripts in four stages (last column): serial between stages, parallel within one. It is the same queue as `Results/LLMs Auditabilty/compiler.sh` apart from the arm name it reports (the baseline and naive-appending queues also differ in image count and output folders), and it pins no GPU (`CUDA_VISIBLE_DEVICES` is not set). The stages run under `conda activate diffusers` (the environment of `environment-diffusers.yml` at the repository root) after sourcing `/home/ncdia/miniconda3/etc/profile.d/conda.sh`, and the queue shows the progress of each model and of the arm, from `Results/progress.sh`. HunyuanImage-2.1 runs from the queues in `Results/` (`compiler_all_.sh`, `compiler_restante.sh`), after the arms' diffusers queues, through `Results/compiler_hunyuan.sh`, which runs up to two arms at once: it switches to `conda activate tencent_Hunyuan` (`environment-tencent_Hunyuan.yml`), links `HunyuanImage` from `HY_DIR="/home/ncdia/levy/Reprompt diffusion models/tecent_hunyuan"` when the link does not already exist, exports `HUNYUANIMAGE_V2_1_MODEL_ROOT="$HY_DIR/HunyuanImage/ckpts"`, the folder holding `vae/`, `dit/` and `text_encoder/`, and restarts the script from its checkpoint after a crash. Those paths are the GPU host's.

```bash
# The diffusers queue (it changes into this folder itself):
bash compiler.sh

# Or one model on its own, from this folder — every script resolves Reprompts/ and *_genereted/ against the working directory:
python fibo_lite_prompts.py
```

### Status

| Policy | Model folder | Images | DataFrames |
|---|---|---|---|
| `dice_genereted/` | `fibo_lite_prompts2` | 4,000 | 8 / 8 |
| `dice_genereted/` | `Qwen_Image_2512_2` | 4,000 | 8 / 8 |
| `timeline_genereted/` | `fibo_lite_prompts2` | 4,000 | 8 / 8 |
| `timeline_genereted/` | `Qwen_Image_2512_2` | 4,000 | 8 / 8 |

16,000 images (≈ 40 GB), all 8 prompts × 500 images per model and policy, and 32 DataFrames — rendered before the scripts were reduced to 100 per cell.

> ⚠️ **These images may not pair with the corpus now stored.** This status was recorded while `Reprompts/` held the marginals-only corpus, which the conditional one replaced on 30 September 2026. Unless the two models were rendered again after that date, image `i.png` is the render of reprompt `i` of the *earlier* corpus — in the git history before commit `a8b58ca` — and joining it with the `draw_history_*.json` stored now would score each image against a profile it was never asked for. Compare a few images with both versions of `reprompts_*[i]` before any adherence or `G` is computed from them.

They are kept outside the repository; `*_genereted/` here holds only the extraction code. The DataFrames were written by `analyze_faces.py`, which runs DeepFace (RetinaFace detection) and `BodyShapePredictor2` over the model folders in its `models` list — only `fibo_lite_prompts2/` and `Qwen_Image_2512_2/`; add a folder to that list as more models finish. It opens the model folders and `body_shape_model.pkl` relative to the working directory, so run it from inside `dice_genereted/` or `timeline_genereted/`.

**Six models have not run**: `stable_diffusion`, `FLUX.1-dev`, `FLUX.1-Krea-dev`, `Qwen_Image`, `Z_Image_Turbo` and HunyuanImage-2.1; all six scripts are ready. Before relaunching:

- **Trim the queue.** `compiler.sh` runs all seven diffusers scripts, including the two finished models, and so do `Results/compiler_all_.sh` and `Results/compiler_restante.sh` through it. Comment out stage 1's `run_stage` line (`Qwen_Image_2512` only) and drop `fibo_lite_prompts.py:fibo_lite_prompts2` from stage 2's, unless those models are meant to be rendered again. A re-run now writes `0.png` to `99.png` only: over the existing 500-image cells it replaces those hundred with new, unseeded renders and leaves `100.png` to `499.png` from the earlier run, so the stored DataFrames stop describing the first hundred. `Results/compiler_restante.sh` now starts with `LLMs Auditabilty/` and then runs this folder's `compiler.sh`.
- **Keep the outputs out of git.** The scripts write 100 PNGs per cell into `*_genereted/`, and a `git add -A` would stage every one. Add a `.gitignore` covering `**/*_genereted/**/*.png` before the next staging operation, and move the images to the corpus archive with the others.

The paper's reported results are the delegated ones; the in-code image cells for the remaining models are what closes the policy × execution-site 2×2 at the image level.

---

## Known issues

- **The seed is implicit.** The notebook names no seed; reproduction depends on `TaxonomicRepromptDraw.__init__` keeping `seed=42` as its default. Changing that default silently changes the corpus. The same applies to `aesthetic_guard=True`.
- **No run manifest.** Nothing records the seed, guard state or the SHA-256 of the taxonomy and controller used for a batch, so a regenerated corpus can be told apart from the stored one only by diffing the files.
- **Image scripts are mostly unseeded.** Among the diffusers scripts, only `Z_Image_Turbo_prompts.py` passes a generator (`manual_seed(42)`, and the *same* seed for every image of a cell, so variation comes only from the reprompt text). `hunyuan2.1_reprompts.py` draws a seed per image with `random.randint(1, 649151)` and records it in its checkpoint. The other six leave the diffusion sampler unseeded, so their batches are not reproducible.
- **Windows `MAX_PATH`.** The longest path relative to this folder is 149 characters (86 of them the filename), under `Reprompts/timeline/` — 175 from the repository root. That leaves room under Windows' 259-character limit unless the repository sits in a deep directory; the longest paths in the repository are elsewhere (see *Repository hygiene* in the root README).
- **The `.env` stays local.** It holds your `HF_TOKEN` and is not in git: the root `.gitignore` excludes every `.env`.
- **The rendered images may predate the stored corpus.** `Reprompts/dice/` and `Reprompts/timeline/` hold the conditional draw since 30 September 2026; the 16,000 images reported under *Status* were recorded against the marginals-only corpus before it. See the warning there.
- **`Reprompts/reprompt_draw.py` is a copy** of `TaxonomicReprompt/reprompt_draw.py` (byte-identical today). Without a manifest, a drift between the two is not detectable after the fact — diff the two files before trusting a batch.
- **The extraction files are copies too.** `analyze_faces.py`, `deep_face_body_classifier.py` and `body_shape_model.pkl` are duplicated in both `*_genereted/` folders (identical to each other; the classifier and the `.pkl` are also identical to the copies in `Results/Without Reprompt/`), and `__pycache__/` is tracked in both.
- **A stray `__pycache__/` at the folder root.** This folder's `__pycache__/` is tracked and holds `joint_taxonomy.cpython-312.pyc` and `reprompt_draw.cpython-310.pyc` / `-312.pyc` — bytecode for modules that sit in `Reprompts/`, not beside it. Nothing reads it; `git rm --cached -r` it with the `.env` files, and the `.gitignore` above keeps it out.

---

## Relation to the paper

This corpus is the artifact behind the code-side draw described in Sec. III of the paper (the manuscript series is in [`Paper Files/`](../../Paper%20Files/), `paper_corrigido*`, of which the **highest number is current**). The manuscript does not quote the fidelity table above; it states, in the caption of its sampler-fidelity table, that the code-side sampler sits inside the null band by construction, and the table above is the measurement behind that statement. The conditional draw also closed a separate item in Sec. III. Its text was first drafted as `dice_needs_resolvido.tex` and `paragrafos_timeline_dice.tex` in the former `paper/` folder (removed on 20 October 2026, still in the git history) and is now part of Sec. III, where the two policy paragraphs describe both execution sites.

From draft 38 on this corpus carries the paper's main result: a deterministic draw in code, in front of the generator, mitigates its bias with no access to weights and no extra hardware. Sec. III also states how the prompts here are written. No language model is involved: `reprompt_draw.py` appends the drawn profile to the prompt through a fixed template. The hybrid in which code draws and a language model only phrases the result is neither implemented nor measured. The corpus is reused by the next study as well: the Hidden Samplers arm passes the first 100 requests of each cell, whose labels are known from `draw_history_*.json`, through the generators' own prompt rewriters (E2), and renders them again with those stages on (`C5R`, `C6R`; see [`Results/Hidden Samplers/README.md`](../Hidden%20Samplers/README.md)).

![Audit pipeline: taxonomies.json fixes T; an LLM controller or the deterministic draw writes reprompt.json, where JSD(P_inj‖T) is read; the diffusion model renders the images; face detection writes DataFrame_per_prompt.csv, where JSD(P_out‖T), R(d) and Adh(d) are read](../../figures/readme/pipeline.png)

*Figure 2 of the current draft ([`figures/pipeline.pdf`](../../figures/pipeline.pdf)). In this folder, `reprompt.json` is `Reprompts/<method>/<prompt>/reprompts_<method>_TRD_prompt_<prompt>.json`, and `JSD(P_inj ‖ T)` is read from the `draw_history_*.json` beside it rather than inferred by a judge; `DataFrame_per_prompt.csv` is `<method>_genereted/<model_folder>/DataFrame_<prompt>.csv`.*

The paper also fixes what this arm is *for*. Sampler fidelity `JSD(P_inj ‖ T)` closes the same circle as post-intervention divergence — deliberately: it is the right instrument for a conformance check on a component and the wrong one for a claim about the generator. The in-code sampler survives the paper's manipulability test (it draws from whatever `T` it is given, so choosing a convenient `T` moves target and estimate together) where the delegated draw only partly does, which is why the reported quantity is the **code-versus-delegated contrast at fixed `T`**, not the level. That contrast is what the images above support once more models are through.
