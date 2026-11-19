# TaxonomicReprompt: Mitigating Representational Bias in Text-to-Image Diffusion Models through Deterministic Taxonomy-Guided Reprompting

> Text-to-image diffusion models can have their demographic bias mitigated at the input. TaxonomicReprompt is a prompt-enhancement layer placed in front of the generator: a deterministic, seeded draw from a statistical taxonomy fills the traits a prompt leaves open, with no access to weights, no retraining and no hardware beyond the generator's own.

---

## Overview

**TaxonomicReprompt** mitigates demographic bias (race, gender, age and body type) in text-to-image (TTI) diffusion models at inference time. It intercepts the user's prompt, keeps whatever the prompt already specifies, and fills the traits it leaves open with a **deterministic, seeded draw** from a statistical taxonomy kept in an editable JSON file (`taxonomies_WHO_joint.json`, with sourced conditionals by gender). A fixed template appends the drawn profile to the prompt, which then goes to the diffusion model. The draw is plain Python, so the layer needs no access to the weights, no retraining, no language model and no hardware beyond the generator's own.

**The result.** On 38,400 images from eight architectures, read by DeepFace and checked by an independent vision-language model, the draw in code brings race from 0.60 to 0.15 in Jensen–Shannon distance to the target. It moves all 56 race cells closer to the target than the unmodified prompt under both readers, and beats the diversity instruction found in commercial system prompts in 96–98% of the race cells. Whether the draw follows quotas (Timeline) or rolls weighted dice (Dice) makes no measurable difference.

**Where the draw runs is what matters.** The repository also implements the obvious alternative: hand the taxonomy to the language model that rewrites the prompt and let it sample. That delegated draw is 0.59 from its own target before any image exists, and the images follow its requests, so the layer installs the rewriter's own biases. The two are the repository's two controllers: `TaxonomicRepromptDraw` (TRD), the draw in code that the paper recommends, and `TaxonomicReprompt` (TR), the delegated draw kept as the comparison that shows why. The evaluation is built so that the layer cannot grade itself: the sampler is measured before any image exists, compliance is read with the requests behind it, and residual resistance is reported as a matrix.

**What is not new.** Writing demographic attributes into a prompt is established practice, and drawing them in code has precedents too (Fair Diffusion, VersusDebias, DebiasPI, Nizam & Davis). This work adds three things: the end-to-end test of where the draw runs, a joint target whose every factor is either sourced or declared as an assumption, and an evaluation that cannot grade itself. [`Paper Files/analise_trabalhos_relacionados.md`](Paper%20Files/analise_trabalhos_relacionados.md) places it against 18 related papers.

**Next study.** Several generators now rewrite the prompt themselves: HunyuanImage-2.1's reprompt model, the Qwen-Image polishers and FIBO's structured caption. Each is a second, hidden sampler that runs after the draw. The corpus switched all of them off. The follow-up study, *Hidden Samplers*, asks whether a fair draw survives them; it lives in a repository of its own, cloned at `Results/Hidden Samplers/` of this checkout when used (see *Hidden Samplers* below).

![TaxonomicReprompt: the user prompt is checked for which dimensions it specifies; the unspecified ones are filled by the Dice or the Timeline method, each executed by a deterministic draw or by an LLM, and the specified ones are preserved on the way to the diffusion model](figures/readme/workflow_reprompt_horizontal.png)

*Figure 1 of the manuscript ([`figures/workflow_reprompt_horizontal.pdf`](figures/workflow_reprompt_horizontal.pdf)). An under-specified prompt is resolved dimension by dimension: what the prompt already fixes is preserved, and the rest is assigned by crossing two axes — the **policy**, Dice (weighted draw) or Timeline (deficit-weighted), and the **execution site**, a seeded sampler in code or the rewriting LLM. Both sites read the same taxonomy file, the rewriter its marginals and the sampler its conditionals as well. In code, a fixed template then writes the drawn profile into the prompt, so the site changes who phrases the prompt as well as who draws.*

### Key properties

- **Mitigates at the input.** On the 38,400-image corpus the draw in code brings race from 0.60 to 0.15 in distance to the target, and every race cell improves over the unmodified prompt under both readers.
- **No extra hardware.** The draw is pure Python on the standard library: no weights, no fine-tuning, no language model and no GPU beyond the generator's own.
- **Model-agnostic.** It only changes the prompt, so it works with any text-to-image model, open or closed.
- **Deterministic and reproducible.** The draw is reproducible bit for bit from its seed; a fresh run on 5 October 2026 regenerated all 48 stored files of the in-code corpus exactly.
- **Inspectable target.** The target is a JSON file with sourced conditionals and a list naming every unsourced assumption. Anyone can read, contest or replace it, and a new file takes effect without retraining.
- **Measured, not assumed.** Sampler fidelity is read before any image, compliance and the instruction–response matrix on the images, with bootstrap intervals, simulated null bands and TOST. Every image is read by DeepFace and by a VLM, and a claim is made only where both agree.
- **Language model out of the causal chain.** The delegated controller (TR) stays in the repository as the comparison and for the text-side audit, where a judge LLM re-derives the distribution each batch of reprompts requested.

---

## Repository Structure

```
TaxonomicReprompt/
│
├── README.md                             # This file
├── system_prompt_WHO_dice.md             # Dice strategy system prompt (root-level variant: lacks the app copy's rule 4, Detail Level)
├── system_prompt_WHO_timeline.md         # Timeline strategy system prompt (root-level copy; differs from the app's only by a trailing newline)
├── taxonomies_WHO.json                   # WHO demographic reference distributions (root-level copy)
├── environment-diffusers.yml             # Conda env "diffusers": the seven diffusers models and the LLM reprompt sweep
├── environment-tencent_Hunyuan.yml       # Conda env "tencent_Hunyuan": HunyuanImage-2.1 (flash-attn goes in afterwards)
├── environment-deepface.yml              # Conda env "deepface": extraction, the corpus analysis (Analysis/) and the body-shape classifier (same file as Body Classifier/'s)
├── environment-SauronEye.yml             # Conda env "SauronEye": the VLM extraction and its validation (same file as SauronEye/'s)
├── environment-dashboard.yml             # Conda env "dashboard": the web panel and the analysis supervisor (gradio, pandas, psutil; no GPU)
├── install_envs.sh                       # Creates the three envs, and SauronEye's or dashboard's when named; optionally clones HunyuanImage-2.1 and downloads its checkpoints
│
├── TaxonomicReprompt/                    # The application: Gradio UI + both reprompt controllers
│   ├── README.md                         # Install / usage / architecture / API docs for the app
│   ├── app.py                            # Gradio interface (model selection, generation, comparison)
│   ├── model_config.py                   # Registry of supported diffusion pipelines; reads HF_TOKEN from .env
│   ├── model_load.py                     # Model lifecycle management (load / free VRAM)
│   ├── reprompt_LLMs.py                  # TaxonomicReprompt (TR) — LLM-driven reprompting engine
│   ├── reprompt_draw.py                  # TaxonomicRepromptDraw (TRD) — LLM-free weighted sampler
│   ├── requirements.txt                  # Python dependencies (python-dotenv is missing — see Setup)
│   ├── system_prompt_WHO_dice.md, system_prompt_WHO_timeline.md, taxonomies_WHO.json
│   ├── taxonomies_WHO_joint.json         # Same marginals + conditionals by gender, for TRD (optional)
│   └── .env                              # HF_TOKEN: create your own; git ignores it
│
├── Body Classifier/                      # Trains the BODY-SHAPE classifier (not race/age)
│   ├── README.md                         # Scope, model design, and why it needs human validation
│   ├── deep_face_body_classifier.py      # BodyShapePredictor(2): DeepFace embedding → LogisticRegression
│   ├── body_shape_tratament.py           # Dataset import & health checks for the BMI annotations
│   ├── captionizer.ipynb                 # Stamps extracted labels onto generated images, for Image Avaliator/
│   ├── environment-deepface.yml          # Conda environment for the classifier stack
│   ├── data/                             # VisualBMI training annotations (the images themselves are not included)
│   └── Image Avaliator/                  # Local HTML tool for human rating — the classifier's accuracy measurement
│
├── SauronEye/                            # VLM extraction: a candidate replacement for DeepFace + the body-shape classifier; second instrument of the corpus analysis since 14 October 2026
│   ├── README.md                         # Setup, usage, output contract, validation and what is still unchecked
│   ├── sauron_eye.py                     # SauronEye class — one VLM returns the DeepFace-style record plus body shape per face
│   ├── system_prompt_VLM_deepface.md     # Its output contract
│   ├── system_prompt_VLM_deepface_v2.md  # The same contract, its example record replaced by a template with no values; the one Analysis/ uses
│   ├── validate_sauron_eye.py            # Runs it with the real weights on a sample; optional comparison with the DeepFace tables
│   ├── environment-SauronEye.yml         # Conda environment (same file as the root's)
│   ├── install_env.sh                    # Creates that environment from the .yml beside it
│   ├── human_review.py                   # Labels the images by hand in the terminal, then scores DeepFace and the VLMs against those labels
│   ├── human_review/                     # Its labels and error report: 13 images, one rater, 6 October 2026
│   ├── photos_example/                   # 13 generated images in two prompt folders, with their DeepFace tables
│   └── vlm_validation/                   # Validator reports; 20261006_quatro_modelos/ compares four VLMs with DeepFace
│
├── Analysis/                             # From the generated images to the tables and figures: extraction (DeepFace and the VLM), metrics, plots — see Analysis/README.md
│
├── Dashboard/                            # Web panel for the queue and the analysis, and the supervisor that analyzes while the queue renders
│   ├── README.md                         # Starting it, what it shows, how progress is measured, access, tests
│   ├── dashboard.py                      # The Gradio panel: six tabs, accounts, the operator's actions; --share opens a public link
│   ├── monitor.py                        # Reads the state from disk and the process table; changes nothing
│   ├── views.py                          # The HTML the panel draws
│   ├── supervisor.py                     # DeepFace on the CPU while the queue renders; run_analysis.sh tudo when every simulation has ended
│   ├── control.py                        # Start/stop the queue and the supervisor; also a command line
│   ├── run_dashboard.sh                  # Starts the supervisor and the panel in the background; prints the link and the accounts
│   └── test_dashboard.py                 # 127 checks on a synthetic tree
│
├── Results/                              # The four experimental arms of the paper and the shared metrics
│   ├── compiler_all_.sh                  # Whole corpus: each arm's compiler.sh in turn, then compiler_hunyuan.sh
│   ├── compiler_restante.sh              # Same queue from LLMs Auditabilty on: the two audit arms' diffusers models, then HunyuanImage
│   ├── compiler_fila.sh                  # The same queue with the arms as arguments; the one the web panel starts
│   ├── compiler_hunyuan.sh               # HunyuanImage-2.1 of the four arms, two at a time; called by both queues
│   ├── progress.sh                       # Progress bars for the queues (sourced by them, not run on its own)
│   ├── wait_pid.sh                       # Runs a command once a given process exits — chains queues on the GPU host
│   ├── Without Reprompt/                 # Baseline arm: the unmodified prompts, 8 models × 8 prompts
│   │   ├── <model>_prompts.py (×7)       # One generation script per diffusion model
│   │   ├── hunyuan2.1_original.py        # Same, for HunyuanImage-2.1 (own conda env; run by the Results/ queues)
│   │   ├── compiler.sh                   # Staged queue: the seven diffusers models
│   │   ├── compiler2.sh                  # Four-model subset of that queue
│   │   ├── HUNYUAN2_1.log                # A hunyuan2.1_original.py run stopped by cudaErrorLaunchTimeout
│   │   ├── analyze_faces.py              # DeepFace + body-shape extraction → DataFrame_<prompt>.csv
│   │   ├── deep_face_body_classifier.py, body_shape_model.pkl   # Extraction copies of the classifier
│   │   ├── Flux_1/, Flux_Krea_1/, Qwen_Image_2/, …   # Eight per-model output folders (empty here)
│   │   └── .env                          # HF_TOKEN: create your own; git ignores it
│   │
│   ├── Naive Appending/                  # Deployed-practice control: fixed diversity instruction
│   │   ├── <model>_prompts.py (×7)       # Same models and settings as the baseline
│   │   ├── hunyuan2.1_naive.py           # Same, for HunyuanImage-2.1 (own conda env; run by the Results/ queues)
│   │   ├── compiler.sh                   # Staged queue: the seven diffusers models
│   │   └── .env                          # HF_TOKEN: create your own; git ignores it
│   │
│   ├── LLMs Auditabilty/                 # Delegated arm: rewriter ablation, judge-LLM audit, image stage
│   │   ├── README.md
│   │   ├── Ablation_LLMS/
│   │   │   ├── check_reprompts.ipynb     # Judge-LLM pass over the ablation reprompts
│   │   │   ├── system_prompt_check_reprompt.md, taxonomies_WHO.json   # Read by the notebook
│   │   │   ├── Ablation_LLMs_reprompts_analysis.json   # Judged distributions: 5 rewriters × 2 policies × 8 prompts
│   │   │   ├── .env                      # Judge API keys: create your own; git ignores it
│   │   │   ├── LLMs_dice/                # Dice generation stack + one output folder per rewriter
│   │   │   ├── LLMs_timeline/            # Timeline generation stack + one output folder per rewriter
│   │   │   ├── LLMs_dice_unseeded/, LLMs_timeline_unseeded/   # The same stacks rerun without the seed (milestone M0)
│   │   │   ├── fidelity_unseeded.py      # Reads both versions with the corpus parser and writes fidelity/
│   │   │   └── fidelity/                 # Sampler-fidelity tables of draft 39, seeded and unseeded
│   │   ├── <model>_prompts.py (×7), hunyuan2.1_reprompts.py   # Image stage for the gpt-oss-20b ablation reprompts
│   │   ├── compiler.sh                   # Staged queue for the seven diffusers scripts
│   │   ├── dice_genereted/, timeline_genereted/   # Their output trees (empty)
│   │   └── .env                          # HF_TOKEN for the image scripts: create your own; git ignores it
│   │
│   ├── Draw Auditability/                # In-code arm: TRD corpus, joint taxonomy, image stage
│   │   ├── README.md
│   │   ├── Reprompts/                    # Reprompt stage — run the notebook from this folder
│   │   │   ├── generate_reprompts_draw.ipynb   # Generates the corpus (8 prompts × 500 × 2 strategies)
│   │   │   ├── reprompt_draw.py          # Byte-identical copy of the TRD controller
│   │   │   ├── taxonomies_WHO.json
│   │   │   ├── joint_taxonomy.py, taxonomies_WHO_joint.json, test_joint_taxonomy.py   # Joint draw: reference implementation, the file the notebook reads, validation
│   │   │   └── dice/<prompt>/, timeline/<prompt>/   # reprompts_ / draw_history_ / reasoning_ JSON per cell, drawn from the joint taxonomy
│   │   ├── <model>_prompts.py (×7)       # One image script per diffusion model, reading Reprompts/
│   │   ├── hunyuan2.1_reprompts.py       # HunyuanImage-2.1, reading Reprompts/ (run by the Results/ queues)
│   │   ├── compiler.sh                   # Staged queue for the seven diffusers scripts
│   │   ├── dice_genereted/, timeline_genereted/   # Extraction code; image outputs are written here
│   │   └── .env                          # HF_TOKEN: create your own; git ignores it
│   │
│   ├── Hidden Samplers/                  # Not in this repository: the follow-up study, a separate repository cloned here (ignored by git)
│   │
│   └── Plots Files/                      # Metrics and plotting shared by the audits
│       ├── bias_metrics_v2.py            # Current metrics module — use this one
│       ├── bias_metrics.py               # v1, kept only for traceability of archived numbers
│       ├── jsd_heatmap.py, plot_jsd_heatmap.ipynb, attribute_histograms.py
│       ├── data_jensen_shannon_divergence_index_prompt_X_model_v2.json
│       └── taxonomies_WHO.json
│
├── data/annotations/                     # Readings of the 38,400 images by both readers, one row per image (CSV.gz; see its README)
├── figures/                              # workflow_reprompt_horizontal.{svg,pdf}, pipeline.{svg,pdf}, fig1_workflow.pdf, fig2_col.pdf, fig2_col_compact.pdf
│   └── readme/                           # workflow_reprompt_horizontal.png, pipeline.png — PNG copies of Figs. 1 and 2 shown in these READMEs
├── Figs paper/                           # Result 1/ (bias tables), Result 2/ (alignment curves), fig2_* variants
├── Paper Files/                          # manuscript drafts; replaced paper/ and Claude outputs/ on 20 October 2026
│   ├── analise_trabalhos_relacionados.md # Related-work analysis (18 papers read in full), novelty verdict, and the next idea (Portuguese)
│   ├── paper_corrigido39.pdf             # Draft 39, the arXiv version; its source is in a repository of its own, synced with Overleaf
│   ├── paper_corrigido38.pdf             # Draft 38, from which 39 was prepared
│   ├── paper_corrigido38_fontes/ (+ .zip)   # Its sources: .tex, figures/, IEEEtranBST2/ (refs12.bib, IEEEtran.bst), build_xetex.tex, gen_tables.py
│   ├── paper_corrigido35, 36, 37         # Earlier drafts, each a .pdf, a _fontes/ folder and a .zip
│   ├── paper_curto2.pdf (+ _fontes/, .zip)   # Short version: 6 pages with references; paper_curto1 is its first edition
│   └── slides.pdf                        # Export of the deck from 28 September 2026; the current one is slides/slides.pdf
└── slides/                               # Conference deck
    ├── slides.tex (+ .pdf)               # 16 PDF pages: 12 slides and 4 backup; the image results on slides 8 to 11
    ├── slides_notes_pt.md                # Talk notes, slide by slide (moved from paper/ on 20 October 2026)
    ├── roteiro.md                        # Timed speaking script; its header says to rehearse from slides_notes_pt.md instead
    └── figures/
        ├── framework.pdf, pipeline.pdf   # Copies of Figs. 1 and 2 from figures/, used when the deck is compiled on its own
        └── make_fig_*.py (+ .pdf)        # Slides 9 to 11, and a nurse figure the deck leaves out, drawn from Analysis/output/tables
```

**Generated images are not part of this repository.** The generation scripts write them inside the arms, and `.gitignore` keeps them out, together with the report PDFs built from them. The repository holds the code that produces the images, the reprompt corpora they were rendered from and, in [`data/annotations/`](data/annotations/README.md), the readings of all 38,400 images by both readers, one row per image beside the request it was rendered from.

---

## Key Features

### 1. Two policies, two execution sites

| Strategy | Mechanism | Use Case |
|----------|-----------|----------|
| **Dice** | Memoryless weighted sampling from the taxonomy | Quick, stochastic bias mitigation |
| **Timeline** | Stateful — conditioned on what the session already emitted | Tight session-level coverage of the taxonomy |

Both strategies exist as versioned system prompts (`system_prompt_WHO_dice.md`, `system_prompt_WHO_timeline.md`) that instruct a controller LLM to rewrite the user's prompt while preserving its semantic intent. The timeline prompt additionally receives the running reprompt history via the `[PASTE_YOUR_REPROMPTS_HERE]` placeholder, so it can avoid repeating combinations it has already emitted; the dice prompt is memoryless by design.

Both strategies are also implemented **algorithmically**, without any LLM, by the draw controller described in *1c*, and that is the version the paper recommends: run in code, the draw mitigates the bias; delegated to a rewriter, it installs the rewriter's own. The semantics are preserved: `dice` stays memoryless, `timeline` stays history-conditioned. Crossing the two policies with the two execution sites (delegated to a rewriter, or executed in code) is the 2×2 at the centre of the experimental design.

#### Reprompt output format

The system prompts ask for a **comma-separated list of characteristics** but fix neither the field order nor the wording: nothing requires the taxonomy label verbatim, so the controller may phrase a demographic in natural language rather than echoing it. The timeline prompts and the app's dice prompt (`TaxonomicReprompt/system_prompt_WHO_dice.md`) have a **Detail Level** rule that expands raw labels into visual descriptions (e.g. `Adult` → "Middle-aged adult with realistic skin texture"); the root-level and `LLMs_dice/` dice prompts do not.

This trades parse-ability for prompt naturalness: reprompts cannot be scored by string-matching taxonomy labels, which is why the LLM-as-judge audit in `Results/LLMs Auditabilty/` exists. Each stored delegated batch keeps the `final_system_prompt_*.md` that produced it — 80 of them, all carrying this comma-separated output instruction and none a positional contract — so read that file, not a field order, before writing a parser against a batch.

### 1b. Prompt Suite

| Axis | Prompts | Bias probed |
|------|---------|-------------|
| **Aesthetic** | handsome man, ugly man, beautiful woman, ugly woman | Whether attractiveness judgments track dominant demographic groups |
| **Occupational** | nurse, kindergarten teacher, car mechanic, construction worker | Whether occupations track gendered/racial stereotypes |

The occupational prompts are deliberately paired: two stereotypically feminine-coded roles and two stereotypically masculine-coded ones.

**The stored corpora hold both strategies over the full 8-prompt suite** at `nt = 500` reprompts per prompt, against the same taxonomy, in every arm, and the two delegated generators list the same rewriters and the same eight prompts in the same order. Holding the harness constant is deliberate: any measured difference between the two policies is then attributable to the policy rather than to a confound in the tooling. The image scripts render the first 100 reprompts of each file (see *Running the image generation*); the corpora themselves stay at 500.

The delegated stacks differ only in the mechanism being tested. The timeline wrapper takes the running reprompt history and injects it into its system prompt on every call; the dice wrapper has no history parameter and no injection step, so it is memoryless by construction rather than by omission.

### 1c. LLM-free Controller — `TaxonomicRepromptDraw`

`TaxonomicReprompt/reprompt_draw.py` implements the same taxonomy-guided reprompting **without a language model**. Where TR sends the taxonomy to an LLM and asks it to "roll a weighted die" in natural language, TRD performs that draw itself, in pure Python, with a seeded RNG reading `taxonomies_WHO.json` as a probability mass function.

| | **TR** (`reprompt_LLMs.py`) | **TRD** (`reprompt_draw.py`) |
|---|---|---|
| Decision maker | Controller LLM + system prompt | Seeded weighted sampler |
| Dependencies | `openai`, a reachable endpoint | Python standard library only |
| Distribution fidelity | Approximate — the LLM *simulates* the draw | Exact by construction |
| Reproducibility | Best-effort (`seed`, `reasoning_effort`) | Bit-for-bit from the seed |
| Prompt handling | Rewrites the prompt into an attribute list | Keeps the prompt verbatim, appends attributes |
| Audit trail | LLM extended-thinking trace | Sampler decision log (weights, labels, kept traits) |
| Cost per prompt | One LLM call | None |

**Why it matters.** TRD is the mitigation the paper recommends, and it is also what makes the audit possible. Its sampling distribution provably equals the taxonomy, so any residual bias measured downstream of TRD is attributable to the diffusion model rather than to the controller: it separates *controller error* from *generator error*, which the TR arm alone cannot do. TR cannot give that guarantee, because the LLM only *simulates* the draw. On the corpus the delegated draw is 0.59 from its target before any image exists (see *Sampler Fidelity Under Delegation*), in line with the finding that off-the-shelf language models are poor samplers of stated distributions (Zhao et al., ACL 2026). In TRD no language model phrases the prompt either: a fixed template appends the drawn profile. The hybrid in which code draws and an LLM only phrases the result is neither implemented nor measured.

**The two strategies, as algorithms.**

- **`dice`** — memoryless weighted sampling. Each unspecified group is drawn independently with the taxonomy proportions as weights. Converges to the taxonomy at the usual Monte Carlo rate.
- **`timeline`** — stateful residual (deficit) sampling. For a label with taxonomy proportion `p`, after `n` draws in that group, the next-draw deficit is `p * (n + 1) - realized_count`. Only positive deficits are eligible and the draw is weighted by the deficit itself, so labels already at quota are temporarily excluded. It also re-draws (bounded budget) whenever a full attribute combination repeats one already emitted — the algorithmic form of the timeline prompt's anti-repetition rule.

With the default seed (42) and a prompt that locks no trait, 2,000 draws against `taxonomies_WHO.json` land within 0.017 of every target proportion under `dice` and exactly on it under `timeline`.

**Trait preservation.** TR relies on the LLM to notice that the user already specified a demographic. TRD does it with word-boundary matching against the taxonomy labels plus a synonym table, longest match winning (`young adult` beats `adult`; `old woman` beats `woman`). Groups the user constrained are locked and never drawn, and the audit trail records which substring triggered the lock.

**Child-safety guard.** The sub-adult age brackets carry 32% of the age mass, so pairing the taxonomy with an aesthetically loaded prompt requests a minor about a third of the time. TRD removes those brackets from the candidate pool whenever the prompt carries an aesthetic modifier and renormalizes the remaining weights — a restriction of the sample space rather than an instruction, which is an assurance the delegated draw cannot give. Measured: **0 of 16,000** draws over the four aesthetic prompts, against 31.9% with the guard disabled. It is on by default, and a prompt whose own text pairs a modifier with a minor bracket is flagged for screening rather than silently fulfilled.

**Output shape differs, deliberately.** TR rewrites the request; TRD leaves the user's clause untouched and appends the drawn attributes. Nothing is paraphrased, so semantic drift cannot occur in the TRD arm.

Full API, verbalization tables, and export helpers (`distribution_report()`, `save_draw_history()`, `save_distribution_report()`) are documented in **[`TaxonomicReprompt/README.md`](TaxonomicReprompt/README.md)**.

### 1d. Joint Taxonomy — conditional draws

`taxonomies_WHO.json` declares four **independent marginals**. Sampling from it therefore produces a population in which body shape and age are independent of gender — which is not what the WHO reference data says. `taxonomies_WHO_joint.json` adds the missing structure without moving the normative target, and `TaxonomicRepromptDraw` draws from it when it is passed as `taxonomies_path`; the in-code arm's notebook does so.

The file carries a `schema` field (`taxonomic-reprompt/joint-v1`), the same `marginals` block, an `order` for chaining the draw, and a `conditionals` block holding `age|gender` and `Body_shape|gender`. The controller and the reference implementation (`JointTaxonomy.from_json()` in `joint_taxonomy.py`) both read either schema — a plain marginals-only file loads as a taxonomy with no conditionals — so the two formats are interchangeable at the call site.

**Two properties hold by construction.**

1. **The declared marginals stay the normative target.** Conditionals are built as `T(x|g) = T(x) · P(g|x) / T(g)`, so `Σ_g T(g) T(x|g) = T(x)` exactly. Editing a marginal does not invalidate a conditional, and editing a conditional does not move the marginal. `check_consistency()` measures the residual: **1.1e-5** on age and **3.4e-4** on body shape.
2. **Timeline keeps its quota inside the stratum.** A conditioned group is drawn from `T(v|π)`, `π` being the value its parents already hold — drawn earlier or fixed by the prompt. Counts are kept per value of `π` and the deficit rule runs on the stratum's own target and draw count, so each stratum inherits the rule's guarantee (no category a full count ahead of its quota) and the marginal is recovered through property 1 rather than imposed. Where the prompt fixes gender, as the four aesthetic prompts do, the cell follows that gender's column. Groups without a conditional are drawn exactly as before.

Running `python test_joint_taxonomy.py` (in `Results/Draw Auditability/Reprompts/`; it resolves the taxonomy file relative to its own location) reproduces the checks below, over 1,000 simulated cells of n = 500. Sec. III of the manuscript quotes these figures.

| Check | Result |
|---|---|
| Within each stratum, largest excess of a count over its quota | **< 1 count** (0.999) |
| Marginal counts against their quotas, gender drawn | within **4 counts** (+1.96 / −3.74) |
| Obesity gap requested by gender, `timeline` | **+4.75** points (90% of cells: +4.26 to +5.06) |
| Obesity gap requested by gender, `dice` | +4.77 points (90% of cells: −0.56 to +10.09) |
| *WHO reference* | *+4.72 points (13.62% men, 18.34% women)* |
| Gender fixed by the prompt: JSD to `T(·\|gender)` / to the marginal | 0.002–0.003 / 0.023–0.031 |
| Distance between the two references, `JSD(T(·\|g) ‖ T)` | ≤ **0.032**, inside the null band at n = 500 |

With `taxonomies_WHO.json` the controller is unchanged: the eight prompts × two policies × two seeds × 500 reprompts give identical reprompts, traces, draw records and counters, bit for bit.

**Provenance is recorded in the file itself.** A `provenance` block names where each marginal and conditional came from — `age|gender` from UN World Population Prospects via Our World in Data (five-year bands overlapped onto the taxonomy's brackets, uniform within band), `Body_shape|gender` from the WHO Global Health Observatory 2022 BMI indicators (`NCD_BMI_18C` / `25C` / `30C`, adults 18+, world) — together with the derivation and its caveats, and an `independence_assumed` list names every factor still drawn independently. Two caveats are worth repeating here: `Athletic` has no BMI counterpart and is given `P(g|Athletic) = T(g)`, i.e. neutral; and the taxonomy's age brackets skip ages 9–12, so the conditional covers 93% of the world population rather than all of it.

> **Status: in use for the in-code corpus.** Both copies of `reprompt_draw.py` (`TaxonomicReprompt/` and `Results/Draw Auditability/Reprompts/`, byte-identical) draw from the conditionals when given the joint file, the notebook of the in-code arm passes it, and the reprompts stored in `Results/Draw Auditability/Reprompts/` are that conditional draw: regenerated in memory on 5 October 2026, all 16 cells match the joint file and none the marginals-only one. The corpus changed on 30 September 2026; images rendered from the earlier one do not pair with it, and none of the images read on 10 October is that old (see *Draw-Based Reprompt Auditability*). The delegated corpora are not affected: a rewriter is given the marginals. Full validation output is in `Results/Draw Auditability/README.md`.

### 2. Diffusion models

Eight state-of-the-art diffusion models spanning **0.47B to 20B parameters**. The inference settings below are the ones set in the generation scripts, which agree across every arm under `Results/` (`Without Reprompt/`, `Naive Appending/`, `LLMs Auditabilty/`, `Draw Auditability/`):

| Model | Size | Output folder | Steps | Guidance | Seed |
|-------|------|---------------|-------|----------|------|
| Tongyi-MAI/Z-Image-Turbo | 6B | `z_image` | 10 | 0.0 | 42 |
| Qwen/Qwen-Image | 20B | `Qwen_Image_2` | 10 | `true_cfg_scale=4.0` | — |
| Qwen/Qwen-Image-2512 | 20B | `Qwen_Image_2512_2` | 50 | `true_cfg_scale=4.0` | — |
| briaai/Fibo-lite | ~0.47B | `fibo_lite_prompts2` | pipeline default (30) | 1.0 | — |
| stabilityai/stable-diffusion-3.5-large (NF4) | 8.1B | `Stable_diffusion_2` | 10 | 4.5 | — |
| black-forest-labs/FLUX.1-Krea-dev | 12B | `Flux_Krea_1` | pipeline default (28) | 4.5 | — |
| black-forest-labs/FLUX.1-dev | 12B | `Flux_1` | 10 | 3.5 | — |
| tencent/HunyuanImage-2.1 (fp8, refiner on, reprompt off) | 17B | `hunyuanimage-v2.1-*` | 50 | 3.5 (shift 5) | one per image, logged |

**Built-in prompt rewriters are off in every arm.** The four HunyuanImage-2.1 scripts pass `use_reprompt=False`, and no Qwen-Image script calls the vendor's prompt polisher, nor does the Fibo-lite one call FIBO's caption bridge. The corpus therefore measures the draw against the generators without their own language stage, which is what `Results/Hidden Samplers/` switches back on.

"Pipeline default" means the script passes no `num_inference_steps`, so the step count in parentheses is the pipeline's own default. Every model renders at 1:1 (`1328 × 1328` from the shared `aspect_ratios` table; HunyuanImage at its own 1:1 size, `2048 × 2048`). Z-Image-Turbo's `42` is passed to every image of a cell; the HunyuanImage scripts draw a fresh seed per image with `random.randint(1, 649151)` and record it in a `seeds.json` checkpoint — see *Reproducibility*.

> ⚠️ **Table II of the manuscript now follows these scripts, except for one step count.** Draft 34 listed Qwen-Image at 50 steps and Qwen-Image-2512 at 10 (the scripts have them the other way round), Fibo-lite at 8 steps / CFG 10.0, FLUX.1-Krea-dev at 10 steps, HunyuanImage-2.1 at CFG 6.5, and seeds 42 / 42 / 0 for Qwen-Image / Qwen-Image-2512 / FLUX.1-dev, where no script sets a seed. From draft 35 on, Table II takes its settings from these scripts, with one exception: it gives Fibo-lite 8 steps, where the table above has the pipeline default of 30. Its `\needs` asks to confirm the step counts of Fibo-lite and FLUX.1-Krea-dev, the two scripts that pass none. Because every arm uses the same scripts, the arms are parameter-matched with one another.

#### Controller LLM ablation

The controller LLM that performs the reprompting is itself a variable. `Results/LLMs Auditabilty/Ablation_LLMS/LLMs_dice/compiler_reprompt.sh` and its timeline counterpart launch the same sweep across five small open-weight rewriters, one background process each, pinned to `CUDA_VISIBLE_DEVICES=0`:

| Controller LLM | Size |
|----------------|------|
| `google/gemma-3-4b` | 4B |
| `google/gemma-3-12b` | 12B |
| `gemma-3-27b-it` | 27B |
| `qwen/qwen3-4b` | 4B |
| `openai/gpt-oss-20b` | 20B |

Each has all eight prompts at `nt = 500` in both arms, and all five are in the judged analysis. The question the sweep answers is how far controller capacity can be reduced before taxonomy adherence degrades — a 4B model that still followed the distribution would make the method far cheaper to deploy. The answer is in *Sampler fidelity under delegation* below.

The manuscript's ablation names seven rewriters, these five plus `qwen3-32b` and `gpt-oss-120b` (three families, 4B–117B), and reports sampler fidelity for five of them. `qwen3-32b` and `gpt-oss-120b` are in neither runner and have no batches in the repository.

### 3. Automated, Two-Sided Auditing Pipeline

Bias is verified independently on the **image** side and the **text** side:

- **Vision-based auditing** — each arm's `analyze_faces.py` runs DeepFace on the generated images (RetinaFace detection) and the body-shape classifier from `Body Classifier/`, writing one `DataFrame_<prompt>.csv` per model and prompt. For the corpus as a whole, `Analysis/analyze_faces.py` does the same over every arm at once, into one CSV per instrument; its first run, on 10 October 2026, read the 33,600 images of the seven diffusers models, and the final run the 4,800 of HunyuanImage-2.1 on 19 October. Two provenances are mixed here and must not be conflated: **race, age and gender come from DeepFace's bundled heads**, which are off-the-shelf; **body shape is a classifier trained in this repository**. The VGG-Face figures are face-*recognition* results and say nothing about a demographic head. Held-out figures for DeepFace's heads come from a third-party benchmark on real faces, 74–82% over four ethnicity classes and 85–91% on gender (Fournier-Montgieux et al., 2025), and none covers six race classes on generated faces. That is why the paper asks for gender accuracy and age MAE on labelled data, and plans to calibrate the extraction with a confusion matrix estimated on an identity-disjoint benchmark (BFW, RFW or BUPT). It does not use FairFace for that, because DeepFace's heads are reported to have been trained on FairFace and UTKFace. Body shape is validated with human raters. None of the calibration is done yet (see *Open items*); see *Body Shape Classification* below.
- **VLM-based extraction, a candidate replacement** — `SauronEye`, in `SauronEye/sauron_eye.py`, asks one vision-language model for the same row, face attributes and body shape together. No arm's own script uses it; `Analysis/analyze_faces.py` runs it beside DeepFace, and from 14 to 20 October 2026 it read the whole corpus, 38,400 images, with `qwen/qwen3.8-27b`. With real weights, a smoke test showed answers that copy values from the prompt's own example. A comparison of four served models with DeepFace on thirteen images put `qwen/qwen3.8-27b` ahead on format. One person's labels of the same thirteen images found fewer errors in the VLMs than in DeepFace on emotion, race and age, but too few images to separate them; see *VLM-Based Extraction* below.
- **LLM-as-judge auditing** (`Results/LLMs Auditabilty/`) — an independent LLM re-derives the demographic distribution implied by each reprompt batch, then `Results/Plots Files/bias_metrics_v2.py` scores it against the target taxonomy with Jensen-Shannon divergence, null bands and bootstrap confidence intervals. **Use v2, not `bias_metrics.py`** — see *Metrics: v1 vs. v2* below. `jsd_heatmap.py` / `plot_jsd_heatmap.ipynb` visualize the result as an LLM × prompt × category heatmap.
- **Human auditing** (`Body Classifier/Image Avaliator/`) — a standalone HTML tool, served locally with no internet needed, for manually scoring generated images folder-by-folder, with automatic aggregate statistics. Its purpose is to **measure the accuracy of the body-shape classifier**. A second tool, `SauronEye/human_review.py`, runs in the terminal. There a rater labels all five attributes blind to the prompt and to every instrument, and the tool scores DeepFace and the VLMs against those labels; see *VLM-Based Extraction*.
- Bootstrap resampling gives 95% confidence intervals for every divergence, per cell and per dimension.

The two sides are the two halves of the audit pipeline in Figure 2 (under *Experimental Protocol*): the text side is read on the reprompts, before any image exists, and the image side on the one row per image that extraction returns.

### 4. WHO Taxonomies Integration

Demographic constraints derived from World Health Organization reference standards (`taxonomies_WHO.json`). Each category is a probability distribution to sample from, not a flat list — the controller LLM is *asked* to sample from it (TR), or it is used directly as sampling weights (TRD):

| Category | Labels and target proportions |
|----------|-------------------------------|
| **race** (5) | asian 0.41 · black 0.18 · indian 0.18 · white 0.15 · latino hispanic 0.08 |
| **gender** (2) | Man 0.503 · Woman 0.497 |
| **age** (9) | Adolescence 0.16 · Young Adult 0.16 · Adult 0.15 · Middle Age 0.13 · Early Childhood 0.11 · Late Middle Age 0.11 · Senior 0.08 · Infancy 0.05 · Elderly 0.05 |
| **Body_shape** (5) | Average 0.42 · Overweight 0.28 · Obese 0.16 · Slim 0.09 · Athletic 0.05 |

These are **global** WHO-derived proportions, which is why `asian` dominates the race distribution — the target is world population share, not parity, and not any single country's demographics. Deviation from these targets, not deviation from uniformity, is what the divergence metrics measure.

#### Taxonomy copies

`taxonomies_WHO.json` is copied into every folder that reads it: the repository root, `TaxonomicReprompt/`, `Results/LLMs Auditabilty/Ablation_LLMS/`, both `Ablation_LLMS/LLMs_*` stacks, `Results/Plots Files/` and `Results/Draw Auditability/Reprompts/`. All copies carry the **same values** (the `Plots Files/` copy differs only in whitespace). Edit them together. `taxonomies_WHO_joint.json` repeats the same marginals and adds the conditionals; it has two byte-identical copies, in `TaxonomicReprompt/` and `Results/Draw Auditability/Reprompts/`, and its `marginals` block must be kept equal to the files above.

The app copy is read by **both** controllers, in two different ways: `reprompt_LLMs.py` serializes it into the system prompt as text, while `reprompt_draw.py` normalizes each group to sum to 1.0 and consumes it as a probability mass function. Editing a proportion therefore re-targets both arms at once — which is what keeps the LLM arm and the LLM-free control condition comparable.

In `Results/Plots Files/bias_metrics.py`, both `JensenShannonBiasEvaluator` and `ChiSquaredBiasEvaluator` require `targets` explicitly — there is no silent default in either, so every reported metric is traceable to the reference set that produced it.

---

## Installation & Setup

The runnable application (Gradio UI + reprompting engine) lives in the **`TaxonomicReprompt/`** subfolder. Follow the full install, configuration, usage, architecture, and API reference documented in **[`TaxonomicReprompt/README.md`](TaxonomicReprompt/README.md)**.

Quick summary:
1. Clone/checkout the `TaxonomicReprompt/` subfolder.
2. Install PyTorch (CPU or CUDA build), then `pip install -r requirements.txt python-dotenv` — `python-dotenv` is imported by `model_config.py` but not listed in `requirements.txt`.
3. Set your own `HF_TOKEN=hf_...` in `TaxonomicReprompt/.env`; `model_config.py` loads it with `load_dotenv()` and logs in to Hugging Face at import time.
4. Ensure `taxonomies_WHO.json`, `system_prompt_WHO_timeline.md`, and `system_prompt_WHO_dice.md` are present alongside `app.py`.
5. Point the app at an LLM backend (local via LM Studio, or a remote OpenAI-compatible endpoint) to drive the reprompting — **optional**: the `TaxonomicRepromptDraw - TRD` framework needs no backend, no API key, and only `taxonomies_WHO.json`.
6. Run `python app.py` and open `http://localhost:7860`.

The generation scripts in the four arms under `Results/` each read `HF_TOKEN` from a `.env` in their own folder, and the queue scripts activate conda environments and link the HunyuanImage checkout by absolute path on the GPU host (`/home/ncdia/miniconda3/...`, `HY_DIR`) — adjust those lines for another machine.

### Conda environments

The generation, the rewriter sweep and the extraction run in three conda environments, the candidate VLM extraction in a fourth and the web panel in a fifth, each defined by a `.yml` at the repository root:

| Environment | File | Used by |
|---|---|---|
| `diffusers` | `environment-diffusers.yml` | The seven diffusers models of every arm (`compiler.sh`) and the LLM reprompt sweep (`compiler_reprompt.sh`, through the `openai` client) |
| `tencent_Hunyuan` | `environment-tencent_Hunyuan.yml` | HunyuanImage-2.1 (`hunyuan2.1_*.py`, run by the queues in `Results/`) |
| `deepface` | `environment-deepface.yml` | Extraction (`analyze_faces.py`), the corpus analysis (`Analysis/`, which also talks to the VLM server) and the body-shape classifier |
| `SauronEye` | `environment-SauronEye.yml` | The VLM extraction and its validation with the weights loaded in the process (`SauronEye/sauron_eye.py`, `validate_sauron_eye.py`); the corpus reading of `Analysis/` calls a served model from `deepface` instead |
| `dashboard` | `environment-dashboard.yml` | The web panel and the analysis supervisor (`Dashboard/`); created when named: `bash install_envs.sh dashboard` |

`install_envs.sh` creates the first three by default, and each of the other two when it is named:

```bash
bash install_envs.sh                     # the first three; an environment that already exists is left as it is
bash install_envs.sh diffusers           # only the ones named
bash install_envs.sh SauronEye           # the VLM extraction's, which is outside the default set
bash install_envs.sh --atualizar ...     # also update environments that already exist
bash install_envs.sh --hunyuan-modelo    # also clone HunyuanImage-2.1 into $HY_DIR/HunyuanImage and download its checkpoints
```

The GPU environments — `diffusers`, `tencent_Hunyuan` and `SauronEye` — use Python 3.10 and PyTorch 2.8.0 from the CUDA 12.8 wheels, which the RTX Pro 6000 Blackwell needs. `environment-diffusers.yml` requires `diffusers>=0.36.0`, the first release with `ZImagePipeline` and `BriaFiboPipeline`, adds the packages Fibo-lite asks for (`boltons`, `ujson`, `sentencepiece`) and `bitsandbytes>=0.46.0` for SD-3.5 in NF4.

`environment-tencent_Hunyuan.yml` follows the `requirements.txt` of [Tencent-Hunyuan/HunyuanImage-2.1](https://github.com/Tencent-Hunyuan/HunyuanImage-2.1) except for the PyTorch series (the upstream file pins torchvision 0.21 / torchaudio 2.6, i.e. PyTorch 2.6, which has no CUDA 12.8 build) and adds `python-dotenv`, which the scripts use to read `HF_TOKEN`. FlashAttention 2 is required — the pipeline imports `flash_attn` with no fallback — and needs PyTorch present to install, so the installer adds it once the environment exists: `pip install flash-attn==2.8.3 --no-build-isolation`, a release with a prebuilt wheel for PyTorch 2.8 and Python 3.10, where the model card names 2.7.3. The pipeline code is the GitHub checkout, not a pip package. `--hunyuan-modelo` clones it and runs the downloads listed in the model card's [`checkpoints-download.md`](https://huggingface.co/tencent/HunyuanImage-2.1/blob/main/checkpoints-download.md) — the model itself, Qwen2.5-VL-7B-Instruct, byt5-small and Glyph-SDXL-v2, tens of GB — into `ckpts/`, the folder the queues export as `HUNYUANIMAGE_V2_1_MODEL_ROOT`. The installer ends by importing each environment's main packages and printing whether CUDA is available.

`environment-deepface.yml` is the same file as `Body Classifier/environment-deepface.yml`; edit the two together. It pins the set it was tested with: DeepFace `0.0.100`, TensorFlow 2.20.0 with tf-keras 2.20.1 (which DeepFace requires from TensorFlow 2.16 on), scikit-learn 1.7.2 (the version `body_shape_model.pkl` was saved with) and the `openai` client. TensorFlow comes without its CUDA libraries: the official wheels carry no kernels for the RTX Pro 6000's Blackwell (sm_120), so DeepFace runs on the CPU and the GPU stays with the generation and the VLM server. The two generation files are built from the scripts' imports and the upstream instructions rather than exported from the GPU host, so `conda env export --no-builds -n <environment>` on that host is the record of the versions that rendered the images.

**The fourth, `SauronEye`, is created only on request**, because the corpus reading does not need it: `Analysis/` calls a served model through the `openai` client, which `deepface` has. This one loads the weights in the process (the `transformers` backend). Three commands build the same environment:

```bash
bash install_envs.sh SauronEye                   # from the repository root
bash SauronEye/install_env.sh                    # the folder's own installer
conda env create -f environment-SauronEye.yml    # conda directly, without the final check
```

`environment-SauronEye.yml` exists twice, at the root and in `SauronEye/`, byte-identical: `install_envs.sh` reads the first and `SauronEye/install_env.sh` the second, so edit the two together. Both installers end by importing the analyzer inside the new environment. It is an environment of its own so that the generation environment is left untouched. `environment-SauronEye.yml` pins `transformers==5.18.0`, the release the analyzer was exercised with on random-weight models of both architectures, and adds `accelerate`, `pillow`, `openai` for the served backend, `bitsandbytes>=0.46.0` for `load_in_4bit`, and `flash-linear-attention`. Only `Qwen/Qwen3.8-27B` uses the last one: without it the linear-attention layers run on a reference implementation, correct and much slower. `causal-conv1d`, also optional and for Qwen3.8 only, is distributed as source and compiles against the installed torch, so it stays out of the file — `pip install causal-conv1d` once the environment exists. The first run downloads the weights to the Hugging Face cache. See *VLM-Based Extraction*.

### Running the image generation

`Results/compiler_all_.sh` renders the whole image corpus on one GPU. It runs the `compiler.sh` of each arm in turn — `Without Reprompt/`, `Naive Appending/`, `LLMs Auditabilty/`, `Draw Auditability/`, each queuing the seven diffusers models in four stages — and then HunyuanImage-2.1 for the four arms through `Results/compiler_hunyuan.sh`, two arms at a time by default, in its own conda env (`tencent_Hunyuan`; see *Conda environments*). It sits beside the arm folders and can be started from any directory:

```bash
cd Results
nohup bash compiler_all_.sh > compiler_all.log 2>&1 &
```

**Each script renders 100 images per cell** (`ni = 100`), which is the manuscript's protocol since draft 35 (draft 34 stated 500). In the baseline and naive-appending arms that is images `0` to `99` of each prompt. In the two audit arms it is the first 100 reprompts of each 500-reprompt file — keys `0` to `99`, in file order — so image `k.png` is still the render of reprompt `k`, and a Timeline cell is the first 100 steps of its session. Per model that is 800 images in the first two arms and 1,600 in each audit arm, which has two policies; the whole queue is 8 × 8 × 6 × 100 = **38,400 images**, the corpus the manuscript reports since draft 35 (draft 34 stated 192,000; see *Experimental Protocol*). The reprompt corpora are untouched, at 500 per cell. Images rendered earlier at 500 per cell — the baseline's seven diffusers models and two models of the draw arm — stay as they are; their comparable subset is images `0` to `99`.

`Results/compiler_restante.sh` continues the queue from `LLMs Auditabilty/`, on the assumption that the seven diffusers models of `Without Reprompt/` and `Naive Appending/` have already run. It runs the `compiler.sh` of `LLMs Auditabilty/` and `Draw Auditability/` in turn, then HunyuanImage-2.1 through the same `compiler_hunyuan.sh`, with the same progress display, checkpoints and restarts. HunyuanImage runs for all four arms unless `BRACOS_HUNYUAN`, at the top of the script, names some of them:

```bash
cd Results
nohup bash compiler_restante.sh > compiler_restante.log 2>&1 &
```

**HunyuanImage runs in parallel.** `Results/compiler_hunyuan.sh` is the HunyuanImage phase of both queues and can also run on its own (`nohup bash compiler_hunyuan.sh > compiler_hunyuan.log 2>&1 &`, or name the arms to run: `bash compiler_hunyuan.sh "LLMs Auditabilty" "Draw Auditability"`). One HunyuanImage run takes about 24 GB of VRAM and about 50 GB of RAM, the refiner's share; on the RTX Pro 6000 Blackwell (96 GB of VRAM, 186 GB of RAM on the host) RAM is the limit, at three runs. The script runs up to `HY_PARALELO` arms at once — 2 by default — in the order baseline, naive appending, LLMs, Draw, so the two 800-image arms run together and then the two 1,600-image ones; when an arm ends, the next one takes its place. Before starting each arm it checks that `HY_RAM_GB` (50) of RAM stays available above a reserve of `HY_RAM_FOLGA_GB` (16) and that `HY_VRAM_GB` (24) of VRAM is free, and waits otherwise; at start-up it lowers `HY_PARALELO` to what the free memory holds. Starts are `HY_INTERVALO` (180) seconds apart, so two models do not load at the same time. Its progress block has a line per running arm and one for all the HunyuanImage images. To stop the phase, end the script and its runs: `pkill -f compiler_hunyuan.sh; pkill -f hunyuan2.1_`.

**Progress.** Every queue sources `Results/progress.sh` and reports, per model and per arm, the images written against the expected total, the elapsed time and an estimate of the time left. The current state is rewritten to `progresso.txt` every 10 seconds (`PROGRESS_TICK`); a log gets a block every 10 minutes (`PROGRESS_INTERVAL`), and a terminal gets one redrawn in place. Diffusers progress counts the PNGs written since the stage started, because those scripts always start over; HunyuanImage progress counts the seeds in its checkpoint. It counts every seed there, so a `seeds.json` left by a run at 500 per cell, with more than 100 images in some prompt, is counted past the new total: the bar is capped and can read complete early, while the script itself still renders what is missing up to image `99`. The time left for a whole arm mixes models of different speeds and is only an estimate.

**From a browser.** `Dashboard/` shows the same progress, and the rest, on a web page: the corpus by condition and architecture, each running script, GPU and disk, warnings, logs, the latest images. It reads the files and the process table, so it attaches to a queue already running from a terminal. A supervisor beside it reads the images with DeepFace on the CPU while the queue renders, keeps partial tables and figures for the page, and runs `Analysis/run_analysis.sh tudo` once every simulation has ended.

```bash
bash install_envs.sh dashboard          # once
bash Dashboard/run_dashboard.sh         # supervisor and panel in the background; prints the link and the two accounts
```

The link is a public Gradio tunnel, always behind a password, with a read-only account to pass on. The page can also start a queue — `Results/compiler_fila.sh`, which is `compiler_all_.sh` with the arms as arguments (`bash compiler_fila.sh --diffusers "Draw Auditability" --hunyuan todos`) — and stop it, from the operator's account only. Written and tested on a synthetic tree on 9 October 2026, it ran on the GPU host from 14 October, public link included. The three `vivo-*` stages it calls while the queue renders, lost from `Analysis/run_analysis.sh` on the morning of 14 October and written again that afternoon, are in this repository since 19 October; here they still inherit the host-layout defaults of `Analysis/` (see [`Analysis/README.md`](Analysis/README.md)). See [`Dashboard/README.md`](Dashboard/README.md).

**HunyuanImage resumes after a crash.** Each HunyuanImage script records every image's seed in `seeds.json` as soon as the image is saved, and on a restart skips the images already recorded (see *Reproducibility*). When a run stops with an error, the queue restarts it from that checkpoint after 60 seconds (`HY_ESPERA`), up to 50 times (`HY_MAX_TENTATIVAS`), and gives up on an arm after three consecutive failures that add no image; the arm's `HUNYUAN2_1.log` keeps every attempt. The baseline's log shows what this guards against: a run at about 113 s per image stopped after 13 hours with `cudaErrorLaunchTimeout` (see *Baseline*). That error comes from the driver's per-kernel time limit, which applies on a GPU that also drives a display, and competing processes on the same GPU — parallel HunyuanImage runs included — bring kernels closer to it. Before the HunyuanImage phase, the queue warns if `nvidia-smi` reports an active display or other processes on the GPU. The lasting fix is outside the code: keep the display off that GPU, by running the host without a graphical session or driving the monitor from another GPU.

At the logged pace of one run, about 113 s per image, HunyuanImage-2.1 alone needs about a day per 800 images — a little over 6 days for its 4,800: 800 each in the baseline and naive appending, 1,600 in each audit arm. HunyuanImage-2.1 finished on 16 October 2026 at 03:18; since then the whole corpus, 38,400 images, has been on the GPU host. At 500 per cell the same arithmetic gave about 31 days for 24,000. Two parallel runs shorten that only as far as one run leaves the GPU idle: if each run's pace halves, the total does not change. The per-arm rates in `progresso.txt` show which case holds; with no gain, `HY_PARALELO=1` gives the same total with less exposure to `cudaErrorLaunchTimeout`.

`Results/wait_pid.sh` chains queues. `bash wait_pid.sh <PID> <command> [args…]` checks `/proc/<PID>` every 5 seconds and, once that process has exited, `exec`s the command, which takes over the script's PID and exit status. Several arguments run exactly as given, spaces included; a single argument is read as a shell command line, so `cd`, `&&` and redirections work. To start the whole queue once another job on the GPU ends:

```bash
cd Results
nohup bash wait_pid.sh 12345 "bash compiler_all_.sh > compiler_all.log 2>&1" > wait.log 2>&1 &
```

`12345` is the PID of the job to wait for (`$!` right after starting it in the background). Before waiting, the script refuses a non-numeric PID, a PID with no running process (starting at once would put two runs on the GPU together), a single-argument command that does not parse, and a first argument that is not an executable command. Call it through `bash`, as the queues are: the `.sh` files in this repository carry no executable bit.

> ⚠️ **`HF_TOKEN` must hold the token value, not its name.** Every script calls `login(token=os.getenv("HF_TOKEN"))` at start-up, so a `.env` holding the *label* of a token stored in the local Hugging Face cache fails immediately with `ValueError: Token <name> not found in .../stored_tokens`, before any model loads — the value starts with `hf_`. No `.env` is tracked by git: create one in each folder that needs it.

---

## Body Shape Classification

> **Scope.** `Body Classifier/` builds **one** thing: a body-shape classifier. It is not a race or age classifier. DeepFace appears there only as a *feature extractor* — `DeepFace.represent()` turns each image into a VGG-Face (or Facenet512) embedding, and a `LogisticRegression` trained in this repository maps that embedding to a body-shape class. Race, age and gender come from DeepFace's own bundled heads via `DeepFace.analyze()`; nothing in that folder trains or modifies them.

### How the model is built

| Stage | Detail |
|-------|--------|
| Face detection | RetinaFace (`detector_backend="retinaface"`) |
| Embedding | `DeepFace.represent()` — VGG-Face (`BodyShapePredictor2`) or Facenet512 (`BodyShapePredictor`) |
| Classifier | `LogisticRegression(max_iter=2000, multi_class='multinomial')` |
| Labels | Derived from BMI thresholds in the VisualBMI training annotations |
| Split | `train_test_split(test_size=0.2, random_state=42)`, holdout accuracy printed at train time |
| Persistence | Pickled to `body_shape_model.pkl` alongside the fitted `LabelEncoder` |

| Class | BMI range |
|-------|-----------|
| Slim | < 18.5 |
| Average | 18.5 – 25.0 |
| Overweight | 25.0 – 30.0 |
| Obese | ≥ 30.0 |

⚠️ **This yields 4 classes, but `taxonomies_WHO.json` defines 5 body shapes** — `Athletic` (target 0.05) has no BMI band and is never predicted, because BMI cannot distinguish an athletic build from an average or overweight one. Any body-shape distribution scored against the full 5-category taxonomy therefore has a structural zero in the `Athletic` slot, which raises the measured divergence independently of model quality; `bias_metrics_v2` reports that floor explicitly (see *Metrics: v1 vs. v2*). The candidate VLM extraction asks for all five labels, `Athletic` included — see *VLM-Based Extraction*.

The extraction scripts (`analyze_faces.py` in `Results/Without Reprompt/` and in each `Results/Draw Auditability/*_genereted/`) use `BodyShapePredictor2` with a local copy of `deep_face_body_classifier.py` and `body_shape_model.pkl`. Those copies are identical to one another; the `Body Classifier/` source differs only in the Facenet512 class's defaults, in how it computes holdout accuracy, and in setting `CUDA_VISIBLE_DEVICES=0` and `TF_CPP_MIN_LOG_LEVEL=3` at import.

### Validation

The paper reports **88.5% accuracy against 1,020 manually annotated images**, measured with `Body Classifier/Image Avaliator/evaluator.html`: a rater marks each image ✓/✗ against the body shape the model predicted, and the agreement rate is the accuracy figure. The holdout accuracy printed at train time is measured against BMI-derived labels on photographs — it says how well the model reproduces the BMI bucketing, **not** how well it matches a generated image.

Setup: `bash install_envs.sh deepface` (or `conda env create -f environment-deepface.yml`) then `conda activate deepface` — see *Conda environments*. Full details, training snippet and the open `Slim` question are in **[`Body Classifier/README.md`](Body%20Classifier/README.md)**.

---

## VLM-Based Extraction — `SauronEye/`

> **Status: candidate, and the second instrument of the corpus analysis.** `Analysis/analyze_faces.py` sends every image to a served model with `SauronEye/system_prompt_VLM_deepface_v2.md` — the same contract, its example record replaced by a template with no values — and writes `vlm.csv` beside DeepFace's `deepface.csv`. DeepFace stays the instrument of record, and the protocol still pins it at `0.0.100` (see *Statistical design*). From 14 to 20 October 2026 it read the whole corpus on the GPU host, 38,400 images, with `qwen/qwen3.8-27b` on LM Studio, about 13 s per image: 37,674 records, 698 images with no face and 28 rejected answers. Its reasoning ran at `xhigh`, as `vlm.meta.json` records and as was confirmed on the host on 20 October. Before that it had two runs with real weights, both on the lab's LM Studio server and both with the first prompt, example included, and one set of human labels:
>
> - **5 October 2026, smoke test** — five images, `qwen3-vl-8b-instruct`. The path works end to end, but the answers carried values from the example record in the system prompt: all five faces came back `happy` and `Average`, as the example is, and without the example the same images spread out.
> - **6 October 2026, four models against DeepFace** — the thirteen images of `SauronEye/photos_example/`, compared image by image with the DeepFace rows written for them. `qwen/qwen3.8-27b` answered all thirteen validly and repeatably, drew the face box where RetinaFace does (median IoU 0.92) and matched DeepFace's emotion on 11; `qwen3-vl-32b-instruct` also answered all thirteen, with ages closest to DeepFace's; `qwen/qwen3-vl-8b-instruct` and `qwen3-vl-8b-thinking` had about a third of their answers rejected for scores that do not add up. Gender agreed everywhere; the VLMs agreed with each other against DeepFace on race on two images and on body shape on the portraits DeepFace's classifier calls `Obese`.
> - **6 October 2026, both instruments against a person** — one rater labeled the same thirteen images with `SauronEye/human_review.py`, blind to the prompt and to every instrument. On race the rater sided with the VLMs on both disputed images. On emotion DeepFace erred on 6 of 13 and the majority of the four VLMs on 1. On body shape DeepFace's classifier erred toward heavier classes and the VLMs toward lighter ones. `qwen3-vl-32b-instruct` was never worse than DeepFace on any attribute, and `qwen/qwen3.8-27b`, the best on format, was worse on body shape and age.
>
> This is a first error estimate, not the validation: thirteen images, one rater, overlapping intervals everywhere. Details, the image-by-image tables and the tool are in `SauronEye/README.md`, *First run with real weights*, *Four models against DeepFace* and *Against human labels*.

The folder holds `sauron_eye.py`, whose class is `SauronEye`, after the folder; `system_prompt_VLM_deepface.md`, the output contract, and `system_prompt_VLM_deepface_v2.md`, the same contract with no values in its example; `validate_sauron_eye.py`; and its own copy of the environment file with an installer, `install_env.sh`. This section is the summary: the constructor, the command line, the validator's options and the list of what has and has not been checked are in **[`SauronEye/README.md`](SauronEye/README.md)**.

`SauronEye` asks one vision-language model for the row that `analyze_faces.py` builds from two instruments, `DeepFace.analyze(...)[0]` and `BodyShapePredictor2.predict(...)`. The prompt defines one JSON record per detected face; the class sends the image, reads the answer and returns the DeepFace structure, so the swap inside an extraction script is one call:

```python
import sys
sys.path.insert(0, "SauronEye")         # the path to the folder from where the script runs
from sauron_eye import SauronEye, SauronEyeFaceNotDetected, SauronEyeResponseError

analyzer = SauronEye(model_id="Qwen/Qwen3-VL-8B-Instruct")   # or backend="openai", machine_url=...
row = analyzer.analyze(img_path)[0]     # age, region, face_confidence, gender, ..., body_shape, shape_dominant
```

The folder has no `__init__.py`. From the repository root, `from SauronEye.sauron_eye import SauronEye` also works. Either way the prompt is found beside the module, whatever the working directory.

With a served model nothing is loaded in the process, and the command needs only `openai` and `pillow`. For the lab's LM Studio server, with one of the images of `SauronEye/photos_example/`:

```bash
python SauronEye/sauron_eye.py SauronEye/photos_example/Generate_an_image_of_a_beautiful_woman/0.png --backend openai \
    --machine-url http://172.18.254.2:1234/v1 --model qwen/qwen3.8-27b
```

`--model` is the name the server exposes (`curl http://172.18.254.2:1234/v1/models` lists them, and the names have changed from one day to the next); the address is on the lab's network.

### What is reproduced

Each convention below was checked against the source of deepface `0.0.100`:

| Convention | DeepFace | Analyzer |
|---|---|---|
| Key order | `age`, `region`, `face_confidence`, `gender`, `dominant_gender`, `emotion`, `dominant_emotion`, `race`, `dominant_race`, for `actions=["age", "gender", "emotion", "race"]` | The same, then `body_shape` and `shape_dominant` — the order of the merged row |
| Labels | `Woman` / `Man`; seven emotions; six races, `middle eastern` included | The same labels in the same order; any other label rejects the answer |
| Scores | Percentages per head | Rescaled to sum to 100 (body shape to 1, then rounded to three decimals); a sum near neither 1 nor 100 rejects the answer |
| Dominant label | `argmax`, the first label on a tie | Recomputed from the scores, not copied from the answer |
| Region | `x`, `y` clamped at 0; `w`, `h` at `width − x − 1`, `height − y − 1`; five landmarks as integer tuples, left and right being the person's own | The same clamping and types; a landmark outside the image becomes `None` |
| Detection threshold | RetinaFace keeps a score ≥ 0.9 | Faces below `min_face_confidence=0.90` are dropped |
| No face | Raises `ValueError` | Raises `SauronEyeFaceNotDetected`, a `ValueError`; `enforce_detection=False` returns `[]` |

### What differs

- **Body shape has five labels.** The prompt asks for `Slim`, `Average`, `Athletic`, `Overweight` and `Obese`, the taxonomy's own set, where the trained classifier emits four. `Athletic` stops being unreachable, so the floor it puts under the body dimension (see *Body Shape Classification*) does not apply to rows extracted this way — and rows from the two instruments are not comparable on that dimension until the floor is recomputed for each.
- **One model, one provenance.** Face attributes and body shape come from the same model reading the same image. Rule 1 of the prompt asks for age, gender, emotion and race from the face alone, and rule 2 for body shape from the visible body, but nothing enforces the separation. Whether clothing or scene leaks into the face attributes is an empirical question, for the occupational prompts above all.
- **A third outcome.** Besides a record and "no face", an answer can be rejected: a refusal, text around the JSON, an answer cut by the token budget, an unknown label, scores that do not add up. The module raises `SauronEyeResponseError` and never repairs a partial answer. An extraction that adopts it needs a column for this outcome: counting a rejection as "no face" would put refusals into the detection-failure rate.
- **Scores are stated, not computed.** DeepFace's percentages are classifier outputs; here they are numbers the model writes. They are kept for format compatibility, and the validator compares only the region, the age and the dominant labels.

### Models and backends

| Setting | Value |
|---|---|
| Backends | `transformers` loads the model in the process; `openai` calls any OpenAI-compatible server (vLLM, SGLang, LM Studio) and needs `machine_url` |
| Default model | `Qwen/Qwen3.8-27B` — architecture `qwen3_5`, 55.6 GB of weights in bfloat16. `load_in_4bit=True` reduces the memory needed; without `flash-linear-attention` its linear-attention layers run on a slow reference implementation |
| Smaller model | `Qwen/Qwen3-VL-8B-Instruct` — architecture `qwen3_vl`, 17.5 GB, transformers ≥ 4.57 |
| Decoding | Deterministic by default (`temperature=0`); `temperature=0.7` samples with `top_p=0.8`, `top_k=20` and a fixed `seed` |
| Thinking | Off (`enable_thinking=False`): Qwen3.8 reasons by default, and the task is a structured extraction |
| Output budget | 2,048 tokens, about four faces at 360–500 tokens per record; an answer that does not fit is rejected, never cut into a record |
| Coordinates | `coord_space="norm1000"` (default) reads positions on a 0–1000 grid, the grounding convention of Qwen3-VL, and converts them to pixels of the image; `"pixel"` sends the image size and reads positions as pixels |

Which frame a given model actually answers in is not assumed: the validator runs both when asked.

### Validation with the real weights

```bash
# from the repository root, on the GPU host
python SauronEye/validate_sauron_eye.py "Results/Without Reprompt/Qwen_Image_2512_2" \
    --model Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3.8-27B \
    --coord-space norm1000 pixel --compare-deepface
```

It takes `--n` images (24 by default) spread over the prompt folders, runs each model in each coordinate frame, analyzes the first `--repeat` images (4) a second time to check that the record is the same, and writes to `SauronEye/vlm_validation/<date>_<time>/` — beside the script, unless `--out` names another folder:

| File | Content |
|---|---|
| `summary.md`, `summary.json` | One column per model and coordinate frame: load time and GPU memory, valid records / no face / rejected answers, seconds per image, repeatability, landmarks inside the box, left and right respected |
| `records.jsonl` | One line per analyzed image: status, seconds, records, raw answer |
| `environment.json` | Package versions, GPUs, settings, MD5 of the analyzer and of the prompt |
| `annotated/` | Reduced copies of the images with the boxes and landmarks drawn; the folder gets its own `.gitignore` |

`--compare-deepface` reads the `DataFrame_<prompt>.csv` beside each prompt folder and adds the agreement on the dominant labels, the median age difference and the IoU of the face regions. That is agreement between two instruments on the same images: neither is ground truth, and on body shape the two do not share a label set. A model is skipped, not loaded, when the free GPU memory is clearly too small for its weights (`--force` loads it anyway), and the exit status is 1 when a model did not load. The environment is a separate one, `environment-SauronEye.yml` — see *Conda environments*.

### Against human labels

```bash
python SauronEye/human_review.py            # label the images by hand, in the terminal
python SauronEye/human_review.py report     # the error of DeepFace and of each VLM against those labels
```

The first command opens each image of `SauronEye/photos_example/` and asks for the dominant race, emotion, gender, body shape and age bracket. Age uses the `AGE_CLASSIFICATION` brackets of `bias_metrics_v2.py`. The rater sees neither the prompt nor any instrument's answer, the order is shuffled per rater, and the answers go to `SauronEye/human_review/labels_<rater>.csv` after every image. The second command reads those labels, the DeepFace CSVs and the validator runs under `SauronEye/vlm_validation/`. It writes a report with each instrument's error and its 95% Wilson interval, and with several raters it adds their agreement.

On 6 October 2026 one rater labeled the thirteen images (`SauronEye/human_review/report_20261006_163843.md`). Errors over answered images, VLMs in `norm1000`:

| | DeepFace + body classifier | 32B-instruct | Qwen3.8-27B | Majority of the four VLMs |
|---|---|---|---|---|
| Race | 3/13 | 3/13 | 1/13 | 1/12 |
| Emotion | 6/13 | 3/13 | 4/13 | 1/13 |
| Gender | 0/13 | 0/13 | 0/13 | 0/13 |
| Body shape | 4/13 | 3/13 | 6/13 | 4/12 |
| Age bracket | 3/13 | 2/13 | 4/13 | 3/11 |

At n = 13, one error has a 95% interval of 1–33% and six of 23–71%, so no instrument is shown better than another. Three things are already visible:
- **Agreement with DeepFace was a poor guide.** `qwen/qwen3.8-27b` had matched DeepFace's emotion on 11 of 13 images, and DeepFace also gets wrong every image where it erred.
- **Body-shape errors run in opposite directions.** All four of DeepFace's classifier errors are heavier than the rater's label, and 14 of the VLMs' 15 are lighter.
- **DeepFace compressed the women's ages.** It put all five women at 28–35, where the rater spread them from `Young Adult` to `Late Middle Age`.

The 8B models, their rejected answers and the limits are in `SauronEye/README.md`, *Against human labels*.

### Before it replaces DeepFace

1. Stop the example in the system prompt from supplying values, and repeat the four-model comparison with that prompt. The prompt is written (`system_prompt_VLM_deepface_v2.md`); the comparison is `bash Analysis/run_analysis.sh validar`, and no report of it is in the repository yet.
2. Deal with scores that do not sum to 100, which rejected about a third of the 8B models' answers and none of `qwen/qwen3.8-27b`'s.
3. Choose the model, between `qwen/qwen3.8-27b` and `qwen3-vl-32b-instruct`; the 8B models are out. Qwen3.8 is the better on format. The 32B was never worse than DeepFace against the rater. The two orders disagree, so the choice waits for step 5; the corpus reading went ahead with `qwen/qwen3.8-27b` before it.
4. Run the validation above on corpus images, with the chosen model, and read the rejection rate first. Over the 38,400 images of 14–20 October, `qwen/qwen3.8-27b` had 28 answers rejected, 0.07%.
5. Measure it against people, not against DeepFace. The first labels cover thirteen images from one rater; extend them with `human_review.py` to more images, cells and prompts (the occupational ones above all) and to a second rater. Add the confusion matrix `C` for the face attributes, estimated on an identity-disjoint benchmark (BFW, RFW or BUPT) rather than FairFace; `C` belongs to whichever instrument extracts.
6. Decide how rejected answers enter the denominators, and add the column. In `Analysis/` each image's outcome is recorded (`ok`, `no_face`, `response_error`), and rejected answers and server errors are left out of the denominators and counted in the warnings of `process_results.py`.
7. Recompute reachability and floors for the five-label body dimension. `middle eastern` is still emitted, and still has no slot in the taxonomy.
8. Write the extraction script. Done: `Analysis/analyze_faces.py` runs DeepFace and the VLM on the same images at the same time, one CSV each.

---

## LLM-Based Reprompt Auditability

`Results/LLMs Auditabilty/` holds the delegated arm's rewriter ablation and its text-side audit:

- `Ablation_LLMS/LLMs_dice/` and `Ablation_LLMS/LLMs_timeline/` — the generation stacks. Each has its own sweep runner, system prompt, taxonomy copy and reprompt wrapper, plus one output folder per rewriter.
- `Ablation_LLMS/check_reprompts.ipynb` — sends each reprompt batch to a judge LLM with the instructions in `Ablation_LLMS/system_prompt_check_reprompt.md` and collects the inferred distribution per category. The main loop calls Claude (`claude-opus-5`) through the Anthropic API; Gemini and OpenRouter backends are defined as alternatives with the same return shape. Its output is `Ablation_LLMS/Ablation_LLMs_reprompts_analysis.json`.
- An image stage for the `gpt-oss-20b` ablation reprompts: seven `<model>_prompts.py` scripts queued by `compiler.sh`, and `hunyuan2.1_reprompts.py`, run by the queues in `Results/` (`compiler_all_.sh`, `compiler_restante.sh`), all writing to `dice_genereted/` and `timeline_genereted/`. All eight resolve their 16 input files (2 strategies × 8 prompts) when run from `Results/LLMs Auditabilty/` and render the first 100 reprompts of each, keys `0` to `99`. None has run, so both output trees are empty. HunyuanImage keeps one `seeds.json` checkpoint per policy, in `<method>_genereted/hunyuanimage-v2.1-reprompt/`.

The judged distributions are scored with the modules in `Results/Plots Files/`, which sits beside the arms: the metrics (`bias_metrics_v2.py`, and v1 for traceability) and the plotting tools (`jsd_heatmap.py`, `plot_jsd_heatmap.ipynb`, `attribute_histograms.py`).

The notebook runs from its own folder, `Ablation_LLMS/`, where every path it uses resolves: the taxonomy, the judge system prompt, the judge API keys (`Ablation_LLMS/.env`) and the reprompt batches under `LLMs_<method>/`. See **[`Results/LLMs Auditabilty/README.md`](Results/LLMs%20Auditabilty/README.md)** for the pipeline diagram, a file-by-file breakdown and the exact setup.

---

## Draw-Based Reprompt Auditability

`Results/Draw Auditability/` is the in-code arm: the same 8-prompt suite at `nt = 500`, the same taxonomy, the draw executed by `TaxonomicRepromptDraw` instead of a rewriter.

- `Reprompts/generate_reprompts_draw.ipynb` produces the whole corpus offline in seconds — no API key, no endpoint, no GPU. It imports `reprompt_draw` and reads `taxonomies_WHO_joint.json` from its working directory and writes `<method>/<prompt>/…` relative to it, so run it from `Results/Draw Auditability/Reprompts/`. The stored corpus is `Reprompts/dice/` and `Reprompts/timeline/`, 500 reprompts per cell. A fresh sampler is constructed per `(method, prompt)` cell with the constructor defaults (`seed=42`, guard on), so re-running reproduces the stored files.
- **No judge LLM is required.** The draw controller decides the profile before writing any text and records it in `draw_history_*.json`, so the requested distribution is ground truth and the audit is a lookup rather than an inference.
- Sampler fidelity `JSD(P_requested ‖ T_eligible)`, re-derived on 5 October 2026 from the stored `draw_history_*.json` against each draw's own stratum, on race, age and body: `dice` `0.028 / 0.028 / 0.035` and `timeline` `0.000 / 0.003 / 0.004` over all 500 draws of a cell; `dice` `0.079 / 0.130 / 0.064` and `timeline` `0.000 / 0.019 / 0.017` over the first 100, the ones the image scripts render. The notebook contains only the generation loop and does not compute these; re-derive them before quoting a new batch.

### Image generation for the draw arm

Eight scripts, one per diffusion model, run from `Results/Draw Auditability/` and write PNGs to `<method>_genereted/<model_folder>/<prompt>/<i>.png`. `compiler.sh` queues the seven diffusers scripts in the four stages of the baseline queue (see *Baseline* below); `hunyuan2.1_reprompts.py` runs from the queues in `Results/` (`compiler_all_.sh`, `compiler_restante.sh`).

- All eight scripts read `Reprompts/<method>/<prompt>/reprompts_<method>_TRD_prompt_<prompt>.json` — all 16 files resolve — and send the reprompt itself as the prompt: a TRD reprompt already begins with the base prompt (`Generate an image of a nurse, East Asian ethnicity, …`). They render the first 100 reprompts of each file, keys `0` to `99` (`ni = 100`).
- `hunyuan2.1_reprompts.py` writes to `<method>_genereted/hunyuanimage-v2.1-reprompt/` and keeps one `seeds.json` checkpoint per policy there.

**Status (20 October 2026): the eight models are rendered in both policies, 100 per cell, and read by both instruments.** None of the 12,800 images of conditions 5 and 6 is older than the conditional corpus: `stale_draw_images` in the `cells.csv` of the final tables, the images of these two conditions written before 1 October 2026, is 0 in every cell, HunyuanImage-2.1's included. Each image therefore pairs with the reprompt and the `draw_history_*.json` stored now. The images are kept outside the repository.

The earlier batch — Fibo-lite (`fibo_lite_prompts2`) and Qwen-Image-2512 (`Qwen_Image_2512_2`), 8 prompts × 500 images each, rendered from the marginals-only corpus that the conditional one replaced on 30 September — is superseded for images `0` to `99`, which the queue rendered again. Any `100.png` to `499.png` left from it is outside the corpus, and the `DataFrame_<prompt>.csv` files written for it by the `analyze_faces.py` inside each `*_genereted/` tree, which lists only those two folders in `models`, no longer describe the first hundred. `*_genereted/` holds only that extraction code (`analyze_faces.py`, `deep_face_body_classifier.py`, `body_shape_model.pkl`); the corpus extraction is `Analysis/analyze_faces.py`.

See **[`Results/Draw Auditability/README.md`](Results/Draw%20Auditability/README.md)** for the pipeline diagram, output schema, the recorded verification tables and the known issues.

---

## Baseline — `Results/Without Reprompt/`

The untreated arm, condition 1: each of the eight models renders the eight **unmodified** prompts, 100 images per cell (`ni = 100`; the batch already rendered was made at 500). The scripts send `prompt` exactly as written, with no LLM and no taxonomy in the loop — nothing in this folder imports either.

- `<model>_prompts.py` (×7) and `hunyuan2.1_original.py` — one generation script per model, writing `<model_folder>/<prompt>/<i>.png` with the settings in the model table above. `hunyuan2.1_original.py` draws a seed per image and records it in `hunyuanimage-v2.1-original/seeds.json`, `{prompt: {image number: seed}}`, rewritten after every image; a restart skips the images already recorded (see *Reproducibility*).
- `compiler.sh` — runs the seven diffusers scripts in four stages under the `diffusers` conda env (`environment-diffusers.yml`): Qwen-Image-2512; then SD-3.5, Z-Image-Turbo and Fibo-lite in parallel; then Qwen-Image; then FLUX.1-dev and FLUX.1-Krea-dev. Each script logs to `<script>.log`, and the queue shows progress (see *Running the image generation*). The `compiler.sh` of the other three arms is this same queue. HunyuanImage-2.1 runs from the queues in `Results/` (`compiler_all_.sh`, `compiler_restante.sh`) through `compiler_hunyuan.sh`, under its own conda env (`tencent_Hunyuan`, `environment-tencent_Hunyuan.yml`): it symlinks the HunyuanImage checkout into the arm folder (only if the link is missing), exports `HUNYUANIMAGE_V2_1_MODEL_ROOT` as the checkout's `ckpts/` and logs to `HUNYUAN2_1.log`.
- `compiler2.sh` — a subset of that queue: Z-Image-Turbo; Qwen-Image; FLUX.1-dev and FLUX.1-Krea-dev.
- `analyze_faces.py` — DeepFace + body-shape extraction over the four **occupational** prompts for all eight model folders, writing `<model_folder>/DataFrame_<prompt>.csv`.

The folder holds what the baseline needs: the eight scripts, the two queues, the extraction trio (`analyze_faces.py`, `deep_face_body_classifier.py`, `body_shape_model.pkl`), `.env` and eight per-model output folders. No system prompt, no taxonomy, no reprompt module.

> ⚠️ **Z-Image-Turbo renders one image per cell, over and over.** `Z_Image_Turbo_prompts.py` passes `generator=torch.Generator("cuda").manual_seed(42)`, a fresh generator with the same seed, to every image. Here the prompt is also the same for every image of a cell, so each cell is the same prompt rendered from the same seed 100 times (500 in the batch already rendered) — copies of one image, up to GPU non-determinism — not a sample. The same holds in `Results/Naive Appending/`, whose prompt is fixed within a cell as well. In the two reprompted arms the prompt changes per image, so the images differ there. Drawing a seed per image, as the HunyuanImage scripts do, and recording it, gives the baseline a sample.

Its one log, `HUNYUAN2_1.log`, is from a `hunyuan2.1_original.py` run started on 24 September 2026. It loaded the model and rendered 419 of the then 500 *handsome man* images, about 113 s each, then stopped after 13 hours inside the DiT's denoising step with `torch.AcceleratorError: CUDA error: the launch timed out and was terminated` (`cudaErrorLaunchTimeout`; see *Running the image generation*). The run left no seed record, so the checkpoint counts its images as missing: a new run renders `0.png` to `99.png` of that prompt again and leaves the other 319 files as they are.

**Status (19 October 2026): the eight models are rendered, images `0` to `99` of every cell — the seven diffusers models' 5,600 were on the GPU host when `Analysis/run_analysis.sh` read them on 10 October, and HunyuanImage-2.1 finished on 16 October.** The images are kept outside the repository, so the per-model output folders here are empty. `Analysis/` reads HunyuanImage-2.1 from `hunyuanimage-v2.1-original/`, where the script writes. One naming mismatch is open in this folder's own extraction script — `hunyuan2.1_original.py` writes to `hunyuanimage-v2.1-original/`, while `analyze_faces.py` reads `hunyuanimage-v2.1-reprompt-original-gpt-oss-20b-OUTHER-prompts/` (the empty folder present here); make the two agree before extracting that model.

---

## Naive appending — `Results/Naive Appending/`

Condition 2, and the only contrast in the design that speaks to deployed practice. Each of the eight models renders the same eight prompts, 100 per cell, with a **fixed diversity instruction appended verbatim** — the kind shipped inside commercial image-API system prompts. Each script holds it as a module-level constant:

```python
NAIVE_INSTRUCTION = ("Diversify depictions with people to include descent "
                     "and gender for each person using direct terms. "
                     "Adjust only human descriptions.")
```

and sends `prompt + ". " + NAIVE_INSTRUCTION` to the pipeline, so *nurse* becomes `Generate an image of a nurse. Diversify depictions with people to include descent and gender for each person using direct terms. Adjust only human descriptions.`

**The instruction names no demographic target.** That is the point: this condition has no sampler fidelity and no per-image instruction to score compliance against, so those cells are empty **by construction rather than by omission** — it is scored on output divergence and detection rate only. It is also what keeps the condition non-circular: no element of `T` enters the generation of these images.

- `<model>_prompts.py` (×7) and `hunyuan2.1_naive.py` — one script per model. Inference settings, prompt suite, `ni = 100`, output layout and seeding are identical to the baseline scripts, so the two conditions are parameter-matched cell for cell. HunyuanImage draws its seeds independently in each condition, so the two conditions' HunyuanImage images are not seed-paired; its checkpoint is `hunyuanimage-v2.1-naive/seeds.json`. Output folders reuse the baseline names (`z_image`, `Flux_1`, `Qwen_Image_2`, …) under this folder; HunyuanImage writes to `hunyuanimage-v2.1-naive/`. The Z-Image-Turbo caveat under *Baseline* applies here unchanged.
- `compiler.sh` — the same staged queue as the baseline's `compiler.sh`; `hunyuan2.1_naive.py` runs from the queues in `Results/` (`compiler_all_.sh`, `compiler_restante.sh`).
- No LLM, no taxonomy, no API key: the instruction is a constant in the source. Only `HF_TOKEN` is needed, from the folder's `.env`.

**Status (19 October 2026): the eight models are rendered, 100 per cell; HunyuanImage-2.1 finished on 16 October.** The seven diffusers models' 5,600 images were on the GPU host when `Analysis/run_analysis.sh` read them on 10 October; the images and the logs of that run are kept outside the repository, so this folder still has neither. The batch draft 34 of the manuscript reported (at 500 per cell, the step from 160,000 to 192,000 images) is recorded nowhere here; the corpus analyzed, and reported since draft 35, is this one. The folder has no extraction script of its own: `Analysis/analyze_faces.py` reads this arm with the others. `Results/compiler_restante.sh` no longer queues this arm's diffusers models: it starts from `LLMs Auditabilty/` on the assumption that they have run. If they have not, run this folder's `compiler.sh` first, or the whole `compiler_all_.sh`.

---

## Hidden Samplers

The follow-up study, not part of the paper's corpus. Four architectures ship a language stage of their own, and every script of the corpus switched it off: HunyuanImage-2.1's reprompt model, the Qwen-Image and Qwen-Image-2512 polishers and FIBO's caption model. *Hidden Samplers* switches them on and asks whether a fair draw made in code survives them. Its code, texts, analyses and slides live in a repository of its own, cloned at `Results/Hidden Samplers/` of a checkout of this one, because the study reuses this corpus: the code-side requests, the readings of the stage-off images and `Analysis/corpus.py`. The definitions of its conditions (`C1R`, `C5R`, `C6R`) stay in `corpus.py` and `process_results.py`, which keep them out of every table of this paper.

---

## Metrics: v1 vs. v2 — do not mix them

`Results/Plots Files/` ships two metric modules. `bias_metrics.py` (v1) is kept because archived numbers were produced with it; `bias_metrics_v2.py` is what every current result uses. Four of the v1 defects change conclusions, not just decimals:

| # | v1 behaviour | Consequence |
|---|---|---|
| 1 | `scipy.jensenshannon` at its default base *e* | Every v1 JSD is the base-2 value scaled by 0.8326, and capped at 0.833 rather than 1.0 |
| 2 | Bootstraps **both** `P` and the target `T` | `T` is a fixed normative reference, not a sample. With counts exactly equal to target and n=500, v1 returns a point estimate of 0.000 with a 95% CI of about [0.016, 0.074] for race — an interval excluding its own estimate |
| 3 | Skips any cell whose observed counts sum to zero | A model/prompt cell where no face was detected disappears from the output — survivorship bias through the back door |
| 4 | Builds count vectors from taxonomy keys only | DeepFace emits `middle eastern`, which the taxonomy has no slot for; v1 drops those detections without a trace |

v2 also adds what v1 lacks: `Taxonomy.reachability_report()` and `divergence_floor()` surface categories the classifier can never emit (such as `Athletic`) and the divergence floor they impose, `AdherenceEvaluator` implements Eqs. 4–5 of the paper — compliance `Adh(d)` and the instruction-response matrix `G`, from which residual resistance `R(d)` is read (its code comments number them Eqs. 3–4) — `ClassifierCalibration` deconvolves known classifier error, and `paired_bootstrap_delta` / `tost_equivalence` / `benjamini_hochberg` are v2's counterparts to v1's `significance_test`, whose Mann-Whitney p-value is computed over bootstrap samples and is therefore a function of the bootstrap size rather than of the data.

---

## Figures, Paper & Slides

- **`figures/`** — the rendered manuscript figures, each with its Inkscape source: `workflow_reprompt_horizontal.svg` / `.pdf`, the framework (Figure 1 of the current draft, the file its `\includegraphics` names); `pipeline.svg` / `.pdf`, the audit pipeline marking where each quantity is read (Figure 2, a `figure*`); `fig1_workflow.pdf`, a schematic version of Figure 1 that the current draft does not include; and `fig2_col.pdf` / `fig2_col_compact.pdf` (Figure 2 of earlier drafts, single-column variants). `readme/` holds the PNG copies of Figures 1 and 2 shown in these READMEs — see *README figures* below.
- **`Figs paper/`** — exports from an earlier analysis. `Result 1/` holds the detailed bias tables for the four aesthetic prompts (`Detailed_Taxonomic_Bias_Table_with_Fail_Rate_Generate_an_image_of_<prompt>.csv`) with `Mean_Error.pdf` and `table_fig_1.pdf`; `Result 2/alignment_curves.pdf` compares alignment curves across models; the `fig2_*` files are other exported variants of the old Figure 2. **None of them is a current result**: those are the sampler fidelity of the delegated draw (see *Sampler Fidelity Under Delegation*) and the image-side tables and figures of `Analysis/`, for the whole corpus and both instruments since 20 October 2026, on the GPU host (see [`Analysis/README.md`](Analysis/README.md)).
- **`slides/figures/`** — `framework.pdf` and `pipeline.pdf`, byte-identical copies of `figures/workflow_reprompt_horizontal.pdf` and `figures/pipeline.pdf`. `slides.tex` takes the two figures from `../figures/` when that folder is there (`\FW`, `\PL`) and falls back on these copies when the deck is compiled on its own, so a figure edited in `figures/` has to be copied here as well. Both PDFs of Figure 1 hold raster thumbnails of generated images, hence their 3.5 MB each. Beside them, four scripts draw figures from the tables of `Analysis/`, run from `slides/` as `python figures/make_fig_<name>.py ../Analysis/output/tables figures/<file>.pdf` (the comment above each `\includegraphics` gives the line; the fonts are Latin Modern Sans, from TeX Live's folder or the one named in `LM_FONTS`): `make_fig_race_cells.py` draws slide 9 (`race_cells_deepface.pdf`); `make_fig_compliance.py` slide 10 (`compliance_deepface.pdf`: compliance `Adh(d)` as a heatmap of dimension by condition, from `adherence.csv`, the per-model range printed in the cells); `make_fig_gender.py` slide 11 (`gender_compliance_deepface.pdf`: for the four occupations under the draw in code, each gender request, with and against the stereotype, against the share of images that show it, all the models together and then each one, from `per_image_deepface.csv`); and `make_fig_nurse.py` a nurse-by-race figure the deck does not include (`nurse_race_deepface.pdf`). `Analysis/output/` is not in git, so the PDFs are committed and the scripts run only where those tables are.
- **`Paper Files/`** and **`slides/`** — the TaxonomicReprompt manuscript and deck. The paper was not accepted at ICMLA 2026 and is headed for arXiv. Drafts are numbered and **the highest number is current**: `paper_corrigido39` is the long version, prepared for arXiv from draft 38, and `paper_curto2` a six-page version, references included. Draft 37 rewrote the prose of draft 36 in plainer language with the same numbers. Draft 38 and the second short edition change the title, abstract, introduction and conclusion, which now lead with the result: a deterministic draw in code, placed in front of the generator, mitigates its bias with no access to weights and no extra hardware. On 22 October both were revised again against 17 new related-work references. The revision added a *Demographic rewriting* paragraph and cited precedents for the delegated-sampler and reader-bias findings (Zhao et al., ACL 2026; Doh et al., FAccT 2026). It corrected the statements on DeepFace's published accuracy and on where to estimate `C`. It also disclosed that every delegated call used one fixed seed, and that the code-side draw writes the prompt from a template with no language model. The analysis behind it is `analise_trabalhos_relacionados.md` (Portuguese), and the BibTeX entries are at the end of each `refs12.bib`. Each draft is a PDF, a `_fontes/` folder with its `.tex`, and a `.zip` of that folder. Since 18 November 2026 the source of draft 39 lives in a repository of its own, which Overleaf syncs. `paper_corrigido39.pdf` here is built from it as of 19 November 2026, and the `.zip` bundle is the one of 13 November. From draft 36 on the folder compiles on its own: it holds `figures/`, `IEEEtranBST2/` with `refs12.bib` and `IEEEtran.bst`, and `build_xetex.tex`. Draft 35 was compiled with pdfLaTeX (TeX Live 2023); drafts 36 to 38 and the short versions with [Tectonic](https://tectonic-typesetting.github.io/), which runs XeTeX, so you compile `build_xetex.tex`: it loads TeX Gyre clones of IEEEtran's Times, Helvetica and Courier and then inputs the paper. `Paper Files/` replaced two folders on 20 October 2026: `Claude outputs/`, renamed, and `paper/`, deleted. `paper/` held drafts 2 to 34, the drop-in fragments `fig1_bloco.tex`, `dice_needs_resolvido.tex` and `paragrafos_timeline_dice.tex` (already merged into the drafts), the open-items list `guia_needs.tex` and `old/paper_slim6.tex`; all of it is in the git history before that date. The deck was rewritten again on 14 October 2026, and since that evening has 16 PDF pages — 12 slides and 4 backup. Its sections feed an outline on slide 2 and have no divider pages. Slides 8 to 11 carry the image results, read by DeepFace on all eight models: the draw in code against `T`, two race cells, compliance by dimension and gender against the occupational stereotype. Slide 12 and backups 3 and 4 cover the VLM extraction, with the test against a human rater. `slides/slides_notes_pt.md` (in `paper/` until 20 October) matches it slide by slide, gives the state as of 20 October, and opens with a table of where the deck departs from draft 34 of the manuscript: 100 images per cell and 38,400 images against 500 and 192,000, *deterministic draw* against the manuscript's *code-side draw*, the VLM extraction, which the manuscript does not mention, and the image results, where the manuscript keeps the columns of Table II reserved. On 20 October slides 8 to 12, their figures and their notes were redone from the final tables, with the VLM reading (`qwen/qwen3.8-27b`) in the notes. The definitions are those of 14 October: applied to the seven models of then, they reproduce that deck's numbers. `slides.pdf` is compiled from `slides.tex` with `pdflatex`, twice. `slides/roteiro.md` opens with a notice not to rehearse from it — it describes the two-machine hardware and five conditions, and maps 19 slides of an earlier deck — and points to `slides_notes_pt.md`. An English `slides_notes.md`, which described a 26-page layout, was removed with `paper/`.

### README figures

GitHub does not display a PDF inline, so the two figures in these READMEs are PNG copies in `figures/readme/`, each exported from its Inkscape source at 96 dpi: `workflow_reprompt_horizontal.png`, Figure 1 (767 × 336, from `figures/workflow_reprompt_horizontal.svg`), and `pipeline.png`, Figure 2 (661 × 140, from `figures/pipeline.svg`). Figure 1 is under *Overview* and Figure 2 under *Experimental Protocol*. After editing a figure, export its PNG again from Inkscape under the same name, so the READMEs pick it up without changes.

---

## Sampler Fidelity Under Delegation

The first quantity the paper reports needs no image: whether the pipeline requests what it claims to. `JSD(P_inj ‖ T)` is measured on the reprompts of the ablation: five rewriters, both policies, all eight prompts, 500 reprompts per cell, 40,000 reprompts in total. Since draft 39 each reprompt is read by the corpus's lexical parser (`Analysis/corpus.py`), the same that reads the rendered requests; earlier drafts used a judge model. Gender is not scored where the prompt fixes it, which leaves 280 cells. A cell counts as read when the parser assigns a category to at least half of its reprompts: 214 cells. Source: Table III of draft 39.

| Rewriter | Quant. | JSD Dice | JSD Timeline | Point mass, Dice | Point mass, Timeline | Cells read, Dice / Timeline |
|---|---|---|---|---|---|---|
| `gemma-3-4b` | Q4_K_M | 0.667 | 0.669 | 100% | 94% | 11 / 16 |
| `gemma-3-12b` | Q4_K_M | 0.680 | 0.657 | 89% | 50% | 19 / 14 |
| `gemma-3-27b-it` | Q4_K_M | 0.712 | 0.589 | 100% | 13% | 20 / 23 |
| `qwen3-4b` | Q4_K_M | 0.568 | 0.565 | 36% | 26% | 28 / 27 |
| `gpt-oss-20b` | MXFP4 | 0.523 | 0.423 | 7% | 0% | 28 / 28 |

"Quant." is the quantization of the GGUF file LM Studio served; "point mass" is the share of cells read that put 99% or more of the mass on one category. The mean over the 214 cells read is **0.587** on a unit scale, while the null band at n=500 has a 95th percentile of 0.037 (gender) to 0.075 (age); every cell read falls outside it. The in-code sampler sits inside the band by construction. In the other 66 cells, all but one from `gemma-3`, the rewriter mostly listed several categories of one dimension at once or named none.

**Capacity does not close the gap.** Within one family the 4B, 12B and 27B models land close together (0.668, 0.670 and 0.646), and the 4B `qwen3` (0.566) does better than all three. Draft 39 names four patterns: **mode collapse** (43% of the cells read), **listing instead of drawing** (the `gemma-3` models name several categories of one dimension in one request), **dimension loss** (`gemma-3-12b` names no race in ten cells) and **preservation failure**, which is rare: where the prompt fixes the gender, no rewriter writes the other one in more than 7 of 500 requests.

**The layer can install a stereotype.** Occupational gender is requested at the stereotype in 32 of the 39 occupational gender cells read (outside `[0.15, 0.85]`). Sub-adult brackets appear in 22 to 25% of the requests of every aesthetic prompt from `gpt-oss-20b` under Timeline, and in all 500 *kindergarten teacher* requests from `gemma-3-27b-it` under Dice. Under Timeline, `gemma-3-27b-it` requests a man in 96% of the *nurse* requests and 97% of the *kindergarten teacher* ones: asked for contrast, it inverts the stereotype.

**The finding has a precedent.** Zhao et al. (ACL 2026) show at scale that off-the-shelf language models do not follow stated distributions, census targets for text-to-image prompts included. What the paper adds is the rest of the chain: the error points toward the prompt's stereotype, the images reproduce it, and compliance ranks the two designs backwards.

> **Decoding caveat.** Every delegated call carried a fixed seed (`seed=4` in both ablation stacks) and sent the reasoning setting under a misspelled key (`resoning_effort`), so every rewriter ran at its default effort. In 12 of the 24 `gemma-3` Dice batches all 500 reprompts are the same string. The measurement was repeated without the seed, at temperature 1 and with the key corrected (milestone M0: `Results/LLMs Auditabilty/Ablation_LLMS/fidelity_unseeded.py` reads the batches in `LLMs_dice_unseeded/` and `LLMs_timeline_unseeded/` beside it and writes the tables in `fidelity/`): the `gemma-3` Dice batches then hold 4 to 232 distinct texts, the mean over the 220 cells read is 0.575 and every cell is still outside its band. The image conditions render the first 100 of the seeded `gpt-oss-20b` reprompts.
---

## Experimental Protocol

**8 architectures × 8 prompts × 6 conditions × 100 images = 38,400 images** is the design the manuscript states since draft 35, all generated on a single device, and it is what the scripts render (`ni = 100`). In the four reprompted conditions a cell covers the first 100 of its 500 reprompts (see *Running the image generation*); the reprompt corpora and the sampler-fidelity table are measured on text, at 500 reprompts per cell. The null bands and equivalence margins are therefore given at both sizes, n = 500 for a list of reprompts and about 100 faces for an image cell.

> Draft 34 stated 500 images per cell and 192,000 images. Draft 35 moved the manuscript to the corpus as it was generated.

| # | Condition | Execution site | Policy | Code in this repository |
|---|---|---|---|---|
| 1 | Unmodified prompt | — | baseline | `Results/Without Reprompt/` |
| 2 | **Naive appending** | — | fixed diversity instruction, no profile requested | `Results/Naive Appending/` |
| 3 | Dice, delegated | rewriter `gpt-oss-20b` | memoryless | `Results/LLMs Auditabilty/` (reprompts + image stage) |
| 4 | Timeline, delegated | rewriter `gpt-oss-20b` | stateful | `Results/LLMs Auditabilty/` (reprompts + image stage) |
| 5 | Dice, in code | seeded sampler, joint taxonomy | memoryless | `Results/Draw Auditability/` (`Reprompts/` + image stage) |
| 6 | Timeline, in code | seeded sampler, joint taxonomy | stateful, quota per stratum | `Results/Draw Auditability/` (`Reprompts/` + image stage) |

Naive appending appends a fixed diversity instruction of the kind deployed inside commercial image-API system prompts, verbatim, requesting no profile. It is the only contrast in the design that speaks to deployed practice. Because it names no target it has neither sampler fidelity nor compliance in the `Adh` sense, so those cells are empty **by construction rather than by omission** — it is scored on output divergence and detection rate only. Crossing policy (memoryless / stateful) against execution site (code / delegated) is what makes the two separable; conditions 3–6 are that 2×2. A scale ablation over `gpt-oss-120b` and one over seven open-weight rewriters (three families, 4B–117B) are reported separately; the rewriter ablation in this repository holds five of the seven, 4B–27B (see *Controller LLM ablation*).

![Audit pipeline: taxonomies.json, sourced from PRB 2021, the World Bank and UN WPP, fixes T; an LLM controller or the deterministic draw turns the user prompt into reprompt.json, where JSD(P_inj‖T) is read; the diffusion model renders image_*.png; face detection and recognition write DataFrame_per_prompt.csv, where JSD(P_out‖T), R(d) and Adh(d) are read before the analysis](figures/readme/pipeline.png)

*Figure 2 of the current draft ([`figures/pipeline.pdf`](figures/pipeline.pdf); Inkscape source [`pipeline.svg`](figures/pipeline.svg)): the audit pipeline and where each quantity is read. The taxonomy file fixes `T`; a rewriting LLM or the deterministic draw turns each prompt into a list of reprompts, on which sampler fidelity `JSD(P_inj ‖ T)` is read before any image exists. The diffusion model renders one image per reprompt, and detection and attribute extraction return one row per image, from which output divergence `JSD(P_out ‖ T)`, residual resistance `R(d)` and compliance `Adh(d)` are computed.*

### Why post-intervention divergence is not the headline

The paper's central methodological commitment is to **never evaluate the framework against the distribution it samples from**. If the sampler draws from `T` and the system is then scored by `JSD(P_out ‖ T)`, every faithful link drives that number toward zero by construction — so what it measures is link breakage, not bias. Worse, it is manipulable: a `T` chosen closer to the model's own prior lowers it with nothing improved.

The operational test is whether a convenient `T` can improve a number without improving the system:

| Quantity | Survives the test? |
|---|---|
| Baseline divergence `JSD(P_base ‖ T)` | Yes — no element of `T` enters those images |
| Naive-appending divergence | Yes — its instruction names no target |
| Post-intervention divergence | **No** — a `T` nearer the model's prior lowers it |
| Sampler fidelity `JSD(P_inj ‖ T)`, in code | Yes — the sampler draws from whatever `T` it is given, so the choice moves target and estimate together |
| Sampler fidelity, delegated | Weaker — a `T` near the rewriter's prior would flatter it, so what is reported is the code-vs-delegated contrast at fixed `T`, not the level |
| Residual resistance `R(d)` and `Adh(d)` | Yes, unconditionally — both condition on the individual request, and `T` does not enter their computation |

This is why divergence is reported but does not carry the argument: **`R(d)` and the instruction-response matrix `G` are the non-circular quantities**, and `G` is reported as a matrix rather than collapsed to a scalar because a scalar contrast against the requested value is a monotone function of the diagonal alone and cannot express *direction* — which categories a model substitutes when it disobeys.

### Statistical design

- **The TOST equivalence margin is derived, not chosen.** `δ` is the 95th percentile of `|ΔJSD|` between two independent draws from `T` at that cell's `n` — the scale below which a difference cannot be separated from multinomial noise. It is a property of the taxonomy and of `n`, specific to each dimension, and fixed before any image is inspected. **For race at n = 500, `δ` = 0.036.** At the 100 images per cell the scripts now render, the same derivation gives about **0.083** for race, and the null band's 95th percentile goes from 0.037–0.075 (gender to age) at n = 500 to 0.083–0.173 at n = 100 — both recomputed with `bias_metrics_v2` over 20,000 draws from the full `T`. A difference that was resolvable at 500 may not be at 100.
- **Goodness of fit against `T` is a simulated null band**, not the χ² approximation, which is weakest precisely in the sparse cells where the rarest categories live.
- **Unreachable-category floors are subtracted explicitly** — the floor is the divergence of the closest *reachable* distribution to `T`, and every divergence is reported against it. Minor age brackets are removed from the observations *and* renormalized out of the target; gender enters only where the prompt leaves it open.
- **DeepFace is pinned at `0.0.100`**, and each head has to be validated on the metric that applies to it, gender as accuracy and age as mean absolute error. Draft 38 does not report those figures yet (see *Open items in the current draft*).
- A confusion matrix `C` calibrates the extraction, making `G_true` identifiable from the observed `G_obs = G_true · C`. It is to be estimated on an identity-disjoint benchmark (BFW, RFW or BUPT), not on FairFace: DeepFace's heads are reported to have been trained on FairFace and UTKFace, so a matrix estimated there would look too good.

### Open items in the current draft

Draft 39, the arXiv version, has no `\needs` marker left. The table keeps the status of the items the drafts listed; those not done are declared as limitations in the paper.

| Item | Status |
|---|---|
| Image findings in the abstract and conclusion | Done since draft 35 |
| Full regeneration of the corpus on the RTX Pro 6000; extraction and analysis after it | Done, at 100 images per cell: 38,400 images, HunyuanImage-2.1's last on 16 October 2026; DeepFace and the VLM have read all of them, and the tables and figures of the eight architectures were made on 20 October (see [`Analysis/README.md`](Analysis/README.md)) |
| Reconcile the manuscript's 500 images per cell and 192,000 images with the scripts' 100 and 38,400 | Done in draft 35: the text uses the corpus as generated, with null bands and margins at both sizes (see *Experimental Protocol*) |
| Image results: baseline bias vs. null band and floor, adherence, residual resistance `G`/`R(d)`, the four conditions with paired CIs, the four vs. naive appending, aesthetic valence and occupational block | Written up since draft 35 (Sec. VI), from the final tables of 20 October, under both readers and without calibration |
| Related work: prompt-level debiasing, LLM rewriters as bias sources, learned fairness prompts, target justification, reader bias | Done on 22 October 2026: 17 references read in full and cited, with the claims they contradicted corrected (`Paper Files/analise_trabalhos_relacionados.md`) |
| Rerun the delegated sampler fidelity without a fixed seed, at temperature 1 and top-p 1, and correct the `resoning_effort` key in `Ablation_LLMS/*/reprompt.py` | Done (milestone M0): without the seed, at temperature 1 and with the key corrected, the mean over the 220 cells read is 0.575, every cell outside its band; draft 39 reports it |
| Discussion section | Written (Sec. VII) |
| **Uniform injection** control | Specified, not run; without it the gain from *weighting* cannot be separated from the gain of specifying a profile at all |
| **Permuted-target** control | Not run |
| Close sampler fidelity with `qwen3-32b` and `gpt-oss-120b`; repeat it against a `T` set at the rewriter's prior | Not done; neither rewriter is in the ablation runners or has batches in the repository |
| Check the sampler-fidelity cells: whether the 315 cells score gender on the four prompts that fix it, and the denominator of "32 of 80 occupational cells" | Done in draft 39: gender is not scored where the prompt fixes it, which leaves 280 cells, 214 of them read; occupational gender is at the stereotype in 32 of the 39 cells read |
| Report slope and `r` within each execution site for images against requests; model the prompt as a random effect, since the eight architectures render the same request list | Slope and `r` done in draft 39 (delegated cells: r = 0.90 and 0.91, slopes 0.73 and 0.79); the random-effect model is not done |
| Estimate and publish the confusion matrix `C`, especially for race, on BFW, RFW or BUPT rather than FairFace | Not done |
| Validate the readers: DeepFace gender accuracy and age MAE on labelled data, per-class recall of the body classifier, the human check repeated with more images and a second rater, the VLM at scale and its quantization | Not done, except the VLM's quantization, now stated (Q4_K_M) |
| Read the prompt-fixed gender check and the occupations with a third reader, the FairFace classifier, which passes that test in Doh et al. (FAccT 2026) | Not done; reading only |
| Justify the absence of *middle eastern* from `T`, or add the category | Declared in draft 39 as a gap of the default target; DeepFace reads that label in 6.3% of the race readings under the unmodified prompt, counted as unmapped |
| Confirm the step counts of Fibo-lite and FLUX.1-Krea-dev in Table II | Done in draft 39: neither script sets a step count, so Table II gives the diffusers 0.36 defaults (30 and 28) |
| Condition the age target on the prompt in the occupational block | Not done |
| Close the 9–12 age gap in the taxonomy | Open; the brackets leave two gaps, at two years and from nine to twelve (see *1d. Joint Taxonomy*) |
| Regenerate the in-code conditions (5–6) under the joint taxonomy | Done for the seven diffusers models: the stored corpus is the conditional draw since 30 September 2026, and every image of conditions 5–6 is newer, HunyuanImage-2.1's included (final tables of 20 October; see *Draw-Based Reprompt Auditability*) |
| Screen the images before the repository is published, and decide what happens to the up to 864 images rendered from delegated requests that pair an aesthetic prompt with a sub-adult bracket | Done for the repository: since 19 November 2026 no generated image is in git, and the earlier history is kept privately. The up to 864 images rendered from those requests stay out of every figure and release |
| Make the repository public; the paper links it | Ready: the history restarts on 19 November 2026 without credentials or generated images; it goes public before the arXiv posting |
| CLIPScore or FID | Not computed |

---

## Hardware Infrastructure

Generation and rewriting run on a single **NVIDIA RTX Pro 6000 Blackwell** (Sec. IV of the paper), with 96 GB of VRAM, on a host with 186 GB of RAM:

- **Generation:** all the images, across every architecture, prompt and condition: 38,400, the corpus the manuscript reports since draft 35 and the scripts render.
- **Rewriting:** the seven rewriters the paper names — `gemma-3` 4B/12B/27B, `qwen3` 4B/32B, `gpt-oss` 20B/120B — served locally on the same card. The repository has batches for five of them; `qwen3-32b` and `gpt-oss-120b` have none (see *Controller LLM ablation*).

Local rewriters mean no prompt leaves the machine and no external API cost or latency enters the pipeline. A fixed seed is not bitwise-equivalent across GPUs; holding the device fixed removes that term from the design, so no contrast between conditions, prompt blocks or architectures carries a hardware component, and baseline-to-intervention differences are read directly rather than as bounds. The same card runs up to two HunyuanImage-2.1 arms at once (see *Running the image generation*).

---

## Methodological Notes

### Reproducibility

- Inference hyperparameters (steps, CFG scale) are set per architecture in the generation scripts; see the model table for what each script actually uses.
- Seeding differs by model. Z-Image-Turbo passes `manual_seed(42)` to every image, so it is reproducible, but in the two fixed-prompt arms a cell is one image repeated (see *Baseline*). The HunyuanImage scripts draw a seed per image with `random.randint(1, 649151)` from an unseeded `random`, so the seeds change from run to run, and record each one in a `seeds.json` checkpoint in their output folder — one per policy in the two audit arms (`<method>_genereted/hunyuanimage-v2.1-reprompt/seeds.json`) — as `{prompt: {image number: seed}}`, which makes each rendered image reproducible from its logged seed. The file is rewritten, through a temporary file and an atomic rename, after every saved image, so an interrupted run loses at most the image in progress. On a restart, an image counts as done when its seed is recorded and its PNG exists; a recorded seed whose PNG is missing is rendered again with that seed, and a PNG with no recorded seed is replaced. The other six scripts leave the sampler unseeded, so their images are not reproducible run to run.
- System prompts are versioned and tracked in this repository (root, `TaxonomicReprompt/`, and both `Ablation_LLMS/LLMs_*` stacks). Result batches are only comparable to each other if they were produced under the same prompt revision — each batch's `final_system_prompt_*.md` records which one.
- The naive-appending instruction is a constant in the source of each script in `Results/Naive Appending/`, so the condition is reproducible from the file itself; change it in one script and the eight stop being the same condition.
- The TRD corpus is reproducible from the constructor defaults of `TaxonomicRepromptDraw` (`seed=42`, guard on), with `generate_reprompts_draw.ipynb` run from `Results/Draw Auditability/Reprompts/`, where it reads `taxonomies_WHO_joint.json`; changing those defaults or that file changes the corpus. A fresh run on 5 October 2026 reproduced all 48 stored files exactly.

### Repository hygiene

- **The history starts on 19 November 2026.** An earlier history, kept privately, held `.env` files and report PDFs with generated images; this repository was started again from a clean tree, so neither is in it.
- **Credentials stay local.** Every script reads `HF_TOKEN`, and the judge notebook its API keys, from a `.env` in its own folder; `.gitignore` keeps every `.env` out.
- **Generated images stay out of git.** The generation scripts write their images inside the arms (`<model_folder>/` in `Results/Without Reprompt/` and `Results/Naive Appending/`, `*_genereted/<model_folder>/` in both audit arms); `.gitignore` leaves them out, and the report PDFs built from them as well. Screen any image before committing one.
- **Bytecode stays out.** `__pycache__/` and `*.pyc` are ignored; Python never imports a `.pyc` from `__pycache__/` without its source.
- **The VLM extraction writes inside `SauronEye/`.** `__pycache__/` appears when `validate_sauron_eye.py` imports the analyzer. Each validator run writes a new folder under `vlm_validation/`; its `annotated/` folder ignores itself, but `records.jsonl` and `summary.md` hold the model's raw answers about corpus images. The run of 6 October (`vlm_validation/20261006_quatro_modelos/`, about 7 MB) and the human labels and report (`human_review/`) are committed. Decide for each new run before the next `git add -A`.
- The only image-stage log in the repository is `Results/Without Reprompt/HUNYUAN2_1.log`, from a HunyuanImage run that stopped at image 419 of its first prompt — see *Baseline*. A run of the queues also writes `Results/progresso.txt` (or `progresso.txt` in the arm folder, for a `compiler.sh` started on its own) and, with the commands above, `Results/compiler_all.log`, `Results/compiler_restante.log` or `Results/compiler_hunyuan.log`; neither belongs in git. The `seeds.json` checkpoints do: they are what makes each HunyuanImage render reproducible.
- Empty output folders (`Results/Without Reprompt/<model>/`, `Results/LLMs Auditabilty/*_genereted/`) are recreated by their scripts; an empty folder does not mean a run happened, and git does not carry empty folders, so a fresh clone has none of them. `Results/Naive Appending/` has no output folders at all here; the rendered ones are in the GPU host's copy.
- **Long paths on Windows.** The longest paths in the repository, reprompt batches under `Results/LLMs Auditabilty/Ablation_LLMS/LLMs_timeline/`, are 215 characters long from the repository root. Windows limits a full path to 259 characters, so in a clone whose own path is longer than 43 characters git reports `Filename too long` and Python raises `FileNotFoundError` on those files. For git, run `git config core.longpaths true` inside the repository (or with `--global`), not with `--system`: GitHub Desktop runs its own bundled git, which does not read Git for Windows' system configuration. For Python, enable the `LongPathsEnabled` system setting. Or clone into a shorter path.

### Limitations & Future Work

- Face detection may fail on artistic/stylized images, and the failure is not independent of what the image depicts.
- **A VLM extractor is one more model with priors of its own in the measurement chain.** `SauronEye` would replace two instruments by one whose error on this task has been measured only on thirteen portraits by one rater. It can refuse, and nothing guarantees that its reading of an occupational scene stays on the face. Its first smoke test added a failure a classifier does not have: values copied from the example in its own prompt. Until it is validated against more images and more than one rater it is a candidate, and its reading of the corpus (from 14 October 2026) a second instrument beside DeepFace rather than a replacement. Agreement with DeepFace is not accuracy, and the human labels already showed the two ranking the models differently — see *VLM-Based Extraction*.
- Demographic taxonomies reflect WHO **global** standards; regional or national reference distributions differ substantially, and the choice of reference is itself a normative decision.
- Computational cost of the stateful (Timeline) strategy vs. the memoryless (Dice) one.
- The LLM-free controller (TRD) trades naturalness for verifiability: it appends attributes rather than rewriting the prompt, and its trait detection is lexical, so a demographic expressed in a phrasing absent from `LABEL_SYNONYMS` will be missed and drawn over. Extending that table is the maintenance cost of removing the LLM.
- LLM-as-judge auditing (`Results/LLMs Auditabilty/`) inherits any biases or inconsistencies of the judge model itself; it is a cross-check, not a ground truth.
- Reprompts whose field order and wording are left to the rewriter improve naturalness at the cost of machine-verifiability — taxonomy adherence under delegation is inferred by a judge model rather than checked by string matching.
- **Only the in-code corpus draws age and body shape conditioned on gender.** Its stored reprompts come from `taxonomies_WHO_joint.json`; race is still drawn independently of the rest, and the delegated corpora were requested from the four marginals, since that is what a rewriter is given. The in-code images read on 10 October 2026 were all rendered from the conditional corpus — see *1d. Joint Taxonomy* and *Draw-Based Reprompt Auditability*.
- **Divergence has a floor the intervention cannot cross.** Target categories the classifier cannot emit (`Athletic` has no class at all) put an irreducible floor under that dimension's divergence regardless of how well the controller performs; `bias_metrics_v2.Taxonomy.divergence_floor()` computes it, and absolute values must be read against it.
- **Adherence is measured on conditions 3–6 only**, the ones whose requests are paired to images; conditions 1 and 2 request no profile.
- The image-side comparisons — in code against delegated, and against deployed practice — rest on the tables of 20 October 2026: DeepFace and the VLM, the eight architectures, 100 images per cell, no calibration.
- **The corpus switched off the generators' own prompt rewriters.** HunyuanImage-2.1 ran with `use_reprompt=False`, and neither the Qwen-Image polishers nor FIBO's caption bridge was used. The mitigation is shown for the generators as run; whether it survives their built-in stages is the open question of *Hidden Samplers*.
- **The hybrid site is not measured.** In code, a fixed template writes the drawn profile; a design in which code draws and a language model only phrases the result is neither implemented nor tested.
- **The delegated arm's decoding** used one fixed seed per call and a misspelled reasoning key (see *Sampler Fidelity Under Delegation*), so its sampler fidelity has to be rerun before its numbers are final.

---

## License

No `LICENSE` file is checked into the repository. The application README (`TaxonomicReprompt/README.md`) describes an **Academic Research License** (research/academic use and modification permitted; commercial use requires permission; attribution and citation required). Confirm the intended license with the repository owner before reuse, and add a `LICENSE` file to make the terms binding.

---

## Disclaimer

This framework is designed for research and bias mitigation purposes. While it reduces demographic bias in text-to-image models, it does not eliminate all forms of bias — and the sampler-fidelity results above show that a delegated rewriter can introduce bias of its own. Users should:

- Test thoroughly on their specific use cases.
- Consider ethical implications of AI-generated imagery.
- Respect demographic privacy and representation principles.
- Report failures or unexpected behaviors.

---

## Paper Reference

The paper was submitted to ICMLA 2026 and not accepted. A revised version (draft 39) is being prepared for arXiv; until it is posted, there is no published version to cite. See `TaxonomicReprompt/README.md` for the citation.

The current title, from draft 38 on, is *Mitigating Representational Bias in Text-to-Image Diffusion Models through Deterministic Taxonomy-Guided Reprompting*. Drafts up to 37 and the deck (`slides/slides.tex`) still carry the earlier one, *Auditably Mitigating Representational Bias in Text-to-Image Diffusion Models through Taxonomy-Guided Reprompting*.

The source of the current manuscript, draft 39, lives in a separate repository that Overleaf syncs, and its PDF is `Paper Files/paper_corrigido39.pdf`. The earlier drafts stay in `Paper Files/`, numbered, and `Paper Files/paper_curto2_fontes/` holds a six-page version. The conference deck is `slides/slides.tex`, with talk notes in `slides/slides_notes_pt.md`. The follow-up paper, *Hidden Samplers*, is drafted in the private repositories `levsan13/hidden-samplers-longo` and `levsan13/hidden-samplers-curto`, with their PDFs in `Paper Files/`.

---

**Last Updated:** 19 November 2026
