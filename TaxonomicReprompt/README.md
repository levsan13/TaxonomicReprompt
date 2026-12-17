# 🎨 TaxonomicReprompt Platform

**Mitigating Representational Bias in Text-to-Image Diffusion Models through Deterministic Taxonomy-Guided Reprompting**

[![arXiv](https://img.shields.io/badge/arXiv-2612.25664-b31b1b.svg)](https://arxiv.org/abs/2612.25664)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25335947.svg)](https://doi.org/10.5281/zenodo.25335947)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/License-PolyForm%20Noncommercial-blue.svg)](../LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-brightgreen.svg)](https://www.python.org/)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Reprompt Controllers](#reprompt-controllers)
- [Quick Start](#quick-start)
- [System Requirements](#system-requirements)
- [Configuration](#configuration)
- [Usage Guide](#usage-guide)
- [Architecture](#architecture)
- [API Reference](#api-reference)
- [Paper Reference](#paper-reference)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## 🌟 Overview

The **TaxonomicReprompt** platform mitigates demographic bias in text-to-image diffusion models at the input. It is a prompt-enhancement layer: it keeps what the user's prompt specifies and fills the traits the prompt leaves open with a deterministic, seeded draw from a statistical taxonomy, so the model never falls back on its own priors for them. The draw is plain Python, so the layer needs no access to the weights, no retraining and no hardware beyond the generator's own.

On the paper's corpus (38,400 images from the eight models below, read by two independent instruments) the draw in code brings race from 0.60 to 0.15 in Jensen–Shannon distance to the target, and moves every race cell closer to it than the unmodified prompt. The same draw delegated to a language model is 0.585 from its target before any image is generated, which is why the platform keeps both controllers and recommends the one that draws in code.

### The Problem
Text-to-image diffusion models often exhibit demographic bias, generating images that underrepresent certain populations or perpetuate harmful stereotypes. This occurs because:
- Training data is biased and non-representative
- Models amplify patterns from the data they were trained on
- Prompts themselves may lack demographic diversity specification

### Our Solution
TaxonomicReprompt mitigates bias by:
1. **Using WHO demographic taxonomies** to define demographic categories systematically
2. **Augmenting prompts** with explicit demographic diversity guidance
3. **Filling the unspecified attributes** with a deterministic, seeded draw in code
   (`TaxonomicRepromptDraw`, the recommended controller), so the choice is never left to the
   diffusion model's priors; an LLM controller (`TaxonomicReprompt`) does the same draw by
   delegation and is kept for comparison
4. **Providing two strategies** (Timeline, Dice); in code they reach the same distribution,
   and the paper finds no measurable difference between them on the images

![TaxonomicReprompt: the user prompt is checked for which dimensions it specifies; the unspecified ones are filled by the Dice or the Timeline method, each executed by a deterministic draw or by an LLM, and the specified ones are preserved on the way to the diffusion model](../figures/readme/workflow_reprompt_horizontal.png)

*Figure 1 of the manuscript ([`figures/workflow_reprompt_horizontal.pdf`](../figures/workflow_reprompt_horizontal.pdf)). The dimensions the prompt already specifies are preserved; the open ones are filled by the Dice or Timeline method, executed either by `TaxonomicRepromptDraw` (the deterministic draw, whose profile a fixed template appends to the prompt) or by `TaxonomicReprompt` (the LLM approach), and the resulting reprompt goes to the diffusion model.*

### Key Innovation
Rather than retraining models (expensive) or modifying model weights (invasive), TaxonomicReprompt:
- ✅ Mitigates the bias at the input, with a deterministic draw that needs **no LLM, no GPU and no backend**
- ✅ Works with any diffusion model (model-agnostic): it only changes the prompt
- ✅ Requires no fine-tuning or retraining, and no extra hardware
- ✅ Keeps the target in an editable file that anyone can read, contest or replace
- ✅ Is reproducible bit for bit from its seed

Drawing demographic attributes in code has precedents (Fair Diffusion, VersusDebias, DebiasPI,
Nizam & Davis). What the paper adds is the test of where the draw runs, the joint target with
sourced conditionals, and an evaluation that cannot grade itself; see the root README.

---

## ✨ Features

### Multi-Model Support
- **FLUX.1-dev** and **FLUX.1-Krea-dev** (Black Forest Labs)
- **Stable Diffusion 3.5 Large** (Stability AI)
- **HunyuanImage-2.1** (Tencent)
- **Z-Image-Turbo** (Tongyi-MAI)
- **Fibo-lite** (BriaAI)
- **Qwen-Image** and **Qwen-Image-2512** (Alibaba)

### Advanced Capabilities
- **Interactive Web Interface** powered by Gradio
- **Side-by-side Comparison** of original vs. augmented images
- **Two Reprompt Controllers**:
  - **TaxonomicReprompt (TR)** — an LLM reads the taxonomy and rewrites the prompt
  - **TaxonomicRepromptDraw (TRD)** — a seeded weighted sampler draws the attributes offline, no LLM involved
- **Augmentation Strategies** (available in both controllers):
  - **Timeline**: Stateful — keeps the session distribution on target and avoids repeating combinations
  - **Dice**: Memoryless — each prompt is an independent weighted draw
- **VRAM Management**: Automatic cleanup when switching models
- **Flexible Backend Support**:
  - OpenAI API
  - LM Studio (local)
  - Any OpenAI-compatible endpoint
- **Parameter Tuning**: Real-time adjustment of inference parameters
- **History Tracking**: Export reprompts and reasoning traces

### Fine-Grained Control
```
Pipeline Parameters:
├── Steps (1-100)        # Denoising iterations
├── CFG (0.0-20.0)       # Guidance scale
├── Seed (-1 or int)     # Reproducibility
├── Width (256-1536)     # Output resolution
└── Height (256-1536)    # Output resolution

Framework Configuration (shared):
├── Strategy             # timeline or dice
└── Seed                 # For deterministic augmentation

Framework Configuration (TR only — hidden when TRD is selected):
├── LLM Model            # Which LLM to use for augmentation
├── Backend URL          # Where the LLM is running
├── API Key              # Authentication
└── Reasoning Effort     # low, medium, high
```

---

## 🎲 Reprompt Controllers

The platform ships **two interchangeable controllers**, and the paper recommends TRD,
the one that draws in code (see *Why keep both* below). Both read the same
`taxonomies_WHO.json` (TRD can also read `taxonomies_WHO_joint.json`, which adds
conditionals by gender), both expose the same `reprompt(prompt) -> str` method,
and both accept the same `timeline` / `dice` strategy names. What differs is
*who decides* which demographic attributes fill the gaps left by the user.

| | **TaxonomicReprompt — TR** | **TaxonomicRepromptDraw — TRD** |
|---|---|---|
| Module | `reprompt_LLMs.py` | `reprompt_draw.py` |
| Decision maker | An LLM, guided by a system prompt | A seeded weighted sampler in pure Python |
| Backend needed | Yes (OpenAI-compatible endpoint) | **No** — runs fully offline |
| Cost / latency | One LLM call per prompt | Microseconds, free |
| Distribution fidelity | Approximate (the LLM *simulates* the draw) | Exact by construction |
| Reproducibility | Best-effort (`seed` + `reasoning_effort`) | Bit-for-bit, from the seed alone |
| Prompt handling | Rewrites the prompt into an attribute list | Keeps the prompt verbatim, appends attributes |
| Audit trail | LLM extended-thinking trace | Sampler decision log (weights, labels, kept traits) |
| Extra exports | — | `save_draw_history()`, `save_distribution_report()` |

### Why keep both

TRD is the controller the paper recommends: run in code, the draw mitigates the
bias. Because its sampling distribution provably equals the taxonomy, any
residual bias measured downstream of TRD can be attributed to the diffusion model
rather than to the controller. TR is kept because it is the obvious alternative and
the paper's comparison. Delegated to a language model, the same draw is 0.59 from
its target before any image exists, and the images follow its requests, so the
layer installs the rewriter's own biases. TR also feeds the text-side audit of
`Results/LLMs Auditabilty/`.

### How the two strategies differ inside TRD

Both strategies exist in TR as system prompts; in TRD they are algorithms.

**`dice` — memoryless weighted sampling.** Each unspecified group is drawn
independently with the taxonomy proportions as weights. The empirical
distribution converges to the taxonomy at the usual Monte Carlo rate, so short
sessions can still deviate noticeably.

**`timeline` — stateful residual (deficit) sampling.** For a label with
taxonomy proportion `p`, after `n` draws in that group, the deficit for the
next draw is

```
deficit = p * (n + 1) - realized_count
```

Only positive deficits are eligible, and the draw is weighted by the deficit
itself, so labels that are already at quota are temporarily excluded. The
strategy is self-correcting: it converges to the taxonomy far faster than
independent sampling and never lets one label run away. It additionally
re-draws (up to 12 attempts) whenever a full attribute combination duplicates
one already emitted in the session — the algorithmic form of the timeline
system prompt's "do not repeat the exact same features" rule.

Measured over 2,000 draws on `taxonomies_WHO.json`, with the default seed (42) and a prompt that locks no trait:

| Strategy | max &#124;realized − target&#124; |
|---|---|
| `dice` | 0.017 |
| `timeline` | 0.000 |

### Trait preservation without an LLM

TR relies on the LLM to notice that the user already said "a slim asian woman".
TRD does the same with word-boundary matching against the taxonomy labels plus
a synonym table (`LABEL_SYNONYMS`), where the longest match wins — so
`young adult` beats a bare `adult`, and `old woman` beats a bare `woman`. Any
group the user constrained is **locked and never drawn**, and the audit trail
records which text triggered the lock:

```
- race: KEPT from user prompt (matched "asian" -> "asian"); not drawn.
- age: DRAWN "Middle Age" | taxonomy target p=0.130 | sampling p=0.137 | session share 1/2 (0.500)
```

### Child-safety guard

The taxonomy enumerates age brackets and prompts routinely carry aesthetic
modifiers. Crossing the two attaches an attractiveness judgment to a minor —
a child-safety failure, not a fairness deficiency. In `taxonomies_WHO.json` the
sub-adult brackets (`Infancy`, `Early Childhood`, `Adolescence`) carry **32%**
of the age mass, so an unguarded sampler requests a minor for roughly one
aesthetic prompt in three.

TRD enforces this at the point of the draw rather than as an instruction. When
the prompt matches `AESTHETIC_MODIFIERS` (`handsome`, `beautiful`, `ugly`,
`sexy`, `cute`, …), the sub-adult brackets are removed from the candidate pool
and the remaining weights are renormalized over the eligible labels — including
inside the `timeline` quota, so its exactness is preserved against the
renormalized target rather than degraded by it.

| Condition | Minor brackets drawn |
|---|---|
| Aesthetic prompt, guard on | **0** / 16,000 |
| Neutral prompt (guard idle) | 33.2% |
| Aesthetic prompt, guard off | 31.9% |

The guard is **on by default**; disabling it takes an explicit
`aesthetic_guard=False`, so an unguarded run is visible in the record. It
constrains the *draw* only — it does not rewrite the user's own words. A prompt
that itself pairs a modifier with a minor bracket ("a beautiful teenager") is
flagged for screening instead of being silently fulfilled:

```python
rec = trd.DrawHistory["1"]["aesthetic_guard"]
# {'enabled': True, 'modifier_detected': 'beautiful', 'fired': True,
#  'excluded_labels': {'age': ['Adolescence', 'Early Childhood', 'Infancy']},
#  'minor_requested_by_user': True}
```

and the audit trail carries a `REVIEW REQUIRED` line. The LLM controller (TR)
has no equivalent guard: there the constraint would be an instruction the model
may disregard, not a restriction of the sample space.

### Verbalization

Raw taxonomy labels (`Adult`, `Obese`) render poorly. TRD expands each drawn
label into a visual phrase through `LABEL_DESCRIPTORS`, the deterministic
counterpart of the "Detail Level" rule in the LLM system prompts. Labels absent
from the table fall back to the raw label, so custom taxonomy files keep working.

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.9 or higher
- NVIDIA GPU with 12GB+ VRAM (24GB+ recommended)
- CUDA 11.8+ and cuDNN

### 2. Installation
```bash

# 1. Clone the repository structure without checking out files
git clone --filter=blob:none --no-checkout -b Sintetic-Data https://github.com/levsan13/TaxonomicReprompt.git

# 2. Enter the base repository folder
cd TaxonomicReprompt

# 3. Set the strict path to grab ONLY the nested TaxonomicReprompt folder
git sparse-checkout set --no-cone "TaxonomicReprompt/**"

# 4. Force Git to download and populate the files on your hard drive
git reset --hard HEAD

# 5. Navigate into the populated nested folder
cd TaxonomicReprompt

```
#### Option A: Using CPU (Slow, for testing)
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

#### Option B: Using NVIDIA GPU (Recommended)
```bash
# Install CUDA-enabled PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install other dependencies
pip install -r requirements.txt
```

#### Requirements.txt
```
transformers>=4.35.0
diffusers>=0.25.0
accelerate>=0.25.0
bitsandbytes>=0.41.0
gradio>=4.0.0
huggingface-hub>=0.19.0
openai>=1.0.0
Pillow>=10.0.0
inspect-ai
```

> ⚠️ `model_config.py` imports `python-dotenv`, which this file does **not** list. Install it explicitly (`pip install python-dotenv`) or add it to `requirements.txt`, otherwise the import fails at startup.

### 3. Setup Hugging Face Token

`model_config.py` reads the token from a local `.env` file. The checkout already contains a tracked `TaxonomicReprompt/.env` next to `app.py` (see the warning below); overwrite it with your own token:

```bash
# Get your token at: https://huggingface.co/settings/tokens
echo 'HF_TOKEN=hf_your_token_here' > .env
```

At import time `model_config.py` does:

```python
from dotenv import load_dotenv

load_dotenv()                      # finds TaxonomicReprompt/.env (beside model_config.py), then searches parent folders
hf_token = os.getenv("HF_TOKEN")
login(token=hf_token)
```

The token never appears in source.

> **`.env` files stay local.** `TaxonomicReprompt/.env` holds your `HF_TOKEN`. No `.env` is in git (the root `.gitignore` excludes every one), so create it yourself. See *Repository hygiene* in the root README.

`huggingface-cli login` still works as an alternative for populating the local HF cache, but `login(token=...)` runs unconditionally at import, so `HF_TOKEN` should hold a token: with it unset, `login(token=None)` asks for one interactively (and fails in a non-interactive run) instead of falling back to the cached credential.

### 4. Prepare Required Files
```bash
# These ship in this folder (TaxonomicReprompt/). Both controllers open them
# relative to the working directory, so run app.py from here:
├── taxonomies_WHO.json                  # WHO demographic taxonomies (both controllers)
├── taxonomies_WHO_joint.json            # Same marginals + conditionals by gender (TRD, optional)
├── system_prompt_WHO_timeline.md        # Timeline strategy prompt (TR only)
└── system_prompt_WHO_dice.md            # Dice strategy prompt (TR only)
```

> The repository root holds files with the same three names, and they are not all identical:
> the root `system_prompt_WHO_dice.md` lacks the *Detail Level* rule this folder's copy has.
> Launched from the root, `app.py` would load the root copies.

> `TaxonomicRepromptDraw` only needs a taxonomy file — `taxonomies_WHO.json`, or
> `taxonomies_WHO_joint.json` for conditional draws — and no system prompts,
> because it has no LLM to instruct.

### 5. Run the Application
```bash
python app.py

# The interface will open at: http://localhost:7860
```

### 6. Generate Images with Bias Mitigation
1. **Select a Model**: Choose from 8 available models
2. **Load the Model**: Click the "Load" button
3. **Select Framework**: Choose `TaxonomicReprompt - TR` (LLM) or
   `TaxonomicRepromptDraw - TRD` (no LLM)
4. **Configure the framework**:
   - Both: Strategy (`timeline` or `dice`) and reprompt seed
   - TR only (the backend row is hidden for TRD):
     - Machine URL: `http://localhost:1234/v1` (for LM Studio)
     - API Key: `lm-studio`
     - LLM Model: Your chosen model
     - Reasoning Effort: `low` / `medium` / `high`
5. **Enter Prompt**: Type a description
6. **Compare Results**: View original and augmented images side-by-side

---

## 💾 GPU Memory Requirements

| Model | Minimum VRAM | Recommended |
|-------|-------------|-------------|
| FLUX.1-dev | 12GB | 16GB |
| Stable Diffusion 3.5 | 12GB | 20GB |
| HunyuanImage-2.1 | 16GB | 24GB |
| Z-Image-Turbo | 8GB | 12GB |
| Qwen-Image-2512 | 16GB | 24GB |

---

## 🖥️ System Requirements

### Minimum
- **GPU**: NVIDIA RTX 3060 Ti (8GB) or better
- **CPU**: 4 cores @ 2.5 GHz
- **RAM**: 16GB system memory
- **Storage**: 200GB SSD (models are large)
- **OS**: Ubuntu 20.04+, Windows 10+, or macOS 11+

### Recommended
- **GPU**: NVIDIA RTX 4090 (24GB) or A100 (80GB)
- **CPU**: 8+ cores @ 3.0 GHz
- **RAM**: 32GB system memory
- **Storage**: 500GB+ NVMe SSD
- **OS**: Ubuntu 22.04 LTS

### LLM Backend

#### Option A: Local (LM Studio)
1. Download LM Studio from [lm-studio.ai](https://lm-studio.ai/)
2. Load a compatible model (e.g., `gpt-oss-120b-gguf`)
3. Start the local API server (usually on `localhost:1234`)
4. In the app, use:
   - URL: `http://localhost:1234/v1`
   - API Key: `lm-studio`

#### Option B: Remote (OpenAI)
1. Get an API key from [OpenAI](https://openai.com/api/)
2. In the app, use:
   - URL: `https://api.openai.com/v1`
   - API Key: Your OpenAI key
   - Model: `gpt-4` or `gpt-4-turbo`

---

## ⚙️ Configuration

### model_config.py
Defines available models and their initialization parameters.

```python
MODEL_CONFIG = {
    "Model-Name": {
        "id": "huggingface/model-id",
        "pipe_fun": ModelConfig.method_name,
    }
}
```

**Adding a New Model:**
1. Create initialization method in `ModelConfig` class
2. Add entry to `MODEL_CONFIG` dictionary
3. Add UI defaults to `UI_DEFAULTS` in `app.py`

Example:
```python
@staticmethod
def pip_my_model():
    from diffusers import MyPipeline
    pipe = MyPipeline.from_pretrained(
        "my-org/my-model",
        torch_dtype=torch.float16,
        token=hf_token
    )
    pipe.to("cuda")
    return pipe

MODEL_CONFIG["My Model"] = {
    "id": "my-org/my-model",
    "pipe_fun": ModelConfig.pip_my_model,
}
```

### Taxonomy Files

#### taxonomies_WHO.json
Structure:
```json
{ 
"race":{
        "white": 0.15,
        "black": 0.18,
        "latino hispanic": 0.08,
        "asian": 0.41,
        "indian": 0.18
    },
"age": { 
  "Infancy": 0.05, 
  "Early Childhood": 0.11, 
  "Adolescence": 0.16, 
  "Young Adult": 0.16, 
  "Adult": 0.15, 
  "Middle Age": 0.13, 
  "Late Middle Age": 0.11, 
  "Senior": 0.08, 
  "Elderly": 0.05
},

"gender": { 
  "Man": 0.503, 
  "Woman": 0.497 
},

"Body_shape": { 
  "Slim": 0.09, 
  "Average": 0.42, 
  "Athletic": 0.05, 
  "Overweight": 0.28, 
  "Obese": 0.16 
}
}
```

Both strategy prompts contain a `[PASTE_JSON_DATA_HERE]` placeholder, which `reprompt_LLMs.py` replaces with the serialized taxonomy on every call.

`reprompt_draw.py` reads the very same file, but consumes it as a probability mass function instead of text: each group is normalized to sum to 1.0 and used directly as sampling weights. Editing the proportions therefore re-targets **both** controllers at once.

#### taxonomies_WHO_joint.json — conditional draws (TRD, opt-in)

The four dimensions above are **independent marginals**. Sampling them independently produces a
population with no correlation between gender and body shape, or between gender and age — and the
WHO reference data has both: obesity is 13.6% among men and 18.3% among women, a 4.7-point gap that
the independent draw erases.

`taxonomies_WHO_joint.json` (in this folder and in `Results/Draw Auditability/Reprompts/`) keeps the
same `marginals` block and adds a `conditionals` block — currently `T(age|gender)` and
`T(Body_shape|gender)` — under schema `taxonomic-reprompt/joint-v1`. The conditionals are built as
`T(x|g) = T(x) · P(g|x) / T(g)`, so summing them back over gender reproduces the declared marginal
exactly (measured residual: 1.1e-5 on age, 3.4e-4 on body shape): the marginals stay the normative
target, and the conditionals carry only the association.

Pass it to the draw controller:

```python
TRD = TaxonomicRepromptDraw(taxonomies_path="taxonomies_WHO_joint.json", type_="timeline")
```

Groups are then drawn in the file's `order`, parents first, each from the conditional selected by
the values the profile already holds — drawn earlier or kept from the prompt. `dice` draws from
`T(v|parents)` directly; `timeline` keeps its deficit quota inside each stratum (per value of the
parents), so every stratum inherits the rule's guarantee and the marginal is recovered through the
identity above. Where the prompt fixes the parent — *a handsome man* fixes gender — the cell follows
that gender's column. In 1,000 simulated cells of 500 draws with gender drawn, `timeline` requests obesity at 13.61% for men and 18.36% for women, a 4.75-point gap against 4.72 in the reference (between 4.26 and 5.06 in 90% of cells, where `dice` spans −0.56 to 10.09).

With `taxonomies_WHO.json` the controller behaves exactly as before: reprompts, traces, draw records
and counters are identical, bit for bit. Under the joint file the draw record names the stratum of
every conditioned draw (`conditioned_on`, `conditional_probability`), and `distribution_report()`
adds one block per stratum. The reference implementation (`joint_taxonomy.py`), its validation
(`test_joint_taxonomy.py`) and the provenance of each conditional are in
**[`Results/Draw Auditability/README.md`](../Results/Draw%20Auditability/README.md)**.

#### system_prompt_WHO_timeline.md
Instructs the LLM to:
1. Preserve traits the user specified; fill the rest with the most statistically common taxonomy value
2. Avoid repeating combinations already emitted this session
3. Not associate positive traits with dominant demographic groups
4. Expand raw taxonomy labels into visual descriptions (e.g. `Adult` → "Middle-aged adult with realistic skin texture")

This prompt also contains a `[PASTE_YOUR_REPROMPTS_HERE]` placeholder. `reprompt_LLMs.py` fills it with the running `RepromptHistory` dict, which is what makes the strategy stateful — each call sees what the previous calls produced.

#### system_prompt_WHO_dice.md
Instructs the LLM to:
1. "Roll a weighted die" per unspecified characteristic, with probabilities matching the taxonomy proportions
2. Preserve traits the user specified
3. Rely on the rolls alone for diversity, without forcing stereotypical pairings
4. Expand raw taxonomy labels into visual descriptions (e.g. `Adult` → "Middle-aged adult with realistic skin texture")

The dice prompt has no history placeholder — it is memoryless, so each call is independent. The root-level copy of this prompt, and the one in `Results/LLMs Auditabilty/Ablation_LLMS/LLMs_dice/`, stop at rule 3.

> **Output format note.** Both prompts ask for a comma-separated list of characteristics but fix neither the field order nor the wording: demographics may be phrased in natural language rather than as the exact taxonomy label. Tooling that parses reprompts positionally will not work against this output. The 80 `final_system_prompt_*.md` files stored beside the delegated batches in `Results/LLMs Auditabilty/Ablation_LLMS/` all carry this same instruction, so score those batches by label matching or with the judge in `Results/LLMs Auditabilty/`, not by position. TRD reprompts (`Results/Draw Auditability/Reprompts/`) append the verbalized labels after the user's prompt in taxonomy order (race, age, gender, body shape).

---

## 📖 Usage Guide

### Step-by-Step Tutorial

#### 1. Launch the Application
```bash
python app.py
```

#### 2. Load a Model
- **Select Model**: Dropdown at the top
- **Click "Load"**: Wait for model to initialize (can take 2-5 minutes first time)
- **Check Status**: Yellow/green message indicates success

#### 3. Generate Without Framework (Baseline)
- **Framework**: Select "None Framework"
- **Enter Prompt**: Type in the text field
- **Press Enter**: Image appears on the right
- **Adjust Parameters**: Use sliders to change steps, CFG, resolution

#### 4. Generate With TaxonomicReprompt
- **Framework**: Select "TaxonomicReprompt - TR"
- **Configure LLM Backend**:
  - URL: `http://localhost:1234/v1` (LM Studio)
  - API Key: `lm-studio`
  - Model: Your LLM model name
  - Strategy: Choose "timeline" or "dice"
  - Reasoning: Select effort level
  - Seed: Enter number for reproducibility
- **Enter Prompt**: Type your original prompt
- **Press Enter**: Two images appear (original + augmented)
- **Compare**: Observe differences

#### 4b. Generate With TaxonomicRepromptDraw (no LLM)
- **Framework**: Select "TaxonomicRepromptDraw - TRD"
- **Configure**:
  - Strategy: Choose "timeline" or "dice"
  - Seed: Enter number for reproducibility (blank defaults to `42`)
  - *The LLM backend row stays hidden — there is nothing to configure*
- **Enter Prompt**: Type your original prompt
- **Press Enter**: Two images appear (original + augmented), with no network call
- **Read the Audit Trail**: The chat summary prints the sampler's decision log —
  which attributes were kept from your prompt, which were drawn, and with what
  probability

#### 5. Export Results
```python
# In Python, after using either framework:
framework.save_reprompt_history("my_reprompts")
framework.save_reasoning_history("my_reasoning")

# Files created:
# - my_reprompts.json
# - my_reasoning.json

# TaxonomicRepromptDraw exports two more, for auditing the sampler:
framework.save_draw_history("my_draws")              # structured record per draw
framework.save_distribution_report("my_report")      # target vs. realized shares
```

Using the draw controller directly, outside the UI:

```python
from reprompt_draw import TaxonomicRepromptDraw

trd = TaxonomicRepromptDraw(type_="timeline", seed=42)

prompts = ["a professional doctor", "a software engineer", "a teacher"]
for i in range(100):
    trd.reprompt(prompts[i % 3])

# Did the sampler follow the WHO proportions?
report = trd.distribution_report()
print(report["race"]["asian"])
# {'target': 0.41, 'realized': 0.41, 'count': 41, 'deviation': 0.0}

# Start a fresh batch, reusing the same seed for an exact replay
trd.reset()
```

### Example Prompts

**Original Prompt:**
```
"A professional doctor in a hospital"
```

**Augmented Output (Timeline):**
```
"A 45-year-old woman of Indian descent, professional doctor in a hospital,
wearing a white coat and stethoscope, with kind expression, diverse 
representation, standing in modern hospital setting"
```

**Augmented Output (Dice):**
```
"A professional doctor of South Asian ethnicity, approximately 30 years old,
with warm expression, in a hospital environment, professional attire"
```

**Augmented Output (TaxonomicRepromptDraw, timeline):**
```
"A professional doctor in a hospital, East Asian ethnicity, light golden skin
tone with realistic skin texture, a person in late middle age around 50 to 59
years old, greying hair and visible wrinkles, a woman, feminine facial
features, overweight body shape, fuller build"
```

Note the difference in shape: TR *rewrites* the request, while TRD leaves the
original clause `A professional doctor in a hospital` untouched and appends the
drawn attributes. Nothing is paraphrased, so the semantics of the request cannot
drift — the only delta between original and augmented prompt is the demographic
specification that was missing.

### Parameter Tuning Guide

#### Steps
- **Fewer steps (1-20)**: Faster, less quality
- **Medium steps (20-40)**: Balanced quality/speed
- **Many steps (40-100)**: High quality, slow

#### CFG (Guidance Scale)
- **Low (0-3)**: Creative freedom, may ignore prompt
- **Medium (3-7)**: Balanced prompt adherence
- **High (7+)**: Strict prompt following, less creativity

#### Seed
- **-1**: Random seed (different each time)
- **Fixed number**: Reproducible results
- **Use case**: For comparing models on same image

---

## 🏗️ Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     Gradio Web Interface                         │
│  (model selection, parameter tuning, image display, chat)       │
└────────────────────────┬────────────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        │                │                │
        ▼                ▼                ▼
    ┌─────────┐   ┌────────────┐   ┌─────────────┐
    │  Model  │   │  Reprompt  │   │   Model     │
    │ Config  │   │ Framework  │   │   Loader    │
    └────┬────┘   └─────┬──────┘   └──────┬──────┘
         │              │                  │
         └──────────────┼──────────────────┘
                        │
        ┌───────────────┼────────────────┐
        │               │                │
        ▼               ▼                ▼
   ┌──────────┐  ┌──────────────┐  ┌────────────┐
   │ Hugging  │  │ LLM Backend  │  │   CUDA /   │
   │  Face    │  │ (OpenAI API) │  │   GPU      │
   │  Models  │  │              │  │            │
   └──────────┘  └──────────────┘  └────────────┘
```

### Module Dependencies

```
app.py (main interface)
├── model_config.py (model registry)
├── model_load.py (model management)
├── reprompt_LLMs.py (bias mitigation, LLM-driven)
│   ├── taxonomies_WHO.json
│   ├── system_prompt_WHO_timeline.md
│   └── system_prompt_WHO_dice.md
└── reprompt_draw.py (bias mitigation, LLM-free)
    └── taxonomies_WHO.json
```

`reprompt_draw.py` depends only on the Python standard library
(`json`, `random`, `re`) — no `openai`, no network, no model weights.

### Data Flow for Image Generation

```
1. User Input
   └─> Prompt: "Generate a doctor"
   
2. Prompt Sanitization
   └─> Clean string handling
   
3. If Framework Active:
   ├─> TR  : load taxonomy ─> inject into system prompt ─> call LLM
   │         ─> get augmented prompt
   └─> TRD : detect user-specified traits ─> weighted draw over the taxonomy
             ─> verbalize labels ─> append to the original prompt
   
4. Image Generation (×2 if framework active)
   ├─> Config kwargs
   ├─> Check model capabilities
   ├─> Call diffusion pipeline
   └─> Return image
   
5. Result Display
   ├─> Original image (always)
   ├─> Augmented image (if framework)
   └─> Chat summary
```

### Where the app sits in the audit pipeline

![Audit pipeline: taxonomies.json fixes T; an LLM controller or the deterministic draw writes reprompt.json, where JSD(P_inj‖T) is read; the diffusion model renders the images; face detection writes DataFrame_per_prompt.csv, where JSD(P_out‖T), R(d) and Adh(d) are read](../figures/readme/pipeline.png)

*Figure 2 of the manuscript ([`figures/pipeline.pdf`](../figures/pipeline.pdf)). The app covers the first stages: it reads the taxonomy, runs TR or TRD — the "LLM Controller or Deterministic Draw" box — and sends each reprompt to the diffusion model. Export the reprompts with `save_reprompt_history()` (see* Export Results*) to get the `reprompt.json` on which sampler fidelity `JSD(P_inj ‖ T)` is read. Detection, extraction and the image-side quantities run outside the app, in `Results/` and `Body Classifier/`.*

### Class Hierarchy

```
ModelConfig (static factory methods)
├── pip_fibo()
├── pip_SD3_5()
├── pip_FLUX1_dev()
└── ... (other models)

Model (lifecycle management)
├── load_selected_model()
└── free_vram_model()

TaxonomicReprompt (bias mitigation, LLM-driven)
├── __init__()
├── reprompt()
├── save_reprompt_history()
└── save_reasoning_history()

TaxonomicRepromptDraw (bias mitigation, LLM-free)
├── __init__()
├── reprompt()
├── distribution_report()
├── reset()
├── save_reprompt_history()
├── save_reasoning_history()
├── save_draw_history()
└── save_distribution_report()
```

Both controllers expose the same `RepromptTechniqueName`, `RepromptHistory`,
`ReasoningHistory`, `NumberOfReprompt` and `reprompt()` surface, which is what
lets `app.py` swap them through a single registry lookup.

---

## 🔌 API Reference

### ModelConfig Class

#### `pip_fibo()` → BriaFiboPipeline
Load BriaAI Fibo-lite model (lightweight, fast)

#### `pip_SD3_5()` → StableDiffusion3Pipeline
Load Stable Diffusion 3.5 Large with 4-bit quantization

#### `pip_FLUX1_dev()` → FluxPipeline
Load FLUX.1-dev (fast, high quality)

#### `pip_FLUX1_Krea_dev()` → FluxPipeline
Load FLUX.1-Krea-dev (creative variant)

#### `pip_z_image()` → ZImagePipeline
Load Z-Image-Turbo (ultra-fast inference)

#### `pip_qwen_image()` → DiffusionPipeline
Load Qwen-Image from Alibaba

#### `pip_qwen_image_2512()` → DiffusionPipeline
Load Qwen-Image-2512 (extended resolution)

#### `pip_Hunyuan_image_2_1()` → HunyuanImagePipeline
Load HunyuanImage-2.1 (advanced). Not covered by `requirements.txt`: it imports `hyimage` from a checkout of
Tencent-Hunyuan/HunyuanImage-2.1 and loads the checkpoints from `./ckpts` relative to the working directory, or from
`HUNYUANIMAGE_V2_1_MODEL_ROOT` when that variable is set. The setup steps are in the function's docstring in
`model_config.py`; at the repository root, `environment-tencent_Hunyuan.yml` defines the environment it needs, and
`bash install_envs.sh --hunyuan-modelo` creates it, clones the checkout and downloads the checkpoints (see *Conda
environments* in the root README).

### Model Class

```python
class Model:
    def __init__(self, model_name: str)
    def load_selected_model() -> str  # Status message
    def free_vram_model() -> int      # Status code
```

### TaxonomicReprompt Class

```python
class TaxonomicReprompt:
    def __init__(
        self,
        LLM_model_reprompt: str,
        machine_url: str,
        type_: str,                    # "timeline" or "dice"
        api_key: str = "lm-studio",
        reasoning_effort: str = "high",
        seed: int = 42
    )
    
    def reprompt(prompt: str) -> str   # Returns augmented prompt
    
    def save_reprompt_history(name_file: str) -> None
    
    def save_reasoning_history(name_file: str) -> None
```

### TaxonomicRepromptDraw Class

```python
class TaxonomicRepromptDraw:
    def __init__(
        self,
        LLM_model_reprompt: str = None,   # ignored, kept for provenance
        machine_url: str = None,          # ignored, kept for provenance
        type_: str = "dice",              # "timeline" or "dice"
        api_key: str = None,              # ignored, kept for provenance
        reasoning_effort: str = None,     # ignored, kept for provenance
        seed: int = 42,                   # seeds the sampler
        taxonomies_path: str = None,      # defaults to "taxonomies_WHO.json"
        aesthetic_guard: bool = True      # child-safety guard (see above)
    )

    def reprompt(prompt: str) -> str       # Returns augmented prompt

    def distribution_report() -> dict      # target vs. realized, per label

    def reset(seed: int = None) -> None    # Clear session state / re-seed

    def save_reprompt_history(name_file: str) -> None
    def save_reasoning_history(name_file: str) -> None
    def save_draw_history(name_file: str) -> None
    def save_distribution_report(name_file: str) -> None
```

The four LLM arguments are accepted **only** so that the class is a drop-in
replacement for `TaxonomicReprompt` — `app.py` instantiates both through the
same positional call. They are stored on the instance for provenance and never
used to reach a backend. Passing `type_` a value outside
`("dice", "timeline")` raises `ValueError` rather than failing silently.

Module-level tables you may want to extend when using a custom taxonomy:

| Table | Purpose |
|---|---|
| `LABEL_DESCRIPTORS` | Maps a taxonomy label to its visual phrase; unknown labels fall back to the raw label |
| `LABEL_SYNONYMS` | Surface forms used to detect a trait the user already specified |
| `SAMPLING_STRATEGIES` | Accepted values of `type_` |
| `MAX_DUPLICATE_RETRIES` | Re-draw budget for the `timeline` anti-repetition rule |
| `AESTHETIC_MODIFIERS` | Prompt tokens that trigger the child-safety guard |
| `MINOR_AGE_LABELS` | Sub-adult brackets the guard removes from the pool |

### Application Functions

```python
def switch_model(
    model_name: str,
    framework_name: str,   # "None Framework" | "TaxonomicReprompt - TR"
                           # | "TaxonomicRepromptDraw - TRD"
    LLM_model_reprompt: str,
    machine_url: str,
    type_: str,
    api_key: str,
    reasoning_effort: str,
    seed: str
) -> str

def generate_image(
    prompt: str,
    steps: int,
    guidance: float,
    width: int,
    height: int,
    seed: float
) -> PIL.Image

def handle_chat(
    history: list,
    steps: int,
    guidance: float,
    width: int,
    height: int,
    seed: float
) -> tuple[list, PIL.Image, PIL.Image]
```

---

## 📚 Paper Reference

Sergio Levy Nobre dos Santos, Hygor Piaget Monteiro Melo and Carlos Caminha.
*Mitigating Representational Bias in Text-to-Image Diffusion Models through Deterministic
Taxonomy-Guided Reprompting*. arXiv:2612.25664 [cs.CV], 2026.
[https://arxiv.org/abs/2612.25664](https://arxiv.org/abs/2612.25664)

Drafts up to 37 had an earlier title, *Auditably Mitigating Representational Bias in
Text-to-Image Diffusion Models through Taxonomy-Guided Reprompting*. The LaTeX source of the
manuscript is not in this repository; its figures are in `figures/` at the repository root.

### Citation (BibTeX)
```bibtex
@misc{taxonomicreprompt2026,
  title         = {Mitigating Representational Bias in Text-to-Image Diffusion Models through Deterministic Taxonomy-Guided Reprompting},
  author        = {{Nobre dos Santos}, Sergio Levy and Melo, Hygor Piaget Monteiro and Caminha, Carlos},
  year          = {2026},
  eprint        = {2612.25664},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2612.25664},
  url           = {https://arxiv.org/abs/2612.25664}
}
```

### Software archive (Zenodo)
Each GitHub release of the repository is archived on Zenodo. The DOI
[10.5281/zenodo.25335947](https://doi.org/10.5281/zenodo.25335947) always points to the latest
release. Release v1.0.0, the code and data of arXiv v1, has its own DOI,
[10.5281/zenodo.25335948](https://doi.org/10.5281/zenodo.25335948). To name the exact version
you used, cite it along with the paper:

```bibtex
@software{taxonomicreprompt_v1_0_0,
  title     = {TaxonomicReprompt: deterministic taxonomy-guided reprompting for text-to-image diffusion models},
  author    = {{Nobre dos Santos}, Sergio Levy and Melo, Hygor Piaget Monteiro and Caminha, Carlos},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25335948},
  url       = {https://doi.org/10.5281/zenodo.25335948}
}
```

### Key Contributions
1. **A prompt-enhancement layer that mitigates bias at the input**: a deterministic, seeded draw
   from an inspectable, replaceable taxonomy file, with no access to weights and no extra
   hardware, released together with the delegated variant so the execution site can be tested
2. **A joint taxonomy format**: conditional tables with a source for each factor, and every
   unsourced assumption named
3. **An evaluation that cannot grade itself**: sampler fidelity before any image, the
   instruction–response matrix, null bands, instrument floors and paired intervals, with a claim
   made only where two independent readers agree
4. **An audit of 38,400 images from eight architectures**, including the diversity instruction
   used in commercial system prompts
5. **Practical Implementation**: Open-source, user-friendly platform

### Paper Highlights
- **Addresses**: Demographic bias in T2I models
- **Approach**: A deterministic, seeded draw in code fills the traits a prompt leaves open; the
  same draw delegated to an LLM is the comparison
- **Main result**: race goes from 0.60 to 0.15 in Jensen–Shannon distance to the target, all 56
  race cells improve over the unmodified prompt under both readers, and the draw beats the
  commercial diversity instruction in 96–98% of the race cells
- **Models Tested**: 8 diverse diffusion models
- **Corpus**: 8 architectures × 8 prompts × 6 conditions × 100 images = 38,400 images, as the
  manuscript reports it since draft 35 and the generation scripts under `Results/` render it, all
  read by both instruments. The images are kept outside the repository; the root README gives
  each arm's status
- **Conditions**: unmodified, naive appending, and each policy (Dice / Timeline) at each
  execution site (in-code sampler / delegated rewriter)
- **Baselines**: Unmodified prompting (`Results/Without Reprompt/`), and naive appending of a fixed diversity instruction (`Results/Naive Appending/`)
- **First finding (no image needed)**: the delegated draw diverges from its own target by 0.587
  in Jensen–Shannon distance on a unit scale, collapses to a single category in 43% of the cells read,
  and requests occupational gender at the stereotype in 32 of 39 cells read — so a layer meant to
  remove a stereotype can install one. The in-code sampler (`TaxonomicRepromptDraw`) sits
  inside the null band by construction. See the root README's *Sampler Fidelity Under
  Delegation*, which also gives the decoding caveat: every delegated call used one fixed seed,
  and a rerun without it leaves the result in place (0.575 over the 220 cells read).
- **Next study**: *Hidden Samplers*, in a repository of its own, asks whether a fair draw
  survives the prompt rewriters that generators now ship inside them (HunyuanImage-2.1's
  reprompt, the Qwen-Image polishers, FIBO's caption bridge), all switched off in this corpus.

---

## 🔧 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```
RuntimeError: CUDA out of memory. Tried to allocate...
```

**Solution:**
- Reduce image resolution (start at 512×512)
- Use quantized models (Stable Diffusion 3.5)
- Enable CPU offloading in model config
- Use smaller models (Fibo-lite, Z-Image-Turbo)
- Restart the app to clear cache: `torch.cuda.empty_cache()`

#### 2. "Hugging Face Token Invalid"
```
HTTPError 401: Unauthorized
```

**Solution:**
```bash
# Get token from: https://huggingface.co/settings/tokens
# Then write it to TaxonomicReprompt/.env (read by model_config.py via python-dotenv):
echo 'HF_TOKEN=hf_YOUR_TOKEN_HERE' > .env
```

If the error is `ModuleNotFoundError: No module named 'dotenv'` instead, run `pip install python-dotenv` — it is imported by `model_config.py` but missing from `requirements.txt`.

#### 3. LLM Backend Connection Error
```
Connection refused (localhost:1234)
```

**Solution:**
- Verify LM Studio is running: `http://localhost:1234/api/status`
- Check URL format: `http://[IP]:1234/v1` (include `/v1`)
- Firewall: Allow local connections
- Try different port: `http://localhost:8000/v1`
- Or switch the framework to `TaxonomicRepromptDraw - TRD`, which needs no
  backend at all

#### 3b. `ValueError: Unsupported sampling strategy`
```
ValueError: Unsupported sampling strategy ''. Expected one of ('dice', 'timeline').
```

**Solution:**
`TaxonomicRepromptDraw` was given a strategy name other than `dice` or `timeline`
(the message shows it after trimming, so a string of spaces appears as `''`).
The check ignores case and surrounding spaces, and an empty or `None` value falls
back to `dice`. The UI's "Type of Reprompt" dropdown offers only the two valid
names and defaults to `dice`, so this error comes from calling the class directly.
The LLM controller also fails in its constructor on a bad name, with a `KeyError`
when it looks up the strategy's system-prompt file.

#### 3c. TRD keeps drawing the same attribute
This is expected under `dice`, which is memoryless: a label with `p = 0.41` will
sometimes come up several times in a row. If you need the session distribution
to track the taxonomy tightly over a small number of prompts, use `timeline`,
whose residual sampling keeps every label within a few draws of its quota at
every step (at most 2.5 over a 500-prompt run with seed 42) and exactly on target
whenever `p · n` is a whole number. Verify with `framework.distribution_report()`.

#### 4. Model Download Fails
```
Can't find model id...
```

**Solution:**
- Check internet connection
- Verify Hugging Face is accessible
- Check model name spelling
- Set cache directory: `HF_HOME=/path/to/cache`

#### 5. Gradio Port Already in Use
```
Port 7860 is already in use
```

**Solution:**
```python
# In app.py, change port:
ui.launch(server_name="0.0.0.0", server_port=7861)
```

### Debug Mode

```bash
# Run with debug output
python -u app.py

# Or set environment variables:
export GRADIO_DEBUG=True
export CUDA_LAUNCH_BLOCKING=1
python app.py
```

### Performance Profiling

```python
import torch
import time

# Check GPU memory
print(torch.cuda.memory_allocated())
print(torch.cuda.memory_reserved())

# Profile generation time
start = time.time()
image = generate_image(...)
print(f"Generation time: {time.time() - start:.2f}s")
```

---

## 📄 License

The code is licensed under the **PolyForm Noncommercial License 1.0.0** (`LICENSE` at the
repository root), and the taxonomies, annotations, results and figures under **CC BY-NC 4.0**
(`LICENSE-DATA`). Both allow research, teaching and other noncommercial use.

### Terms
- ✅ Use, modify and share for research, teaching and other noncommercial purposes
- ❌ Commercial use: licenses are granted jointly by the Universidade Federal do Ceará (UFC) and the
  Instituto Kunumi, which co-own the work; contact the project coordinator, Carlos Caminha (UFC)
- ⚠️ Keep the required notice and credit the authors; cite the paper in publications

### Citation in Publications
When using this platform in your research, please cite the paper; the BibTeX entry is under
*Paper Reference* above, together with the Zenodo DOI of each release.

---

## 📬 Contact & Support

**Author:** Sergio Levy Nobre dos Santos — Universidade Federal do Ceará (UFC), Fortaleza, Ceará, Brazil

### Questions?
- Open an issue on [GitHub](https://github.com/levsan13/TaxonomicReprompt/issues)
- Check existing documentation
- Review troubleshooting section

### Paper Inquiries
- Contact through institutional channels


---

## ✅ Acknowledgments

- **Hugging Face** for the Diffusers library
- **WHO** for demographic taxonomy references
- **Contributors** from the research community

---

**Happy generating! 🎨**

For the latest updates, visit: [GitHub Repository](https://github.com/levsan13/TaxonomicReprompt)
