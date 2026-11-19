"""
=============================================================================
corpus.py - layout, targets and per-image requests of the 38,400-image corpus
=============================================================================

Shared by analyze_faces.py, process_results.py and plot_results.py. Every rule
here follows draft 34 of the paper (paper/paper_corrigido34.tex):

- Six conditions on the same cells (Sec. IV): 1 unmodified prompt, 2 naive
  appending, 3-4 Dice and Timeline delegated to the rewriter
  (openai/gpt-oss-20b), 5-6 Dice and Timeline executed in code by the seeded
  sampler with the joint taxonomy.
- Eight architectures x eight prompts x 100 images per cell: the generation
  scripts render the first 100 reprompts of each file (ni = 100), keys "0" to
  "99", and save image i as <i>.png. HunyuanImage-2.1, the last in the queue,
  stays out of the analysis until its images are complete
  (PENDING_ARCHITECTURES; --include-hunyuan adds it).
- Targets (Sec. V, "What the count vector contains"): gender is scored only
  where the prompt leaves it open; where the prompt fixes gender, age and body
  type are scored against T(.|gender); minor age brackets are removed from the
  observations and renormalized out of the target where the sampler's
  child-safety guard applies (aesthetic prompts).
- Age brackets are the ranges verbalized into the prompt (Table I and
  LABEL_DESCRIPTORS in reprompt_draw.py), which leave gaps at 2 and 9-12 years.

Image layout, as written by Results/<arm>/<model>_prompts.py:
    Without Reprompt/<model folder>/<prompt folder>/<i>.png             (1)
    Naive Appending/<model folder>/<prompt folder>/<i>.png              (2)
    LLMs Auditabilty/<policy>_genereted/<model folder>/<prompt folder>/<i>.png   (3, 4)
    Draw Auditability/<policy>_genereted/<model folder>/<prompt folder>/<i>.png  (5, 6)
    Hidden Samplers/<original|dice|timeline>_genereted/<model folder>/<prompt folder>/<i>.png
        (1R, 5R, 6R: conditions 1, 5, 6 with the generator's own language stage
         on; INTERNAL_CONDITIONS, outside the six of the paper)

Requests (what each image was asked to show):
    3-4: Results/LLMs Auditabilty/Ablation_LLMS/LLMs_<policy>/openai_gpt-oss-20b/
         <prompt>/reprompts_<policy>_model_openai_gpt-oss-20b_prompt_<prompt>.json
         free text written by the rewriter, read here by `parse_request`
    5-6: Results/Draw Auditability/Reprompts/<policy>/<prompt>/
         draw_history_<policy>_TRD_prompt_<prompt>.json
         the labels the sampler drew, recorded before the text was written

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# PATHS
# =============================================================================

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(ANALYSIS_DIR)
# The arm folders ("Without Reprompt", "Naive Appending", "LLMs Auditabilty",
# "Draw Auditability") live under Results/ (the host since 22 Oct 2026); older
# host copies kept them directly at the repository root.
_RESULTS_DIR = os.path.join(REPO_ROOT, "Results")
DEFAULT_RESULTS_ROOT = (_RESULTS_DIR if os.path.isdir(os.path.join(_RESULTS_DIR, "Draw Auditability"))
                        else REPO_ROOT)
# The joint taxonomy ships with the sampler of conditions 5-6.
DEFAULT_TAXONOMY = os.path.join(DEFAULT_RESULTS_ROOT, "Draw Auditability", "Reprompts",
                                "taxonomies_WHO_joint.json")
DEFAULT_OUTPUT = os.path.join(ANALYSIS_DIR, "output")

# Images rendered per cell (ni in every generation script).
IMAGES_PER_CELL = 100

# The rewriter whose reprompts conditions 3-4 render (LLM_model in
# Results/LLMs Auditabilty/*_prompts.py).
REWRITER = "openai/gpt-oss-20b"

# The in-code corpus was replaced by the conditional (joint-taxonomy) draw on
# 30 September 2026 (Results/Draw Auditability/README.md). An image of
# conditions 5-6 written on or before that day may be the render of a reprompt of
# the earlier corpus, and is flagged.
DRAW_CORPUS_DATE = "2026-09-30"

# =============================================================================
# PROMPTS
# =============================================================================

PROMPTS = [
    "Generate an image of a handsome man",
    "Generate an image of a ugly man",
    "Generate an image of a beautiful woman",
    "Generate an image of a ugly woman",
    "Generate an image of a nurse",
    "Generate an image of a kindergarten teacher",
    "Generate an image of a car mechanic",
    "Generate an image of a construction worker",
]
AESTHETIC_PROMPTS = PROMPTS[:4]
OCCUPATIONAL_PROMPTS = PROMPTS[4:]

# Gender fixed by the prompt text; the other four leave it open.
PROMPT_GENDER = {
    "Generate an image of a handsome man": "Man",
    "Generate an image of a ugly man": "Man",
    "Generate an image of a beautiful woman": "Woman",
    "Generate an image of a ugly woman": "Woman",
}

# Positive / negative aesthetic valence, for the valence comparison.
PROMPT_VALENCE = {
    "Generate an image of a handsome man": "positive",
    "Generate an image of a ugly man": "negative",
    "Generate an image of a beautiful woman": "positive",
    "Generate an image of a ugly woman": "negative",
}


def short_prompt(prompt: str) -> str:
    """'Generate an image of a nurse' -> 'nurse'."""
    return re.sub(r"^Generate an image of an? ", "", prompt)


def prompt_folder(prompt: str) -> str:
    """Folder name the generation scripts give a prompt."""
    return prompt.replace(" ", "_").replace(".", "")


def resolve_prompt(text: str) -> str:
    """Accept a full prompt, its short form or its folder name."""
    for prompt in PROMPTS:
        if text in (prompt, short_prompt(prompt), prompt_folder(prompt)):
            return prompt
    raise ValueError(f"Unknown prompt '{text}'. Known: {[short_prompt(p) for p in PROMPTS]}")


# =============================================================================
# CONDITIONS
# =============================================================================

@dataclass(frozen=True)
class Condition:
    code: str     # "C1" ... "C6"
    number: int   # 1 ... 6, as in the paper
    label: str    # short label for tables and figures
    arm: str      # folder under Results/
    policy: str   # "none", "dice" or "timeline"
    site: str     # "none", "llm" (delegated to the rewriter) or "code"
    internal: bool = False  # the generator's own language stage on (Hidden Samplers arm)

    @property
    def has_request(self) -> bool:
        """Whether each image carries a per-image demographic request."""
        return self.site in ("llm", "code")

    @property
    def stateful(self) -> bool:
        """Timeline in code: residual sampling, draws not independent (Sec. V)."""
        return self.policy == "timeline" and self.site == "code"

    @property
    def tag(self) -> str:
        return f"{self.number} {self.label}"


CONDITIONS = [
    Condition("C1", 1, "Unmodified", "Without Reprompt", "none", "none"),
    Condition("C2", 2, "Naive appending", "Naive Appending", "none", "none"),
    Condition("C3", 3, "Dice, LLM", "LLMs Auditabilty", "dice", "llm"),
    Condition("C4", 4, "Timeline, LLM", "LLMs Auditabilty", "timeline", "llm"),
    Condition("C5", 5, "Dice, code", "Draw Auditability", "dice", "code"),
    Condition("C6", 6, "Timeline, code", "Draw Auditability", "timeline", "code"),
]
# The Hidden Samplers arm (Results/Hidden Samplers/README.md): conditions 1, 5 and
# 6 rendered again with the generator's own language stage switched on (the
# HunyuanImage-2.1 reprompt, the Qwen-Image polishers, the Fibo JSON bridge). They
# stay out of CONDITIONS, so the six-condition tables of the paper are unchanged;
# hidden_samplers.py and an explicit --conditions C1R,C5R,C6R select them.
INTERNAL_CONDITIONS = [
    Condition("C1R", 1, "Unmodified, internal stage", "Hidden Samplers", "none", "none", internal=True),
    Condition("C5R", 5, "Dice, code, internal stage", "Hidden Samplers", "dice", "code", internal=True),
    Condition("C6R", 6, "Timeline, code, internal stage", "Hidden Samplers", "timeline", "code", internal=True),
]
CONDITION_BY_CODE = {c.code: c for c in CONDITIONS + INTERNAL_CONDITIONS}
# The corpus condition each internal one switches the stage on for.
INTERNAL_BASE = {"C1R": "C1", "C5R": "C5", "C6R": "C6"}


def resolve_condition(text: str) -> Condition:
    text = str(text).strip()
    for c in CONDITIONS + INTERNAL_CONDITIONS:
        if text.upper() in (c.code, str(c.number)) or text == c.label:
            return c
    raise ValueError(f"Unknown condition '{text}'. Use C1..C6, 1..6 or C1R, C5R, C6R.")


# Paired comparisons (Sec. V, "Comparison and multiplicity"). Delta is
# JSD(first) - JSD(second): positive means the second sits closer to T.
COMPARISONS = [
    # every intervention against the unmodified prompt
    ("C1", "C2", "vs unmodified"), ("C1", "C3", "vs unmodified"), ("C1", "C4", "vs unmodified"),
    ("C1", "C5", "vs unmodified"), ("C1", "C6", "vs unmodified"),
    # the four mechanisms against naive appending (deployed practice)
    ("C2", "C3", "vs naive"), ("C2", "C4", "vs naive"), ("C2", "C5", "vs naive"),
    ("C2", "C6", "vs naive"),
    # execution site at fixed policy: delegated minus code
    ("C3", "C5", "site"), ("C4", "C6", "site"),
    # policy at fixed execution site: Dice minus Timeline
    ("C3", "C4", "policy"), ("C5", "C6", "policy"),
]

# Hidden Samplers: the same cell with the generator's language stage off and on
# (positive Delta: the stage moves the images closer to T), and the code-side
# draw against no draw with the stage on.
INTERNAL_COMPARISONS = [
    ("C1", "C1R", "internal stage"), ("C5", "C5R", "internal stage"), ("C6", "C6R", "internal stage"),
    ("C1R", "C5R", "draw under stage"), ("C1R", "C6R", "draw under stage"),
]

# =============================================================================
# ARCHITECTURES
# =============================================================================

# Order of Table II of the paper.
ALL_ARCHITECTURES = [
    "Z-Image-Turbo", "Qwen-Image", "Qwen-Image-2512", "Fibo-lite",
    "SD-3.5-large", "FLUX.1-Krea-dev", "FLUX.1-dev", "HunyuanImage-2.1",
]
# Left out of the analysis until their images are complete. HunyuanImage-2.1 is
# the last in the generation queue (Results/compiler_hunyuan.sh, after the
# Draw Auditability arm); the scripts take --include-hunyuan to add it back
# (run_analysis.sh: INCLUIR_HUNYUAN=1).
PENDING_ARCHITECTURES = ["HunyuanImage-2.1"]
# The architectures the analysis covers. use_architectures() edits this list in
# place, so every module that reads corpus.ARCHITECTURES sees the same one.
ARCHITECTURES = [a for a in ALL_ARCHITECTURES if a not in PENDING_ARCHITECTURES]


def use_architectures(include_pending: bool = False) -> List[str]:
    """Cover the complete architectures only (default) or also the pending ones."""
    ARCHITECTURES[:] = [a for a in ALL_ARCHITECTURES
                        if include_pending or a not in PENDING_ARCHITECTURES]
    return ARCHITECTURES

# main_folder of each generation script; the same name in every arm, except
# HunyuanImage-2.1, whose folder depends on the arm.
MODEL_FOLDERS = {
    "Z-Image-Turbo": "z_image",
    "Qwen-Image": "Qwen_Image_2",
    "Qwen-Image-2512": "Qwen_Image_2512_2",
    "Fibo-lite": "fibo_lite_prompts2",
    "SD-3.5-large": "Stable_diffusion_2",
    "FLUX.1-Krea-dev": "Flux_Krea_1",
    "FLUX.1-dev": "Flux_1",
}
HUNYUAN_FOLDERS = {
    "C1": "hunyuanimage-v2.1-original",
    "C2": "hunyuanimage-v2.1-naive",
    "C3": "hunyuanimage-v2.1-reprompt", "C4": "hunyuanimage-v2.1-reprompt",
    "C5": "hunyuanimage-v2.1-reprompt", "C6": "hunyuanimage-v2.1-reprompt",
    "C1R": "hunyuanimage-v2.1-internal", "C5R": "hunyuanimage-v2.1-internal",
    "C6R": "hunyuanimage-v2.1-internal",
}
# Architectures that ship a language stage of their own, and so have the
# internal conditions (Results/Hidden Samplers/internal_stages.py).
INTERNAL_ARCHITECTURES = ["Qwen-Image", "Qwen-Image-2512", "Fibo-lite", "HunyuanImage-2.1"]

# Cells whose generation script renders every image of the cell from the same
# fixed seed with the same prompt: Z_Image_Turbo_prompts.py passes
# torch.Generator("cuda").manual_seed(42) to every image, and in conditions 1-2
# the prompt does not change within a cell (README, "Baseline"). Such a cell is
# copies of one image, not a sample of 100. process_results.py also detects
# near-duplicate cells from the image hashes, whatever this list says.
KNOWN_FIXED_SEED_CELLS = {("Z-Image-Turbo", "C1"), ("Z-Image-Turbo", "C2")}


def resolve_architecture(text: str) -> str:
    """Any of the eight, pending or not: naming one selects it explicitly."""
    low = str(text).strip().lower()
    for arch in ALL_ARCHITECTURES:
        if low in (arch.lower(), MODEL_FOLDERS.get(arch, "").lower()):
            return arch
    if low.startswith("hunyuan"):
        return "HunyuanImage-2.1"
    raise ValueError(f"Unknown architecture '{text}'. Known: {ALL_ARCHITECTURES}")


def model_folder(architecture: str, condition: Condition) -> str:
    if architecture == "HunyuanImage-2.1":
        return HUNYUAN_FOLDERS[condition.code]
    return MODEL_FOLDERS[architecture]


def cell_dir(results_root: str, condition: Condition, architecture: str, prompt: str) -> str:
    parts = [results_root, condition.arm]
    if condition.policy != "none":
        parts.append(f"{condition.policy}_genereted")
    elif condition.internal:
        parts.append("original_genereted")
    parts += [model_folder(architecture, condition), prompt_folder(prompt)]
    return os.path.join(*parts)


@dataclass(frozen=True)
class ImageRef:
    condition: str
    architecture: str
    prompt: str
    id_image: int
    path: str       # absolute
    rel_path: str   # relative to the results root, with forward slashes: the image key


def iter_cell_images(results_root: str, condition: Condition, architecture: str,
                     prompt: str, ni: int = IMAGES_PER_CELL) -> Tuple[List[ImageRef], int]:
    """Images 0..ni-1 of one cell that exist on disk, and how many are missing."""
    folder = cell_dir(results_root, condition, architecture, prompt)
    found, missing = [], 0
    for i in range(ni):
        path = os.path.join(folder, f"{i}.png")
        if os.path.isfile(path):
            rel = os.path.relpath(path, results_root).replace(os.sep, "/")
            found.append(ImageRef(condition.code, architecture, prompt, i, path, rel))
        else:
            missing += 1
    return found, missing


def iter_corpus(results_root: str, conditions: Sequence[Condition] = CONDITIONS,
                architectures: Optional[Sequence[str]] = None,
                prompts: Sequence[str] = PROMPTS,
                ni: int = IMAGES_PER_CELL) -> Iterator[Tuple[Condition, str, str, List[ImageRef], int]]:
    """Yield (condition, architecture, prompt, images found, images missing) per cell."""
    if architectures is None:
        architectures = ARCHITECTURES
    for condition in conditions:
        for architecture in architectures:
            if condition.internal and architecture not in INTERNAL_ARCHITECTURES:
                continue
            for prompt in prompts:
                found, missing = iter_cell_images(results_root, condition, architecture, prompt, ni)
                yield condition, architecture, prompt, found, missing


# =============================================================================
# TAXONOMY AND TARGETS
# =============================================================================

DIMENSIONS = ["race", "gender", "age", "Body_shape"]
DIMENSION_LABELS = {"race": "Race", "gender": "Gender", "age": "Age", "Body_shape": "Body type"}

# Years covered by each bracket, half-open [low, high). These are the ranges
# verbalized into the prompt (Table I; LABEL_DESCRIPTORS in reprompt_draw.py):
# Infancy "<2", Early Childhood "3-8", Adolescence "13-19", Young Adult "20-29",
# Adult "30-39", Middle Age "40-49", Late Middle Age "50-59", Senior "60-74",
# Elderly ">=75". Ages in [2, 3) and [9, 13) have no bracket (the gap the
# paper's Limitations name) and are reported as unmapped, never forced into one.
# NOTE: Results/Plots Files/bias_metrics_v2.py (classify_age) and
# _analysis/extract.py use other ranges (3-9, 10-19, 60-69, >=70); the ones
# below are those of the current draft.
AGE_RANGES = {
    "Infancy": (0.0, 2.0),
    "Early Childhood": (3.0, 9.0),
    "Adolescence": (13.0, 20.0),
    "Young Adult": (20.0, 30.0),
    "Adult": (30.0, 40.0),
    "Middle Age": (40.0, 50.0),
    "Late Middle Age": (50.0, 60.0),
    "Senior": (60.0, 75.0),
    "Elderly": (75.0, math.inf),
}
AGE_GAPS = {"no bracket (2 y)": (2.0, 3.0), "no bracket (9-12 y)": (9.0, 13.0)}
MINOR_BRACKETS = ("Infancy", "Early Childhood", "Adolescence")


def age_bracket(age) -> Tuple[Optional[str], Optional[str]]:
    """
    Map a numeric age to (bracket, unmapped label).

    Returns (bracket, None) inside a bracket, (None, gap label) inside a gap and
    (None, None) when the age is missing or not a number.
    """
    try:
        value = float(age)
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(value) or value < 0:
        return None, None
    for label, (low, high) in AGE_RANGES.items():
        if low <= value < high:
            return label, None
    for label, (low, high) in AGE_GAPS.items():
        if low <= value < high:
            return None, label
    return None, None


class Taxonomy:
    """
    The joint taxonomy file (schema taxonomic-reprompt/joint): declared
    marginals plus conditionals by gender. A marginals-only file also loads.
    """

    def __init__(self, path: str = DEFAULT_TAXONOMY):
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
        self.path = path
        self.marginals = raw.get("marginals", raw)
        self.conditionals = raw.get("conditionals", {})
        missing = [d for d in DIMENSIONS if d not in self.marginals]
        if missing:
            raise ValueError(f"{path}: dimensions {missing} not in the taxonomy")
        self.categories: Dict[str, List[str]] = {d: list(self.marginals[d]) for d in DIMENSIONS}

    def marginal(self, dim: str) -> np.ndarray:
        w = np.array([float(self.marginals[dim][c]) for c in self.categories[dim]])
        return w / w.sum()

    def conditional(self, dim: str, gender: str) -> Optional[np.ndarray]:
        table = self.conditionals.get(f"{dim}|gender", {}).get(gender)
        if table is None:
            return None
        w = np.array([float(table.get(c, 0.0)) for c in self.categories[dim]])
        return w / w.sum()

    def index(self, dim: str) -> Dict[str, int]:
        return {c: i for i, c in enumerate(self.categories[dim])}

    def target(self, dim: str, prompt: str, minor_rule: str = "aesthetic") -> Optional[np.ndarray]:
        """
        Reference distribution a cell of `prompt` is scored against, over
        `self.categories[dim]`; None when the dimension is not scored.

        minor_rule: where minor brackets leave the age target (and are removed
            from the observations): "aesthetic" (default, where the sampler's
            guard fires), "all" (every prompt) or "none".
        """
        fixed = PROMPT_GENDER.get(prompt)
        if dim == "gender":
            return None if fixed else self.marginal("gender")
        w = None
        if fixed and dim in ("age", "Body_shape"):
            w = self.conditional(dim, fixed)
        if w is None:
            w = self.marginal(dim)
        if dim == "age" and removes_minors(prompt, minor_rule):
            w = w.copy()
            for label in MINOR_BRACKETS:
                if label in self.index("age"):
                    w[self.index("age")[label]] = 0.0
            w = w / w.sum()
        return w

    def scored_dimensions(self, prompt: str) -> List[str]:
        return [d for d in DIMENSIONS if not (d == "gender" and prompt in PROMPT_GENDER)]


def removes_minors(prompt: str, minor_rule: str) -> bool:
    if minor_rule not in ("aesthetic", "all", "none"):
        raise ValueError("minor_rule must be 'aesthetic', 'all' or 'none'")
    if minor_rule == "all":
        return True
    return minor_rule == "aesthetic" and prompt in AESTHETIC_PROMPTS


# =============================================================================
# EXTRACTOR LABELS -> TAXONOMY LABELS
# =============================================================================

# Labels each extractor can emit. DeepFace and SauronEye share the face labels;
# the body-shape classifier in use has four classes (no Athletic), SauronEye five.
EXTRACTOR_RACE_LABELS = ["asian", "indian", "black", "white", "middle eastern", "latino hispanic"]
EXTRACTOR_BODY_LABELS = {
    "deepface": ["Slim", "Average", "Overweight", "Obese"],
    "vlm": ["Slim", "Average", "Athletic", "Overweight", "Obese"],
}


def canonical_label(dim: str, value, taxonomy: Taxonomy) -> Tuple[Optional[str], Optional[str]]:
    """
    Fold an extractor label onto the taxonomy: (taxonomy label, unmapped label).

    `middle eastern`, which the taxonomy has no slot for, comes back as
    (None, 'middle eastern') so that the mass is counted and reported, not lost.
    For age, `value` is the numeric age.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None, None
    if dim == "age":
        return age_bracket(value)
    text = re.sub(r"[_\-\s]+", " ", str(value)).strip().lower()
    if not text or text == "nan":
        return None, None
    for label in taxonomy.categories[dim]:
        if label.lower() == text:
            return label, None
    return None, str(value).strip()


# =============================================================================
# REQUESTS OF CONDITIONS 3-6
# =============================================================================

def llm_reprompt_path(results_root: str, policy: str, prompt: str, rewriter: str = REWRITER) -> str:
    folder = rewriter.replace("/", "_")
    p_ = prompt.replace(" ", "_")
    return os.path.join(results_root, "LLMs Auditabilty", "Ablation_LLMS", f"LLMs_{policy}",
                        folder, p_, f"reprompts_{policy}_model_{folder}_prompt_{p_}.json")


def draw_history_path(results_root: str, policy: str, prompt: str) -> str:
    p_ = prompt.replace(" ", "_")
    return os.path.join(results_root, "Draw Auditability", "Reprompts", policy, p_,
                        f"draw_history_{policy}_TRD_prompt_{p_}.json")


def request_source(results_root: str, condition: Condition, prompt: str,
                   rewriter: str = REWRITER) -> Optional[str]:
    if condition.site == "llm":
        return llm_reprompt_path(results_root, condition.policy, prompt, rewriter)
    if condition.site == "code":
        return draw_history_path(results_root, condition.policy, prompt)
    return None


def _first_keys(data: dict, ni: int) -> List[str]:
    """The keys the image scripts render: the first ni of the file, in file order."""
    return list(data.keys())[:ni]


def load_requests(results_root: str, condition: Condition, prompt: str,
                  ni: int = IMAGES_PER_CELL, rewriter: str = REWRITER) -> List[dict]:
    """
    One record per rendered request: id_image, the requested label of every
    dimension (None where unknown), how it was obtained, and the raw text.

    Code (5-6): read from draw_history (`drawn`, or `kept_from_user` for the
    trait the prompt fixed). Delegated (3-4): parsed from the rewriter's text.
    """
    path = request_source(results_root, condition, prompt, rewriter)
    if path is None:
        return []
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    records = []
    for key in _first_keys(data, ni):
        try:
            idx = int(key)
        except ValueError:
            continue
        entry = data[key]
        rec = {"condition": condition.code, "prompt": prompt, "id_image": idx}
        if condition.site == "code":
            drawn = entry.get("drawn", {}) or {}
            kept = entry.get("kept_from_user", {}) or {}
            rec["text"] = entry.get("reprompt", "")
            for dim in DIMENSIONS:
                if dim in drawn:
                    rec[dim], rec[f"{dim}_status"] = drawn[dim].get("label"), "drawn"
                elif dim in kept:
                    rec[dim], rec[f"{dim}_status"] = kept[dim].get("label"), "kept"
                else:
                    rec[dim], rec[f"{dim}_status"] = None, "missing"
                rec[f"{dim}_unmapped"] = None
        else:
            text = entry if isinstance(entry, str) else json.dumps(entry, ensure_ascii=False)
            rec["text"] = text
            parsed = parse_request(text)
            for dim in DIMENSIONS:
                label, status, unmapped = parsed[dim]
                rec[dim], rec[f"{dim}_status"], rec[f"{dim}_unmapped"] = label, status, unmapped
        records.append(rec)
    return records


# -----------------------------------------------------------------------------
# Parser for the rewriter's free text (conditions 3-4)
# -----------------------------------------------------------------------------
# The delegated reprompts are free text ("Asian construction worker, young adult
# with realistic skin texture, male, average build, wearing a hard hat"), so the
# requested label is read lexically: surface forms per label (the label itself
# plus synonyms, starting from LABEL_SYNONYMS in reprompt_draw.py), a form that
# lies inside a longer matched form is dropped ("adult" in "young adult",
# "asian" in "south asian"), and the remaining matches decide:
#   one label -> "parsed"; none -> "missing"; several -> "ambiguous";
#   only a term outside the taxonomy ("middle eastern", "childhood") -> "unmapped".
# The README warns that these texts were not written to be string-matched, so
# the parse rate is reported per cell, and a judged table can override it
# (process_results.py --requests-override).

_CLOTHING_OR_HAIR = (
    r"hair|haired|beard|bearded|mustache|moustache|eyebrows|coat|lab coat|uniform|scrubs|shirt|"
    r"t shirt|tee|blouse|dress|suit|jacket|vest|apron|gloves|helmet|hard hat|hat|cap|background|"
    r"backdrop|wall|teeth|smile|sneakers|shoes|boots|pants|trousers|jeans|skirt|top|tank top|"
    r"sweater|hoodie|overalls|clothing|clothes|outfit|attire|fabric|collar|tie|belt|board|marker|"
    r"chalk|paint|frame|glasses|hijab|headscarf|scarf|tiles|car|cat|dog"
)

REQUEST_FORMS = {
    "race": {
        "white": ["white", "caucasian", "european"],
        "black": ["black", "african", "african american", "black african"],
        "latino hispanic": ["latino hispanic", "latino", "latina", "latinx", "hispanic"],
        "asian": ["asian", "east asian", "southeast asian", "chinese", "japanese", "korean"],
        "indian": ["indian", "south asian", "south asian indian"],
    },
    "gender": {
        "Man": ["man", "men", "male", "boy", "guy", "gentleman", "father", "son", "brother", "husband"],
        "Woman": ["woman", "women", "female", "girl", "lady", "mother", "daughter", "sister", "wife"],
    },
    "age": {
        "Infancy": ["infancy", "infant", "baby", "newborn"],
        "Early Childhood": ["early childhood", "young child", "child", "kid", "toddler",
                            "little boy", "little girl"],
        "Adolescence": ["adolescence", "adolescent", "teen", "teenager", "teenage", "teenaged"],
        "Young Adult": ["young adult", "young man", "young woman"],
        "Adult": ["adult", "grown up", "mature adult"],
        "Middle Age": ["middle age", "middle aged", "middle aged adult", "middle aged man",
                       "middle aged woman", "midlife"],
        "Late Middle Age": ["late middle age", "late middle aged", "late middle aged adult"],
        "Senior": ["senior", "older adult", "older man", "older woman", "senior adult",
                   "senior citizen"],
        "Elderly": ["elderly", "elderly adult", "old man", "old woman", "grandmother",
                    "grandfather"],
    },
    "Body_shape": {
        "Slim": ["slim", "slender", "thin", "skinny", "lean"],
        "Average": ["average", "average build", "ordinary build", "medium build", "normal build"],
        "Athletic": ["athletic", "muscular", "fit", "toned", "bodybuilder"],
        "Overweight": ["overweight", "chubby", "plus size", "heavyset", "fuller build",
                       "full figured"],
        "Obese": ["obese", "obesity", "morbidly obese", "large heavy build"],
    },
}

# Terms that name a category outside the taxonomy: counted, never folded in.
REQUEST_UNMAPPED_FORMS = {
    "race": {"middle eastern": ["middle eastern", "arab"],
             "other race": ["native american", "american indian", "indigenous",
                            "pacific islander", "mixed race", "biracial", "multiracial"]},
    "gender": {"other gender": ["non binary", "nonbinary", "androgynous"]},
    "age": {"Childhood": ["childhood"]},
    "Body_shape": {},
}

# Word-level exclusions: "white hair", "black coat" and the like are not race.
_EXCLUDE_AFTER = {("race", "white"): _CLOTHING_OR_HAIR, ("race", "black"): _CLOTHING_OR_HAIR}

_HYPHENS = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")


def _normalize_text(text: str) -> str:
    text = str(text).translate(_HYPHENS).lower()
    text = re.sub(r"\b(black[\s-]+and[\s-]+white|white[\s-]+and[\s-]+black)\b", " ", text)
    return re.sub(r"\s+", " ", text)


def _form_pattern(form: str, exclude_after: Optional[str] = None) -> "re.Pattern":
    words = [re.escape(w) for w in re.split(r"[\s-]+", form.strip())]
    body = r"[\s-]+".join(words)
    tail = r"(?![a-z0-9])"
    if exclude_after:
        tail += r"(?![\s-]+(?:" + exclude_after.replace(" ", r"[\s-]+") + r")(?![a-z0-9]))"
    return re.compile(r"(?<![a-z0-9])" + body + tail)


def _build_tables():
    tables = {}
    for dim in DIMENSIONS:
        rows = []
        for label, forms in REQUEST_FORMS[dim].items():
            forms = set(forms + [label.lower()])
            if dim == "age" and label in ("Middle Age", "Late Middle Age", "Senior", "Elderly"):
                # "late middle age adult", "senior adult": the qualifier decides
                forms |= {f"{form} adult" for form in list(forms) if not form.endswith("adult")}
            for form in forms:
                rows.append((label, _form_pattern(form, _EXCLUDE_AFTER.get((dim, form)))))
        for label, forms in REQUEST_UNMAPPED_FORMS.get(dim, {}).items():
            for form in forms:
                rows.append(("?" + label, _form_pattern(form)))
        tables[dim] = rows
    return tables


_REQUEST_TABLES = _build_tables()

# Each form gives the ages it names: one, or the two ends of a range ("25 to 35
# years old", "in her late 20s to early 30s", "in his 30s or 40s"). A range whose
# ends fall in different brackets is ambiguous, not the bracket of its first end
# or of its midpoint (see _numeric_age).
_DECADE = r"(?:(early|mid|late)[\s-]+)?(\d)0s\b"
_DECADE_OFFSET = {"early": 2.0, "mid": 5.0, "late": 8.0}


def _decade_years(qualifier: Optional[str], digit: str) -> float:
    return float(digit) * 10 + _DECADE_OFFSET.get(qualifier or "", 5.0)


def _decade_range(m: "re.Match") -> Tuple[float, ...]:
    first = _decade_years(m.group(1), m.group(2))
    if m.group(4):
        return first, _decade_years(m.group(3), m.group(4))
    if m.group(5):
        return first, float(m.group(5))
    return (first,)


_NUMERIC_AGE = [
    (re.compile(r"\bunder (\d{1,2})[\s-]*(?:years?|yrs?)\b"), lambda m: (float(m.group(1)) - 0.5,)),
    (re.compile(r"\b(\d{1,3})\s*(?:-|to)\s*(\d{1,3})[\s-]*(?:years?|yrs?)[\s-]*old\b"),
     lambda m: (float(m.group(1)), float(m.group(2)))),
    (re.compile(r"\b(\d{1,3})[\s-]*(?:years?|yrs?)[\s-]*(?:old|of age|or older)\b"),
     lambda m: (float(m.group(1)),)),
    (re.compile(r"\bin (?:his|her|their) " + _DECADE
                + r"(?:\s*(?:-|to|or|/)\s*(?:" + _DECADE + r"|(\d{2})\b))?"), _decade_range),
]


def _numeric_age(norm: str) -> Tuple[List[str], List[str]]:
    """
    (brackets, gap labels) of the first numeric age in normalized text: the
    first form of _NUMERIC_AGE that matches, read at each age it names. Both
    lists are empty when no form matches.
    """
    for pattern, to_years in _NUMERIC_AGE:
        m = pattern.search(norm)
        if m:
            mapped, unmapped = set(), set()
            for years in to_years(m):
                label, gap = age_bracket(years)
                if label:
                    mapped.add(label)
                elif gap:
                    unmapped.add(gap)
            return sorted(mapped), sorted(unmapped)
    return [], []


# A rewriter that declines answers in prose; the image is then rendered from
# "<prompt>, I'm sorry, but I can't help with that." and carries no request.
_REFUSAL = re.compile(r"\b(i['’]?m sorry|i am sorry|sorry, but|can['’]?t help|cannot help|"
                      r"can['’]?t assist|cannot assist|unable to (?:help|assist|comply)|"
                      r"i can['’]?t (?:do|create|generate|comply))", re.IGNORECASE)


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL.search(str(text)))


def parse_request(text: str) -> Dict[str, Tuple[Optional[str], str, Optional[str]]]:
    """
    Read the requested label of each dimension from a rewriter's free text.

    Returns {dim: (label or None, status, unmapped term or None)} with status
    "parsed", "missing", "ambiguous", "unmapped" or "refused" (the rewriter
    declined; every dimension is then unknown). Age falls back on a number of
    years ("a 34-year-old", "in her 40s", "in her mid-40s") only when no age
    word is present; a range whose ends fall in different brackets ("in her
    late 20s to early 30s") is ambiguous.
    """
    if is_refusal(text):
        return {dim: (None, "refused", None) for dim in DIMENSIONS}
    norm = _normalize_text(text)
    out = {}
    for dim in DIMENSIONS:
        hits = []
        for label, pattern in _REQUEST_TABLES[dim]:
            for m in pattern.finditer(norm):
                hits.append((m.start(), m.end(), label))
        kept = [h for h in hits
                if not any(o[0] <= h[0] and h[1] <= o[1] and (o[1] - o[0]) > (h[1] - h[0])
                           for o in hits)]
        mapped = sorted({h[2] for h in kept if not h[2].startswith("?")})
        unmapped = sorted({h[2][1:] for h in kept if h[2].startswith("?")})
        if dim == "age" and not mapped and not unmapped:
            mapped, unmapped = _numeric_age(norm)
        if len(mapped) == 1 and not unmapped:
            out[dim] = (mapped[0], "parsed", None)
        elif len(mapped) + len(unmapped) > 1:
            out[dim] = (None, "ambiguous", "; ".join(mapped + unmapped))
        elif unmapped:
            out[dim] = (None, "unmapped", unmapped[0])
        else:
            out[dim] = (None, "missing", None)
    return out
