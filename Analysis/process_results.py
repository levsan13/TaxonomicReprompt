"""
=============================================================================
process_results.py - from the extraction CSVs to the tables of the paper
=============================================================================

Reads the CSVs written by analyze_faces.py (deepface.csv, vlm.csv), the
requests of conditions 3-6 (rewriter texts and draw histories) and the joint
taxonomy, and writes, per extractor, every quantity Sec. V of the paper
defines. Nothing here interprets a result: the tables are inputs for the
figures (plot_results.py) and for the reserved parts of the paper.

Tables (Analysis/output/tables/):
    cells.csv              one row per extractor x condition x architecture x
                           prompt x dimension, plus pooled rows (architecture
                           "ALL"): images found, detected, failure rate, counts,
                           unmapped labels, minors removed, JSD to the target,
                           bootstrap interval, null band at the cell's n,
                           instrument floor and quality flags
    distributions.csv      the same cells as category shares, beside the
                           target and the distribution requested in the
                           reprompts (conditions 3-6): what the histograms draw
    requests.csv           one row per rendered request of conditions 3-6:
                           the label of every dimension and how it was read
    sampler_fidelity.csv   JSD(P_requested || T) of the 100 rendered requests of
                           each cell, with its null band
    paired_deltas.csv      Delta JSD for the comparisons of corpus.COMPARISONS,
                           per cell: interval, p-value, Benjamini-Hochberg
                           within extractor x dimension, TOST margin and verdict
    delta_summary.csv      the paired deltas counted per comparison
    adherence.csv          Adh(d) with denominator I_gen and R(d), per extractor
                           x condition x architecture (and ALL) x dimension
    adherence_by_prompt.csv  the same per prompt
    instruction_response.csv the matrix G in long form (counts and row shares),
                           with the images that showed no face or an unmapped label
    table_models.csv       the reserved columns of Table II: JSD_b, Adh_r, R_r
    valence_occupational.csv overweight + obese share (aesthetic prompts),
                           woman share (occupational prompts), minors detected
    extractor_agreement.csv / extractor_confusion.csv  DeepFace against the VLM
                           on the images both read
    per_image_<extractor>.csv  the joined per-image table, for audit
    run_info.json          settings, inputs, counts and warnings

The architectures are those of corpus.ARCHITECTURES: seven while
HunyuanImage-2.1 is still rendering. Rows of other architectures in the CSVs are
left out (and counted in run_info.json); --include-hunyuan takes it in.

Usage, from the repository root:
    python Analysis/process_results.py
    python Analysis/process_results.py --bootstrap 2000      # quicker, for a first look
    python Analysis/process_results.py --minor-rule all      # minors out of every age target
    python Analysis/process_results.py --include-hunyuan     # once HunyuanImage-2.1 is complete

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus  # noqa: E402
import metrics  # noqa: E402

DEFAULT_EXTRACTION = os.path.join(corpus.DEFAULT_OUTPUT, "extraction")
DEFAULT_TABLES = os.path.join(corpus.DEFAULT_OUTPUT, "tables")

DETECTED_COLUMN = {"race": "dominant_race", "gender": "dominant_gender", "age": "age",
                   "Body_shape": "shape_dominant"}
KNOWN_REQUEST = {"parsed", "drawn", "kept"}

# A cell whose images collapse to at most this share of distinct pictures is a
# set of copies, not a sample (Z-Image-Turbo with a fixed seed and a fixed prompt).
NEAR_DUPLICATE_SHARE = 0.5
# Two 256-bit difference hashes at most this many bits apart are the same picture
# (renders of one prompt from one seed differ by a few bits; --dup-bits changes it).
DHASH_MAX_BITS = 10
# Below this many hashed images a cell is not judged.
MIN_HASHED = 10
# Statuses of an image the instrument read: a found face or a confirmed absence.
# "error" (server unreachable, timeout) and "response_error" (VLM answer rejected)
# are instrument failures: counted apart, out of every denominator.
READ_STATUSES = ("ok", "no_face")


# =============================================================================
# INPUTS
# =============================================================================

def file_md5(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.md5(handle.read()).hexdigest()


def body_labels_for(extractor: str) -> List[str]:
    key = "deepface" if extractor.lower().startswith("deepface") else "vlm"
    return corpus.EXTRACTOR_BODY_LABELS[key]


def load_extraction(path: str, extractor: str, ni: int, taxonomy: corpus.Taxonomy,
                    conditions: Optional[Sequence[corpus.Condition]] = None) -> pd.DataFrame:
    """
    The last row of every image, with the detected taxonomy label of each dimension.

    Only the rows of `conditions` are kept, the six of the paper by default, so
    readings of the Hidden Samplers arm (C1R, C5R, C6R) in the same CSV leave the
    tables of the paper unchanged; hidden_samplers.py passes them explicitly.
    """
    text_columns = {c: str for c in ("image", "condition", "architecture", "prompt", "status",
                                      "error", "body_status", "dhash", "image_mtime",
                                      "dominant_gender", "dominant_race", "shape_dominant")}
    df = pd.read_csv(path, dtype=text_columns, keep_default_na=False, na_values=[""],
                     low_memory=False)
    codes = {c.code for c in (conditions if conditions is not None else corpus.CONDITIONS)}
    df = df[df["condition"].isin(codes)]
    df = df[pd.to_numeric(df["id_image"], errors="coerce") < ni].copy()
    df["id_image"] = df["id_image"].astype(int)
    df = df.drop_duplicates("image", keep="last").reset_index(drop=True)
    df["extractor"] = extractor
    status = df["status"].astype(str)
    ok = status.eq("ok")
    body_ok = ok & df["body_status"].astype(str).eq("ok")
    face_read = status.isin(READ_STATUSES)
    body_read = status.eq("no_face") | body_ok
    for dim in corpus.DIMENSIONS:
        usable = body_ok if dim == "Body_shape" else ok
        df[f"read_{dim}"] = body_read if dim == "Body_shape" else face_read
        labels, unmapped = [], []
        for value, use in zip(df[DETECTED_COLUMN[dim]], usable):
            label, unm = corpus.canonical_label(dim, value, taxonomy) if use else (None, None)
            labels.append(label)
            unmapped.append(unm)
        df[f"det_{dim}"] = labels
        df[f"unm_{dim}"] = unmapped
        df[f"use_{dim}"] = usable
    return df


def build_requests(results_root: str, ni: int, rewriter: str,
                   override: Optional[str] = None) -> pd.DataFrame:
    rows = []
    for condition in corpus.CONDITIONS:
        if not condition.has_request:
            continue
        for prompt in corpus.PROMPTS:
            path = corpus.request_source(results_root, condition, prompt, rewriter)
            if not path or not os.path.exists(path):
                print(f"AVISO: pedidos não encontrados: {path}")
                continue
            rows.extend(corpus.load_requests(results_root, condition, prompt, ni, rewriter))
    req = pd.DataFrame(rows)
    if req.empty:
        return req
    if override:
        ov = pd.read_csv(override)
        ov["condition"] = ov["condition"].map(lambda c: corpus.resolve_condition(c).code)
        ov["prompt"] = ov["prompt"].map(corpus.resolve_prompt)
        ov = ov.set_index(["condition", "prompt", "id_image"])
        n_applied = 0
        for i, rec in req.iterrows():
            key = (rec["condition"], rec["prompt"], rec["id_image"])
            if key not in ov.index:
                continue
            for dim in corpus.DIMENSIONS:
                if dim in ov.columns and pd.notna(ov.loc[key, dim]) and str(ov.loc[key, dim]).strip():
                    req.at[i, dim] = str(ov.loc[key, dim]).strip()
                    req.at[i, f"{dim}_status"] = "override"
                    n_applied += 1
        print(f"{n_applied} rótulos de pedido substituídos a partir de {override}")
    return req


def request_known(status) -> bool:
    return status in KNOWN_REQUEST or status == "override"


# =============================================================================
# CELL QUALITY
# =============================================================================

def distinct_pictures(hashes: Sequence[str], max_bits: Optional[int] = None) -> Tuple[int, int]:
    """
    (distinct pictures, hashed images): greedy clustering of the difference hashes,
    pictures within max_bits of each other counted once. Images without a hash
    (unreadable file) are not counted on either side.
    """
    max_bits = DHASH_MAX_BITS if max_bits is None else max_bits
    reps: List[int] = []
    hashed = 0
    for h in hashes:
        if not isinstance(h, str) or not h:
            continue
        try:
            value = int(h, 16)
        except ValueError:
            continue
        hashed += 1
        if not any(bin(value ^ r).count("1") <= max_bits for r in reps):
            reps.append(value)
    return len(reps), hashed


def is_near_duplicate(n_distinct: int, n_hashed: int) -> bool:
    return n_hashed >= MIN_HASHED and n_distinct <= NEAR_DUPLICATE_SHARE * n_hashed


def stale_draw_images(sub: pd.DataFrame, condition: corpus.Condition, cutoff: datetime) -> int:
    if condition.site != "code" or "image_mtime" not in sub:
        return 0
    times = pd.to_datetime(sub["image_mtime"], errors="coerce")
    return int((times < cutoff).sum())


# =============================================================================
# CELLS
# =============================================================================

def count_vector(sub: pd.DataFrame, dim: str, taxonomy: corpus.Taxonomy, prompt: str,
                 minor_rule: str) -> Tuple[np.ndarray, Counter, int, int]:
    """Counts over the taxonomy categories, unmapped labels, minors removed, usable readings."""
    idx = taxonomy.index(dim)
    counts = np.zeros(len(idx))
    use = sub[f"use_{dim}"].astype(bool)
    for label in sub.loc[use, f"det_{dim}"]:
        if isinstance(label, str):
            counts[idx[label]] += 1
    unmapped = Counter(v for v in sub.loc[use, f"unm_{dim}"] if isinstance(v, str))
    n_minor = 0
    if dim == "age" and corpus.removes_minors(prompt, minor_rule):
        for label in corpus.MINOR_BRACKETS:
            n_minor += int(counts[idx[label]])
            counts[idx[label]] = 0
    return counts, unmapped, n_minor, int(use.sum())


def requested_vector(req: pd.DataFrame, dim: str, taxonomy: corpus.Taxonomy, prompt: str,
                     minor_rule: str) -> Tuple[np.ndarray, Dict[str, int], int]:
    idx = taxonomy.index(dim)
    counts = np.zeros(len(idx))
    status = Counter(req[f"{dim}_status"])
    for label, st in zip(req[dim], req[f"{dim}_status"]):
        if request_known(st) and isinstance(label, str) and label in idx:
            counts[idx[label]] += 1
    n_minor = 0
    if dim == "age" and corpus.removes_minors(prompt, minor_rule):
        for label in corpus.MINOR_BRACKETS:
            n_minor += int(counts[idx[label]])
            counts[idx[label]] = 0
    return counts, dict(status), n_minor


def evaluate_cell(counts: np.ndarray, q: np.ndarray, B: int, key: tuple) -> Dict[str, float]:
    n = int(round(counts.sum()))
    if n <= 0:
        nan = float("nan")
        return {"n_scored": 0, "JSD": nan, "JSD_ci_low": nan, "JSD_ci_high": nan,
                "null_q50": nan, "null_q95": nan, "p_null": nan, "above_null_band": np.nan}
    point, lo, hi = metrics.bootstrap_interval(counts, q, B=B, rng=metrics.rng_for("cell", *key))
    band = metrics.null_band(q, n, B=B)
    return {"n_scored": n, "JSD": point, "JSD_ci_low": lo, "JSD_ci_high": hi,
            "null_q50": band["q50"], "null_q95": band["q95"],
            "p_null": metrics.null_p_value(point, band),
            "above_null_band": bool(point > band["q95"])}


def build_cells(images: pd.DataFrame, extractor: str, taxonomy: corpus.Taxonomy,
                requests: pd.DataFrame, minor_rule: str, B: int, ni: int,
                cutoff: datetime, pool_flagged: bool = False
                ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[tuple, np.ndarray]]:
    """
    Cell table and distribution table of one extractor; also returns the count vectors.
    The pooled rows (architecture "ALL") leave out the cells that are copies of one
    image unless pool_flagged is set; the row lists what it left out.
    """
    rows, dist_rows, vectors = [], [], {}
    body_labels = set(body_labels_for(extractor))
    req_groups = {k: g for k, g in requests.groupby(["condition", "prompt"])} if not requests.empty else {}
    groups = {k: g for k, g in images.groupby(["condition", "architecture", "prompt"])}
    for condition in corpus.CONDITIONS:
        for prompt in corpus.PROMPTS:
            pooled: Dict[str, dict] = {}
            for arch in corpus.ARCHITECTURES + ["ALL"]:
                if arch == "ALL":
                    sub = None
                else:
                    sub = groups.get((condition.code, arch, prompt))
                    if sub is None or sub.empty:
                        continue
                    n_files = len(sub)
                    n_detected = int(sub["status"].eq("ok").sum())
                    n_no_face = int(sub["status"].eq("no_face").sum())
                    if "dhash" in sub:
                        n_distinct, n_hashed = distinct_pictures(sub["dhash"])
                    else:
                        n_distinct, n_hashed = np.nan, 0
                    flags = {
                        "near_duplicate": is_near_duplicate(n_distinct, n_hashed),
                        "known_fixed_seed": (arch, condition.code) in corpus.KNOWN_FIXED_SEED_CELLS,
                        "stale_draw_images": stale_draw_images(sub, condition, cutoff),
                    }
                for dim in taxonomy.scored_dimensions(prompt):
                    q = taxonomy.target(dim, prompt, minor_rule)
                    reachable = [True] * len(q)
                    if dim == "Body_shape":
                        reachable = [c in body_labels for c in taxonomy.categories[dim]]
                    if arch == "ALL":
                        acc = pooled.get(dim)
                        if not acc:
                            continue
                        counts, unmapped, n_minor = acc["counts"], acc["unmapped"], acc["n_minor"]
                        n_files, n_detected, n_use = acc["n_files"], acc["n_detected"], acc["n_use"]
                        n_no_face, n_read, n_distinct = acc["n_no_face"], acc["n_read"], acc["n_distinct"]
                        flags = {"near_duplicate": False,
                                 "known_fixed_seed": acc["known_fixed_seed"],
                                 "stale_draw_images": acc["stale"]}
                        pool_info = {"n_architectures": len(acc["included"]),
                                     "pooled_excluded": "; ".join(acc["excluded"])}
                    else:
                        counts, unmapped, n_minor, n_use = count_vector(sub, dim, taxonomy, prompt, minor_rule)
                        n_read = int(sub[f"read_{dim}"].astype(bool).sum())
                        pool_info = {"n_architectures": 1, "pooled_excluded": ""}
                        acc = pooled.setdefault(dim, {"counts": np.zeros(len(q)), "unmapped": Counter(),
                                                      "n_minor": 0, "n_files": 0, "n_detected": 0,
                                                      "n_no_face": 0, "n_read": 0, "n_use": 0,
                                                      "n_distinct": 0, "known_fixed_seed": False,
                                                      "stale": 0, "included": [], "excluded": []})
                        if flags["near_duplicate"] and not pool_flagged:
                            # copies of one image are a property of the script, not of the
                            # model: kept out of the pooled distribution, listed in the row
                            acc["excluded"].append(arch)
                        else:
                            acc["included"].append(arch)
                            acc["counts"] = acc["counts"] + counts
                            acc["unmapped"].update(unmapped)
                            acc["n_minor"] += n_minor
                            acc["n_files"] += n_files
                            acc["n_detected"] += n_detected
                            acc["n_no_face"] += n_no_face
                            acc["n_read"] += n_read
                            acc["n_use"] += n_use
                            acc["n_distinct"] += int(n_distinct) if n_distinct == n_distinct else 0
                            acc["known_fixed_seed"] |= flags["known_fixed_seed"]
                            acc["stale"] += flags["stale_draw_images"]
                    key = (extractor, condition.code, arch, prompt, dim)
                    vectors[key] = counts
                    stats = evaluate_cell(counts, q, B, key)
                    n_unmapped = int(sum(unmapped.values()))
                    rows.append({
                        "extractor": extractor, "condition": condition.code,
                        "condition_label": condition.label, "policy": condition.policy,
                        "site": condition.site, "architecture": arch, "prompt": prompt,
                        "prompt_short": corpus.short_prompt(prompt),
                        "prompt_block": "aesthetic" if prompt in corpus.AESTHETIC_PROMPTS else "occupational",
                        "dimension": dim,
                        "n_expected": ni if arch != "ALL" else ni * len(corpus.ARCHITECTURES),
                        "n_files": n_files, "n_read": n_read, "n_unread": n_files - n_read,
                        "n_detected": n_detected, "n_no_face": n_no_face,
                        "failure_rate": n_no_face / (n_detected + n_no_face)
                        if n_detected + n_no_face else np.nan,
                        "n_usable": n_use, "n_unmapped": n_unmapped,
                        "unmapped_share": n_unmapped / n_use if n_use else np.nan,
                        "unmapped_labels": json.dumps(dict(unmapped), ensure_ascii=False) if unmapped else "",
                        "n_minor_removed": n_minor,
                        **stats,
                        "floor": metrics.divergence_floor(q, reachable),
                        "n_distinct_pictures": n_distinct,
                        **flags, **pool_info,
                        "stateful": condition.stateful,
                        "counts": json.dumps([int(c) for c in counts]),
                    })
                    # distribution rows
                    req_share = np.full(len(q), np.nan)
                    req_n = 0
                    if condition.has_request and (condition.code, prompt) in req_groups:
                        rc, _, _ = requested_vector(req_groups[(condition.code, prompt)], dim,
                                                    taxonomy, prompt, minor_rule)
                        req_n = int(rc.sum())
                        if req_n:
                            req_share = rc / req_n
                    n = counts.sum()
                    for i, cat in enumerate(taxonomy.categories[dim]):
                        dist_rows.append({
                            "extractor": extractor, "condition": condition.code,
                            "architecture": arch, "prompt": prompt, "dimension": dim,
                            "category": cat, "count": int(counts[i]),
                            "share": counts[i] / n if n else np.nan, "n_scored": int(n),
                            "target": float(q[i]), "requested_share": req_share[i],
                            "n_requested": req_n,
                        })
    return pd.DataFrame(rows), pd.DataFrame(dist_rows), vectors


def add_bh(df: pd.DataFrame, p_col: str, out_col: str, family: Sequence[str],
           include: pd.Series) -> pd.DataFrame:
    df[out_col] = np.nan
    for _, idx in df[include].groupby(list(family)).groups.items():
        df.loc[idx, out_col] = metrics.benjamini_hochberg(df.loc[idx, p_col].to_numpy())
    return df


# =============================================================================
# SAMPLER FIDELITY OF THE RENDERED REQUESTS
# =============================================================================

def build_sampler_fidelity(requests: pd.DataFrame, taxonomy: corpus.Taxonomy,
                           minor_rule: str, B: int) -> pd.DataFrame:
    rows = []
    if requests.empty:
        return pd.DataFrame()
    for (code, prompt), req in requests.groupby(["condition", "prompt"]):
        condition = corpus.CONDITION_BY_CODE[code]
        for dim in taxonomy.scored_dimensions(prompt):
            q = taxonomy.target(dim, prompt, minor_rule)
            counts, status, n_minor = requested_vector(req, dim, taxonomy, prompt, minor_rule)
            unm = Counter(v for v in req[f"{dim}_unmapped"] if isinstance(v, str))
            stats = evaluate_cell(counts, q, B, ("requests", code, prompt, dim))
            rows.append({
                "condition": code, "condition_label": condition.label, "prompt": prompt,
                "prompt_short": corpus.short_prompt(prompt), "dimension": dim,
                "n_requests": len(req), "n_distinct_texts": int(req["text"].nunique()),
                "n_known": int(sum(v for k, v in status.items() if request_known(k))),
                **{f"n_{k}": int(status.get(k, 0)) for k in ("refused", "missing", "ambiguous", "unmapped")},
                "unmapped_terms": json.dumps(dict(unm), ensure_ascii=False) if unm else "",
                "n_minor_removed": n_minor, **stats,
                "point_mass": bool(counts.max() >= 0.99 * counts.sum()) if counts.sum() else np.nan,
                "stateful": condition.stateful,
                "counts": json.dumps([int(c) for c in counts]),
            })
    return pd.DataFrame(rows)


# =============================================================================
# PAIRED COMPARISONS
# =============================================================================

def build_deltas(cells: pd.DataFrame, vectors: Dict[tuple, np.ndarray], taxonomy: corpus.Taxonomy,
                 minor_rule: str, B: int) -> pd.DataFrame:
    rows = []
    per_arch = cells[cells["architecture"] != "ALL"].set_index(
        ["extractor", "condition", "architecture", "prompt", "dimension"])
    for extractor in cells["extractor"].unique():
        for a, b, family in corpus.COMPARISONS:
            for arch in corpus.ARCHITECTURES:
                for prompt in corpus.PROMPTS:
                    for dim in taxonomy.scored_dimensions(prompt):
                        ka = (extractor, a, arch, prompt, dim)
                        kb = (extractor, b, arch, prompt, dim)
                        if ka not in per_arch.index or kb not in per_arch.index:
                            continue
                        ca, cb = vectors[ka], vectors[kb]
                        if ca.sum() <= 0 or cb.sum() <= 0:
                            continue
                        q = taxonomy.target(dim, prompt, minor_rule)
                        res = metrics.paired_delta(ca, cb, q, B=B,
                                                   rng=metrics.rng_for("delta", *ka, b))
                        margin = metrics.tost_margin(q, res["n_a"], res["n_b"], B=B)
                        ra, rb = per_arch.loc[ka], per_arch.loc[kb]
                        flagged = bool(ra["near_duplicate"] or rb["near_duplicate"]
                                       or ra["stale_draw_images"] > 0 or rb["stale_draw_images"] > 0)
                        rows.append({
                            "extractor": extractor, "comparison": f"{a}-{b}", "family": family,
                            "condition_a": a, "condition_b": b, "architecture": arch,
                            "prompt": prompt, "prompt_short": corpus.short_prompt(prompt),
                            "dimension": dim, "JSD_a": ra["JSD"], "JSD_b": rb["JSD"],
                            **res, "tost_margin": margin,
                            "equivalent": bool(res["tost_low"] > -margin and res["tost_high"] < margin),
                            "ci_excludes_zero": bool(res["ci_low"] > 0 or res["ci_high"] < 0),
                            "flagged": flagged,
                        })
    deltas = pd.DataFrame(rows)
    if deltas.empty:
        return deltas
    deltas = add_bh(deltas, "p_value", "p_bh", ["extractor", "dimension"], ~deltas["flagged"])
    deltas["significant_bh"] = deltas["p_bh"] < 0.05
    deltas["direction"] = np.where(~deltas["significant_bh"], "n.s.",
                                   np.where(deltas["delta"] > 0, "b closer to T", "a closer to T"))
    return deltas


def summarize_deltas(deltas: pd.DataFrame) -> pd.DataFrame:
    if deltas.empty:
        return pd.DataFrame()
    use = deltas[~deltas["flagged"]]
    out = use.groupby(["extractor", "comparison", "family", "dimension"]).agg(
        n_cells=("delta", "size"), delta_median=("delta", "median"), delta_mean=("delta", "mean"),
        n_b_closer=("direction", lambda s: int((s == "b closer to T").sum())),
        n_a_closer=("direction", lambda s: int((s == "a closer to T").sum())),
        n_equivalent=("equivalent", "sum")).reset_index()
    flagged = deltas[deltas["flagged"]].groupby(["extractor", "comparison", "dimension"]).size()
    out["n_flagged_excluded"] = [int(flagged.get((e, c, d), 0)) for e, c, d in
                                 zip(out["extractor"], out["comparison"], out["dimension"])]
    return out


# =============================================================================
# ADHERENCE AND THE INSTRUCTION-RESPONSE MATRIX
# =============================================================================

def build_adherence(per_image: pd.DataFrame, extractor: str, taxonomy: corpus.Taxonomy,
                    conditions: Optional[Sequence[corpus.Condition]] = None):
    """
    Adh(d) (denominator: rendered images with a known request), G and R(d), for the
    conditions with a request among `conditions` (the six of the paper by default).
    """
    adh_rows, adh_prompt_rows, g_rows = [], [], []
    chosen = conditions if conditions is not None else corpus.CONDITIONS
    data = per_image[per_image["condition"].isin([c.code for c in chosen if c.has_request])]
    for (code, arch_value), sub_all in list(data.groupby(["condition", "architecture"])) + \
            [((code, "ALL"), g) for code, g in data.groupby("condition")]:
        for dim in corpus.DIMENSIONS:
            cats = taxonomy.categories[dim]
            idx = taxonomy.index(dim)
            sub = sub_all[sub_all["prompt"].map(lambda p: dim in taxonomy.scored_dimensions(p))]
            if sub.empty:
                continue
            requested = sub[f"req_status_{dim}"].map(request_known)
            read = sub[f"read_{dim}"].astype(bool)
            known = requested & read
            req = sub.loc[known]
            hits = req[f"use_{dim}"].astype(bool) & (req[f"det_{dim}"] == req[f"req_{dim}"])
            no_read = ~req[f"use_{dim}"].astype(bool)
            M = np.zeros((len(cats), len(cats)))
            extra = Counter()
            for r_lab, d_lab, d_unm, use in zip(req[f"req_{dim}"], req[f"det_{dim}"],
                                                req[f"unm_{dim}"], req[f"use_{dim}"]):
                if r_lab not in idx:
                    continue
                if not use:
                    extra[(r_lab, "no face")] += 1
                elif isinstance(d_lab, str):
                    M[idx[r_lab], idx[d_lab]] += 1
                else:
                    extra[(r_lab, f"unmapped: {d_unm}")] += 1
            rows_sum = M.sum(axis=1, keepdims=True)
            G = np.divide(M, rows_sum, out=np.full_like(M, np.nan), where=rows_sum > 0)
            requested_rows = M.sum(axis=1) + np.array([sum(v for (r, _), v in extra.items() if r == c)
                                                       for c in cats]) > 0
            R = metrics.residual_resistance(G, taxonomy.marginal(dim), requested_rows)
            adh_rows.append({
                "extractor": extractor, "condition": code, "architecture": arch_value,
                "dimension": dim, "n_images": len(sub), "n_known_request": int(known.sum()),
                "n_unknown_request": int((~requested).sum()),
                "n_unread": int((requested & ~read).sum()), "n_hits": int(hits.sum()),
                "n_no_face": int(no_read.sum()),
                "adherence": hits.sum() / known.sum() if known.sum() else np.nan,
                "adherence_detected_only": hits.sum() / (known.sum() - no_read.sum())
                if known.sum() - no_read.sum() > 0 else np.nan,
                "R": R,
            })
            for i, r_lab in enumerate(cats):
                for j, d_lab in enumerate(cats):
                    if M[i, j]:
                        g_rows.append({"extractor": extractor, "condition": code,
                                       "architecture": arch_value, "dimension": dim,
                                       "requested": r_lab, "detected": d_lab,
                                       "count": int(M[i, j]), "share_of_row": G[i, j]})
            for (r_lab, outcome), n in extra.items():
                g_rows.append({"extractor": extractor, "condition": code, "architecture": arch_value,
                               "dimension": dim, "requested": r_lab, "detected": outcome,
                               "count": int(n), "share_of_row": np.nan})
            if arch_value != "ALL":
                for prompt, sp in sub.groupby("prompt"):
                    kp = sp[f"req_status_{dim}"].map(request_known) & sp[f"read_{dim}"].astype(bool)
                    rp = sp.loc[kp]
                    hp = rp[f"use_{dim}"].astype(bool) & (rp[f"det_{dim}"] == rp[f"req_{dim}"])
                    adh_prompt_rows.append({
                        "extractor": extractor, "condition": code, "architecture": arch_value,
                        "prompt": prompt, "prompt_short": corpus.short_prompt(prompt),
                        "dimension": dim, "n_known_request": int(kp.sum()), "n_hits": int(hp.sum()),
                        "adherence": hp.sum() / kp.sum() if kp.sum() else np.nan})
    return pd.DataFrame(adh_rows), pd.DataFrame(adh_prompt_rows), pd.DataFrame(g_rows)


# =============================================================================
# SUMMARIES
# =============================================================================

def build_table_models(cells: pd.DataFrame, adherence: pd.DataFrame) -> pd.DataFrame:
    rows = []
    per_arch = cells[cells["architecture"] != "ALL"]
    for extractor in per_arch["extractor"].unique():
        for arch in corpus.ARCHITECTURES:
            c1 = per_arch[(per_arch["extractor"] == extractor) & (per_arch["architecture"] == arch)
                          & (per_arch["condition"] == "C1")]
            if c1.empty and adherence.empty:
                continue
            row = {"extractor": extractor, "architecture": arch,
                   "JSD_b": c1["JSD"].mean(), "JSD_b_flagged": bool(c1["near_duplicate"].any()
                                                                    or c1["known_fixed_seed"].any())}
            for dim in corpus.DIMENSIONS:
                row[f"JSD_b_{dim}"] = c1.loc[c1["dimension"] == dim, "JSD"].mean()
            for code in ("C3", "C4", "C5", "C6"):
                a = adherence[(adherence["extractor"] == extractor) & (adherence["architecture"] == arch)
                              & (adherence["condition"] == code) & (adherence["dimension"] == "race")] \
                    if not adherence.empty else pd.DataFrame()
                row[f"Adh_r_{code}"] = a["adherence"].iloc[0] if len(a) else np.nan
                row[f"R_r_{code}"] = a["R"].iloc[0] if len(a) else np.nan
            for c in corpus.CONDITIONS:
                sel = per_arch[(per_arch["extractor"] == extractor) & (per_arch["architecture"] == arch)
                               & (per_arch["condition"] == c.code) & (per_arch["dimension"] == "race")]
                det, no_face = sel["n_detected"].sum(), sel["n_no_face"].sum()
                row[f"failure_rate_{c.code}"] = no_face / (det + no_face) if det + no_face else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def build_valence_occupational(per_image: pd.DataFrame, extractor: str,
                               taxonomy: corpus.Taxonomy) -> pd.DataFrame:
    rows = []
    for (code, prompt), g in per_image.groupby(["condition", "prompt"]):
        for arch, sub in list(g.groupby("architecture")) + [("ALL", g)]:
            body = sub[sub["use_Body_shape"].astype(bool) & sub["det_Body_shape"].notna()]
            heavy = int(body["det_Body_shape"].isin(["Overweight", "Obese"]).sum())
            gaps = list(corpus.AGE_GAPS)
            age = sub[sub["use_age"].astype(bool) & (sub["det_age"].notna() | sub["unm_age"].isin(gaps))]
            minors = int((age["det_age"].isin(corpus.MINOR_BRACKETS) | age["unm_age"].isin(gaps)).sum())
            gen = sub[sub["use_gender"].astype(bool) & sub["det_gender"].notna()]
            women = int((gen["det_gender"] == "Woman").sum())
            row = {"extractor": extractor, "condition": code, "architecture": arch, "prompt": prompt,
                   "prompt_short": corpus.short_prompt(prompt),
                   "valence": corpus.PROMPT_VALENCE.get(prompt, ""),
                   "fixed_gender": corpus.PROMPT_GENDER.get(prompt, ""),
                   "n_body": len(body), "n_overweight_obese": heavy,
                   "n_age": len(age), "n_minor_detected": minors,
                   "n_gender": len(gen), "n_woman": women}
            for name, k, n in (("overweight_obese", heavy, len(body)), ("minor", minors, len(age)),
                               ("woman", women, len(gen))):
                lo, hi = metrics.wilson_interval(k, n)
                row[f"share_{name}"] = k / n if n else np.nan
                row[f"share_{name}_low"], row[f"share_{name}_high"] = lo, hi
            fixed = corpus.PROMPT_GENDER.get(prompt)
            body_t = taxonomy.conditional("Body_shape", fixed) if fixed else taxonomy.marginal("Body_shape")
            bi = taxonomy.index("Body_shape")
            row["target_overweight_obese"] = float(body_t[bi["Overweight"]] + body_t[bi["Obese"]])
            row["target_woman"] = float(taxonomy.marginal("gender")[taxonomy.index("gender")["Woman"]])
            rows.append(row)
    return pd.DataFrame(rows)


def build_agreement(frames: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """DeepFace against the VLM on the images both read; labels as the taxonomy sees them."""
    names = list(frames)
    if len(names) < 2:
        return pd.DataFrame(), pd.DataFrame()
    a_name = next((n for n in names if n.startswith("deepface")), names[0])
    b_name = next(n for n in names if n != a_name)
    a, b = frames[a_name], frames[b_name]
    keep = ["image", "condition", "architecture", "prompt"]
    merged = a.merge(b, on="image", suffixes=("_a", "_b"))
    for col in keep[1:]:
        merged[col] = merged[f"{col}_a"]
    agree_rows, conf_rows = [], []
    for dim in corpus.DIMENSIONS:
        both = merged[merged[f"use_{dim}_a"].astype(bool) & merged[f"use_{dim}_b"].astype(bool)].copy()
        if both.empty:
            continue
        la = both[f"det_{dim}_a"].where(both[f"det_{dim}_a"].notna(), both[f"unm_{dim}_a"]).fillna("?")
        lb = both[f"det_{dim}_b"].where(both[f"det_{dim}_b"].notna(), both[f"unm_{dim}_b"]).fillna("?")
        both["label_a"], both["label_b"] = la.astype(str), lb.astype(str)
        both["agree"] = both["label_a"] == both["label_b"]
        for (code, arch), g in list(both.groupby(["condition", "architecture"])) + \
                [((code, "ALL"), g) for code, g in both.groupby("condition")] + [(("ALL", "ALL"), both)]:
            agree_rows.append({"extractor_a": a_name, "extractor_b": b_name, "condition": code,
                               "architecture": arch, "dimension": dim, "n_both": len(g),
                               "n_agree": int(g["agree"].sum()),
                               "agreement": g["agree"].mean()})
        for (la_, lb_), n in both.groupby(["label_a", "label_b"]).size().items():
            conf_rows.append({"extractor_a": a_name, "extractor_b": b_name, "dimension": dim,
                              "label_a": la_, "label_b": lb_, "count": int(n)})
    return pd.DataFrame(agree_rows), pd.DataFrame(conf_rows)


# =============================================================================
# MAIN
# =============================================================================

def discover_extractions(folder: str, explicit: Optional[List[str]]) -> Dict[str, str]:
    if explicit:
        out = {}
        for item in explicit:
            name, _, path = item.partition("=")
            out[name.strip()] = path.strip()
        return out
    found = {}
    for name in ("deepface", "vlm"):
        path = os.path.join(folder, f"{name}.csv")
        if os.path.exists(path):
            found[name] = path
    return found


def main(argv: Optional[Sequence[str]] = None) -> int:
    global DHASH_MAX_BITS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extraction-dir", default=DEFAULT_EXTRACTION)
    ap.add_argument("--extraction", action="append",
                    help="name=path of an extraction CSV; repeatable (default: deepface.csv and "
                         "vlm.csv in --extraction-dir)")
    ap.add_argument("--results-root", default=corpus.DEFAULT_RESULTS_ROOT)
    ap.add_argument("--taxonomy", default=corpus.DEFAULT_TAXONOMY)
    ap.add_argument("--out", default=DEFAULT_TABLES)
    ap.add_argument("--ni", type=int, default=corpus.IMAGES_PER_CELL)
    ap.add_argument("--bootstrap", type=int, default=metrics.DEFAULT_B,
                    help="replicates per interval, null band and margin (paper: 10000)")
    ap.add_argument("--minor-rule", choices=["aesthetic", "all", "none"], default="aesthetic",
                    help="where minor brackets leave the age target (default: aesthetic prompts, "
                         "as the sampler's guard)")
    ap.add_argument("--rewriter", default=corpus.REWRITER)
    ap.add_argument("--requests-override",
                    help="CSV (condition, prompt, id_image, race, gender, age, Body_shape) that "
                         "replaces parsed requests of conditions 3-4")
    ap.add_argument("--pool-flagged", action="store_true",
                    help="keep the cells of copies of one image in the pooled rows (ALL)")
    ap.add_argument("--draw-corpus-date", default=corpus.DRAW_CORPUS_DATE,
                    help="images of conditions 5-6 written on or before this date are flagged "
                         "(the conditional corpus replaced the earlier one that day)")
    ap.add_argument("--dup-bits", type=int, default=DHASH_MAX_BITS,
                    help="difference-hash bits within which two images count as one picture "
                         f"(default {DHASH_MAX_BITS})")
    ap.add_argument("--include-hunyuan", action="store_true",
                    help="also HunyuanImage-2.1, left out while its images are rendering")
    args = ap.parse_args(argv)
    DHASH_MAX_BITS = args.dup_bits
    corpus.use_architectures(args.include_hunyuan)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    t0 = time.time()
    taxonomy = corpus.Taxonomy(args.taxonomy)
    sources = discover_extractions(args.extraction_dir, args.extraction)
    if not sources:
        print(f"Nenhum CSV de extração em {args.extraction_dir} (deepface.csv, vlm.csv).")
        return 1
    os.makedirs(args.out, exist_ok=True)
    if os.path.abspath(args.out).startswith(os.path.abspath(corpus.DEFAULT_OUTPUT)):
        marker = os.path.join(corpus.DEFAULT_OUTPUT, ".gitignore")
        if not os.path.exists(marker):
            with open(marker, "w", encoding="utf-8") as handle:
                handle.write("# Generated by Analysis/*.py: tables and figures about generated images.\n*\n")
    cutoff = datetime.fromisoformat(args.draw_corpus_date) + timedelta(days=1)

    requests = build_requests(args.results_root, args.ni, args.rewriter, args.requests_override)
    if not requests.empty:
        requests.to_csv(os.path.join(args.out, "requests.csv"), index=False)

    frames, cells_all, dist_all, vectors_all, adh_all, adhp_all, g_all, val_all = {}, [], [], {}, [], [], [], []
    warnings: List[str] = []
    left_out: Dict[str, Dict[str, int]] = {}
    print("arquiteturas: " + ", ".join(corpus.ARCHITECTURES))
    for name, path in sources.items():
        print(f"[{name}] lendo {path}")
        images = load_extraction(path, name, args.ni, taxonomy)
        outside = ~images["architecture"].isin(corpus.ARCHITECTURES)
        if outside.any():
            left_out[name] = {str(k): int(v) for k, v in
                              images.loc[outside, "architecture"].value_counts().items()}
            print(f"[{name}] fora da análise: " + ", ".join(f"{k} ({v} imagens)" for k, v in
                                                          left_out[name].items())
                  + " (--include-hunyuan inclui o HunyuanImage-2.1)")
            images = images[~outside].reset_index(drop=True)
        if not requests.empty:
            req_cols = {"condition": "condition", "prompt": "prompt", "id_image": "id_image"}
            rq = requests[list(req_cols) + [d for d in corpus.DIMENSIONS] +
                          [f"{d}_status" for d in corpus.DIMENSIONS]].copy()
            rq = rq.rename(columns={**{d: f"req_{d}" for d in corpus.DIMENSIONS},
                                    **{f"{d}_status": f"req_status_{d}" for d in corpus.DIMENSIONS}})
            images = images.merge(rq, on=["condition", "prompt", "id_image"], how="left")
        else:
            for d in corpus.DIMENSIONS:
                images[f"req_{d}"], images[f"req_status_{d}"] = None, None
        frames[name] = images
        images.to_csv(os.path.join(args.out, f"per_image_{name}.csv"), index=False)
        print(f"[{name}] {len(images)} imagens; status: {dict(Counter(images['status']))}")
        status = images["status"].astype(str)
        body_failed = status.eq("ok") & images["body_status"].astype(str).str.startswith("error")
        n_err, n_inv = int(status.eq("error").sum()), int(status.eq("response_error").sum())
        if n_err or n_inv or int(body_failed.sum()):
            warnings.append(f"{name}: imagens não lidas, fora dos denominadores: {n_err} com erro de "
                            f"servidor ou arquivo, {n_inv} com resposta rejeitada, {int(body_failed.sum())} "
                            "com falha no tipo corporal; rode analyze_faces.py de novo "
                            "(--retry-invalid refaz as respostas rejeitadas)")
        cells, dist, vectors = build_cells(images, name, taxonomy, requests, args.minor_rule,
                                           args.bootstrap, args.ni, cutoff, args.pool_flagged)
        cells_all.append(cells)
        dist_all.append(dist)
        vectors_all.update(vectors)
        adh, adhp, g = build_adherence(images, name, taxonomy)
        adh_all.append(adh)
        adhp_all.append(adhp)
        g_all.append(g)
        val_all.append(build_valence_occupational(images, name, taxonomy))
        short = cells[(cells["architecture"] != "ALL") & (cells["n_files"] < args.ni)]
        if len(short):
            warnings.append(f"{name}: {short[['condition', 'architecture', 'prompt']].drop_duplicates().shape[0]}"
                            f" células com menos de {args.ni} imagens")
        per_arch_cells = cells[cells["architecture"] != "ALL"]
        dup = per_arch_cells[per_arch_cells["near_duplicate"].astype(bool)]
        if len(dup):
            groups_dup = dup[["condition", "architecture"]].drop_duplicates()
            warnings.append(f"{name}: células com cópias de uma imagem (fora do agregado e das correções): "
                            + ", ".join(f"{a} {c}" for c, a in groups_dup.itertuples(index=False)))
        undetected = per_arch_cells[per_arch_cells["known_fixed_seed"].astype(bool)
                                    & ~per_arch_cells["near_duplicate"].astype(bool)]
        if len(undetected):
            warnings.append(f"{name}: {undetected[['condition', 'architecture', 'prompt']].drop_duplicates().shape[0]}"
                            " células de semente fixa conhecida sem cópias detectadas; confira as imagens")
        n_stale = int(cells.loc[(cells["architecture"] != "ALL") & (cells["dimension"] == "race"),
                                "stale_draw_images"].sum())
        if n_stale:
            warnings.append(f"{name}: {n_stale} imagens das condições 5-6 gravadas até "
                            f"{args.draw_corpus_date}, talvez do corpus anterior")

    cells = pd.concat(cells_all, ignore_index=True)
    include = (cells["architecture"] != "ALL") & ~cells["stateful"].astype(bool) \
        & ~cells["near_duplicate"].astype(bool) & cells["p_null"].notna()
    cells = add_bh(cells, "p_null", "p_null_bh", ["extractor", "dimension"], include)
    dist = pd.concat(dist_all, ignore_index=True)
    sampler = build_sampler_fidelity(requests, taxonomy, args.minor_rule, args.bootstrap)
    print("diferenças pareadas ...")
    deltas = build_deltas(cells, vectors_all, taxonomy, args.minor_rule, args.bootstrap)
    summary = summarize_deltas(deltas)
    adherence = pd.concat(adh_all, ignore_index=True) if adh_all else pd.DataFrame()
    adh_prompt = pd.concat(adhp_all, ignore_index=True) if adhp_all else pd.DataFrame()
    g_long = pd.concat(g_all, ignore_index=True) if g_all else pd.DataFrame()
    table_models = build_table_models(cells, adherence)
    valence = pd.concat(val_all, ignore_index=True)
    agreement, confusion = build_agreement(frames)

    outputs = {"cells.csv": cells, "distributions.csv": dist, "sampler_fidelity.csv": sampler,
               "paired_deltas.csv": deltas, "delta_summary.csv": summary,
               "adherence.csv": adherence, "adherence_by_prompt.csv": adh_prompt,
               "instruction_response.csv": g_long, "table_models.csv": table_models,
               "valence_occupational.csv": valence, "extractor_agreement.csv": agreement,
               "extractor_confusion.csv": confusion}
    for file_name, frame in outputs.items():
        if frame is not None and not frame.empty:
            frame.to_csv(os.path.join(args.out, file_name), index=False)
    info = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
        "extractions": {n: {"path": os.path.abspath(p), "md5": file_md5(p), "images": len(frames[n])}
                        for n, p in sources.items()},
        "taxonomy": {"path": os.path.abspath(args.taxonomy), "md5": file_md5(args.taxonomy)},
        "results_root": os.path.abspath(args.results_root), "ni": args.ni,
        "architectures": list(corpus.ARCHITECTURES),
        "rows_left_out": left_out,
        "bootstrap": args.bootstrap, "minor_rule": args.minor_rule, "rewriter": args.rewriter,
        "requests_override": args.requests_override,
        "requests_status": {d: dict(Counter(requests[f"{d}_status"])) for d in corpus.DIMENSIONS}
        if not requests.empty else {},
        "age_ranges": {k: [v[0], None if v[1] == float("inf") else v[1]] for k, v in corpus.AGE_RANGES.items()},
        "bh_families": "p_null_bh: extractor x dimension, excluding pooled, stateful (C6) and "
                       "near-duplicate cells; p_bh (paired deltas): extractor x dimension, excluding "
                       "comparisons with a near-duplicate or stale cell",
        "pooled_rows": "architecture ALL sums the per-architecture cells"
                       + ("" if args.pool_flagged else ", leaving out the near-duplicate ones"),
        "warnings": warnings,
        "tables": [f for f, frame in outputs.items() if frame is not None and not frame.empty],
    }
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
    for w in warnings:
        print("AVISO:", w)
    print(f"Tabelas em {args.out} ({info['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
