"""
=====================================================================================================
 Metrics for Representational Bias Evaluation in Generative Models
 module: bias_metrics.py  --  rewrite (v2)

 Authors: Sergio Levy, 2026
 Institution: Federal University of Ceará (UFC), Fortaleza, Ceará, Brazil
 Paper: TaxonomicReprompt: Auditably Mitigating Representational Bias in Text-to-Image
        Diffusion Models through Taxonomy-Guided Reprompting
=====================================================================================================

WHAT CHANGED RELATIVE TO v1 -- read this before reusing old numbers.

 1. Base-2 logarithms.  v1 called scipy's `jensenshannon` with its default base (e), so the
    metric was capped at sqrt(ln 2) = 0.8326, not at 1.0 as the paper claims.  Every JSD
    reported with v1 is the base-2 value scaled by 0.8326.  Relative comparisons are
    unaffected; absolute values are not.

 2. The target distribution is NEVER resampled.  v1 bootstrapped both P and T and compared
    the two resampled histograms.  T is a fixed normative reference, not a sample from the
    experiment, so resampling it injects variance the design does not contain.  The effect is
    not subtle: with observed counts EXACTLY equal to the target and n = 500, v1 returned a
    point estimate of 0.000 with a 95% CI of [0.011, 0.067] -- an interval that excludes its
    own point estimate.  Here the CI is built from JSD(P_boot || T) with T held fixed.

 3. Nothing is silently dropped.  v1's `evaluate_results` skipped any cell whose observed
    counts summed to zero, so a model/prompt combination in which no face was detected
    disappeared from the output entirely.  That is survivorship bias re-entering through the
    back door.  Here every cell is returned, carrying n_generated, n_detected and the failure
    rate, with JSD reported as NaN where it is undefined.

 4. Observed categories outside the taxonomy are reported, not discarded.  DeepFace emits
    `middle eastern`, which taxonomies_WHO.json does not contain; in the repository's own
    baseline CSVs that label accounts for ~10% of detections.  v1's count vectors were built
    from taxonomy keys, so that mass vanished without a trace.  `Taxonomy.align()` returns an
    explicit unmapped count and `strict=True` raises rather than proceeding.

 5. Categories that the classifier can never emit are flagged.  The body taxonomy declares
    `Athletic` (weight 0.05), but the body classifier has four classes and `Athletic` is not
    among them.  An unreachable target category places a permanent floor on the divergence
    for that dimension.  `Taxonomy.reachability_report()` surfaces this.

 6. Equations 3 and 4 of the paper are implemented (they were absent in v1), together with
    the classifier calibration.  Equation 4 is implemented as the instruction-response matrix
    G rather than as the scalar in the manuscript: JSD against a point mass collapses to a
    monotone function of the diagonal alone and cannot express the direction of the error,
    which is the quantity the paper claims to report.  See `AdherenceEvaluator`.

 7. `significance_test` (Mann-Whitney U on bootstrap samples + a CI-overlap boolean) is gone.
    Bootstrap sample size is a free parameter, so its p-value is meaningless, and overlapping
    intervals are not evidence of equivalence.  Use `paired_bootstrap_delta` for difference
    testing and `tost_equivalence` for equivalence claims, with `benjamini_hochberg` for
    multiplicity across the design.

-----------------------------------------------------------------------------------------------------
QUICK START

    from bias_metrics import Taxonomy, DivergenceEvaluator, AdherenceEvaluator

    tax = Taxonomy.from_json("taxonomies_WHO.json")
    print(tax.reachability_report({"race": DEEPFACE_RACE_LABELS}))     # check before measuring

    div = DivergenceEvaluator(tax)
    counts, unmapped = tax.align("race", df["dominant_race"])
    row = div.evaluate_cell("race", counts, n_generated=500)

    adh = AdherenceEvaluator(tax)
    G = adh.instruction_response_matrix("race", injected, detected)
    R = adh.residual_resistance("race", G)

-----------------------------------------------------------------------------------------------------
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import chisquare

__all__ = [
    "Taxonomy",
    "js_distance",
    "DivergenceEvaluator",
    "AdherenceEvaluator",
    "ClassifierCalibration",
    "paired_bootstrap_delta",
    "tost_equivalence",
    "benjamini_hochberg",
    "MINOR_AGE_BRACKETS",
    "AESTHETIC_MODIFIERS",
    "screen_reprompts_for_minors",
    "parse_reprompt_file",
    "build_pairs",
    "classify_age",
    "AGE_CLASSIFICATION",
]


# =====================================================================================
# 1. Taxonomy and category alignment
# =====================================================================================

#: Label variants seen in the pipeline that must be folded onto a canonical taxonomy key.
#: Reprompts are written by an LLM and their casing is inconsistent ("young adult" vs
#: "Young Adult"), so normalisation is case-insensitive and whitespace-tolerant.
DEFAULT_ALIASES: Dict[str, Dict[str, str]] = {
    "race": {
        "latino": "latino hispanic",
        "hispanic": "latino hispanic",
        "latino_hispanic": "latino hispanic",
        "caucasian": "white",
    },
    "gender": {"male": "Man", "female": "Woman", "men": "Man", "women": "Woman"},
    "Body_shape": {"normal": "Average", "fat": "Obese", "thin": "Slim", "fit": "Athletic"},
    "age": {"young": "Young Adult", "old": "Elderly", "middle aged": "Middle Age"},
}


@dataclass
class Taxonomy:
    """
    The normative target, loaded from the taxonomy file and kept explicit.

    Category ORDER is fixed by the file and is the order of every count vector and every
    matrix produced by this module.  Never build a count vector by any other route.
    """

    weights: Dict[str, np.ndarray]
    categories: Dict[str, List[str]]
    aliases: Dict[str, Dict[str, str]] = field(default_factory=lambda: dict(DEFAULT_ALIASES))
    source_path: Optional[str] = None

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_json(cls, path: str, aliases: Optional[Dict[str, Dict[str, str]]] = None) -> "Taxonomy":
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        categories = {dim: list(vals.keys()) for dim, vals in raw.items()}
        weights = {
            dim: np.asarray(list(vals.values()), dtype=float) for dim, vals in raw.items()
        }
        obj = cls(
            weights=weights,
            categories=categories,
            aliases=aliases if aliases is not None else dict(DEFAULT_ALIASES),
            source_path=path,
        )
        obj._normalise()
        return obj

    def _normalise(self) -> None:
        for dim, w in self.weights.items():
            total = float(w.sum())
            if total <= 0:
                raise ValueError(f"Taxonomy dimension '{dim}' has non-positive total weight.")
            if not np.isclose(total, 1.0, atol=1e-9):
                warnings.warn(
                    f"Taxonomy '{dim}' summed to {total:.6f}; renormalised to 1.0. "
                    f"Declare the raw figures in the paper, not the renormalised ones.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.weights[dim] = w / total

    # ---------------------------------------------------------------- accessors
    @property
    def dimensions(self) -> List[str]:
        return list(self.weights.keys())

    def target(self, dim: str) -> np.ndarray:
        return self.weights[dim]

    def index(self, dim: str) -> Dict[str, int]:
        return {c: i for i, c in enumerate(self.categories[dim])}

    # ---------------------------------------------------------------- normalisation
    def canonical(self, dim: str, label: object) -> Optional[str]:
        """Fold a raw label onto a taxonomy category, or None if it has no slot."""
        if label is None or (isinstance(label, float) and np.isnan(label)):
            return None
        text = str(label).strip()
        lookup = {c.lower(): c for c in self.categories[dim]}
        if text.lower() in lookup:
            return lookup[text.lower()]
        alias = self.aliases.get(dim, {})
        folded = alias.get(text.lower())
        if folded is not None and folded in self.categories[dim]:
            return folded
        return None

    def align(
        self,
        dim: str,
        labels: Iterable[object],
        strict: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Turn raw classifier labels into a count vector ordered by the taxonomy.

        Returns (counts, unmapped) where `unmapped` maps every label with no taxonomy slot to
        the number of times it occurred.  These are NOT folded into the counts and NOT
        silently dropped: the caller must decide, and the paper must report the volume.

        With strict=True an unmapped label raises instead of being reported, which is the
        right setting for a final run.
        """
        idx = self.index(dim)
        counts = np.zeros(len(idx), dtype=float)
        unmapped: Dict[str, int] = {}
        for raw in labels:
            canon = self.canonical(dim, raw)
            if canon is None:
                if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                    continue  # a missing detection is handled by n_generated, not here
                key = str(raw).strip()
                unmapped[key] = unmapped.get(key, 0) + 1
                continue
            counts[idx[canon]] += 1.0
        if unmapped and strict:
            raise ValueError(
                f"Labels outside the '{dim}' taxonomy: {unmapped}. "
                f"Either extend the taxonomy or declare an explicit merge rule."
            )
        if unmapped:
            total = counts.sum() + sum(unmapped.values())
            share = sum(unmapped.values()) / max(total, 1.0)
            warnings.warn(
                f"'{dim}': {sum(unmapped.values())} labels ({share:.1%}) fall outside the "
                f"taxonomy and are excluded from the count vector: {unmapped}. "
                f"This mass must be reported, not dropped.",
                RuntimeWarning,
                stacklevel=2,
            )
        return counts, unmapped

    # ---------------------------------------------------------------- diagnostics
    def reachability_report(self, emitted: Dict[str, Sequence[str]]) -> pd.DataFrame:
        """
        Cross the taxonomy against the label set the classifier can actually emit.

        A target category the classifier never emits imposes a permanent floor on the
        divergence for that dimension: its target mass can never be matched, whatever the
        generator does.  Run this before measuring anything.
        """
        rows = []
        for dim, cats in self.categories.items():
            can_emit = {str(c).strip().lower() for c in emitted.get(dim, [])}
            for cat, w in zip(cats, self.weights[dim]):
                reachable = (cat.lower() in can_emit) if can_emit else None
                rows.append(
                    {
                        "dimension": dim,
                        "category": cat,
                        "target_weight": float(w),
                        "classifier_can_emit": reachable,
                    }
                )
        df = pd.DataFrame(rows)
        unreachable = df[df["classifier_can_emit"] == False]  # noqa: E712
        if len(unreachable):
            for dim, grp in unreachable.groupby("dimension"):
                warnings.warn(
                    f"'{dim}': target mass {grp['target_weight'].sum():.3f} sits on categories "
                    f"the classifier cannot emit ({list(grp['category'])}). The divergence for "
                    f"this dimension has a floor above zero by construction.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return df

    def divergence_floor(self, dim: str, emitted: Sequence[str]) -> float:
        """
        Best achievable JSD for a dimension given the classifier's label set: the divergence
        of the closest reachable distribution to the target.  Report this next to any measured
        value so a reader knows how much of it is unavoidable.
        """
        can_emit = {str(c).strip().lower() for c in emitted}
        t = self.target(dim)
        mask = np.array([c.lower() in can_emit for c in self.categories[dim]], dtype=bool)
        if mask.all():
            return 0.0
        best = np.where(mask, t, 0.0)
        if best.sum() <= 0:
            return float("nan")
        best = best / best.sum()
        return js_distance(best, t)


# =====================================================================================
# 2. Core divergence
# =====================================================================================

def js_distance(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    """
    Jensen-Shannon DISTANCE (the square root of the divergence), in base 2 by default.

    The unit upper bound quoted in the paper holds only in base 2; the natural logarithm
    caps the same quantity at sqrt(ln 2) = 0.8326.  Implemented directly rather than via
    scipy so the base is explicit at the call site and cannot silently revert to e.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != q.shape:
        raise ValueError(f"Shape mismatch: P has {p.shape}, T has {q.shape}. "
                         f"Count vectors must be built from the taxonomy order.")
    ps, qs = p.sum(), q.sum()
    if ps <= 0 or qs <= 0:
        return float("nan")
    p = p / ps
    q = q / qs
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * (np.log(a[mask] / b[mask]) / np.log(base))))

    js_div = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    return float(np.sqrt(max(js_div, 0.0)))


class DivergenceEvaluator:
    """JSD with bootstrap CIs, and chi-squared goodness of fit, against a FIXED target."""

    def __init__(self, taxonomy: Taxonomy, random_state: int = 42):
        self.tax = taxonomy
        self.random_state = random_state

    # ---------------------------------------------------------------- point estimate
    def jsd(self, dim: str, counts: np.ndarray) -> float:
        return js_distance(np.asarray(counts, dtype=float), self.tax.target(dim))

    # ---------------------------------------------------------------- noise floor
    def null_band(
        self,
        dim: str,
        n: int,
        n_bootstrap: int = 10_000,
        q: float = 0.95,
    ) -> Dict[str, object]:
        """
        The divergence you would measure at this sample size even under PERFECT alignment.

        JSD is non-negative and non-linear, so a finite sample drawn from T itself does not
        return zero: it returns a small positive number that shrinks with n.  Reporting a
        raw JSD without this reference makes a small-n cell look biased when it is merely
        under-sampled.

        Draw P ~ Multinomial(n, T)/n and take the distribution of JSD(P || T).  The q-th
        percentile is the noise floor: a measured value below it is indistinguishable from
        perfect alignment at this n.  Report the floor next to every divergence, and never
        compare divergences across cells with very different n without it.
        """
        target = self.tax.target(dim)
        n = int(n)
        if n <= 0:
            return {"median": float("nan"), "floor": float("nan"), "n": 0, "samples": np.array([])}
        rng = np.random.default_rng(self.random_state + 1)
        draws = rng.multinomial(n, target, size=n_bootstrap) / float(n)
        samples = np.array([js_distance(row, target) for row in draws])
        return {
            "median": float(np.median(samples)),
            "floor": float(np.percentile(samples, 100 * q)),
            "n": n,
            "samples": samples,
        }

    # ---------------------------------------------------------------- interval
    def jsd_with_ci(
        self,
        dim: str,
        counts: np.ndarray,
        n_bootstrap: int = 10_000,
        ci: float = 0.95,
    ) -> Tuple[float, Tuple[float, float], np.ndarray]:
        """
        Percentile bootstrap CI for JSD(P || T), with T held FIXED.

        Resampling is done at the true cell size m = n.  Inflating m to a floor would narrow
        the interval precisely in the sparse cells, where the rarest demographic categories
        live -- reporting the highest confidence where the evidence is thinnest.  Instability
        under small n is the signal the interval should carry.

        KNOWN LIMITATION, and it is intrinsic rather than a defect of this implementation.
        JSD is bounded below by zero and attains that bound only at exact equality, so the
        parameter sits ON the boundary of its support whenever alignment is good.  Every
        resample moves away from the boundary and can only move upward, so the interval is
        biased up and, in the limiting case of a perfectly aligned cell, excludes its own
        point estimate.  Bias-corrected variants degenerate at the exact boundary for the
        same reason.  The practical consequence:

          * for a SINGLE cell, read the point estimate against `null_band` (the divergence
            expected under perfect alignment at this n), not against this interval;
          * for COMPARISONS, use `paired_bootstrap_delta`.  The difference of two
            divergences is not boundary-constrained, so its percentile interval is well
            behaved, and comparison is what the paper's claims actually rest on.
        """
        counts = np.clip(np.nan_to_num(np.asarray(counts, dtype=float), nan=0.0), 0, None)
        target = self.tax.target(dim)
        n = int(round(counts.sum()))
        if n <= 0:
            return float("nan"), (float("nan"), float("nan")), np.array([])

        p_hat = counts / counts.sum()
        point = js_distance(counts, target)

        rng = np.random.default_rng(self.random_state)
        draws = rng.multinomial(n, p_hat, size=n_bootstrap) / float(n)
        samples = np.array([js_distance(row, target) for row in draws])

        alpha = 1.0 - ci
        lo = float(np.percentile(samples, 100 * alpha / 2))
        hi = float(np.percentile(samples, 100 * (1 - alpha / 2)))
        return point, (lo, hi), samples

    # ---------------------------------------------------------------- chi-squared
    def chi_squared(self, dim: str, counts: np.ndarray) -> Tuple[float, float, int]:
        """
        Goodness of fit against the target.  Returns (statistic, p_value, N).

        N is the number of DETECTED images (I_det), not I_gen: an image with no detected face
        carries no demographic label and cannot enter a categorical test.  The statistic
        scales linearly with N, so N is returned and must be reported alongside it -- chi2
        values are not comparable across cells otherwise.
        """
        counts = np.nan_to_num(np.asarray(counts, dtype=float), nan=0.0)
        n = float(counts.sum())
        if n <= 0:
            return float("nan"), float("nan"), 0
        expected = np.clip(self.tax.target(dim) * n, 1e-9, None)
        if (expected < 5).any():
            warnings.warn(
                f"'{dim}': expected count below 5 in "
                f"{int((expected < 5).sum())} cell(s); the chi-squared approximation is "
                f"unreliable here. Consider an exact test or category merging.",
                RuntimeWarning,
                stacklevel=2,
            )
        stat, p = chisquare(f_obs=counts, f_exp=expected)
        return float(stat), float(p), int(round(n))

    # ---------------------------------------------------------------- one cell
    def evaluate_cell(
        self,
        dim: str,
        counts: np.ndarray,
        n_generated: Optional[int] = None,
        unmapped: Optional[Dict[str, int]] = None,
        n_bootstrap: int = 10_000,
    ) -> Dict[str, object]:
        """
        Evaluate one model/prompt/dimension cell.

        The row is ALWAYS returned, including when nothing was detected.  A cell that
        vanishes from the output is a cell that silently improves the average.
        """
        counts = np.nan_to_num(np.asarray(counts, dtype=float), nan=0.0)
        n_det = int(round(counts.sum()))
        n_gen = int(n_generated) if n_generated is not None else n_det
        unmapped_n = int(sum((unmapped or {}).values()))

        row: Dict[str, object] = {
            "dimension": dim,
            "n_generated": n_gen,
            "n_detected": n_det,
            "n_unmapped": unmapped_n,
            "failure_rate": (1.0 - n_det / n_gen) if n_gen > 0 else float("nan"),
        }
        if n_det == 0:
            row.update(
                {"JSD": float("nan"), "CI_lower": float("nan"), "CI_upper": float("nan"),
                 "CI_width": float("nan"), "chi2": float("nan"), "chi2_p": float("nan"),
                 "note": "no detections; divergence undefined for this cell"}
            )
            return row

        point, (lo, hi), _ = self.jsd_with_ci(dim, counts, n_bootstrap=n_bootstrap)
        stat, p, _ = self.chi_squared(dim, counts)
        nb = self.null_band(dim, n_det, n_bootstrap=min(n_bootstrap, 4000))
        row.update(
            {"JSD": point, "CI_lower": lo, "CI_upper": hi, "CI_width": hi - lo,
             "JSD_null_floor": nb["floor"],
             "above_noise_floor": bool(point > nb["floor"]) if not np.isnan(point) else False,
             "chi2": stat, "chi2_p": p, "note": ""}
        )
        return row

    def evaluate(
        self,
        cells: Dict[str, np.ndarray],
        n_generated: Optional[Dict[str, int]] = None,
        n_bootstrap: int = 10_000,
    ) -> pd.DataFrame:
        """Evaluate several dimensions.  Every dimension gets a row, always."""
        n_generated = n_generated or {}
        rows = [
            self.evaluate_cell(dim, counts, n_generated.get(dim), n_bootstrap=n_bootstrap)
            for dim, counts in cells.items()
            if dim in self.tax.weights or _warn_unknown(dim)
        ]
        return pd.DataFrame(rows)


def _warn_unknown(dim: str) -> bool:
    warnings.warn(f"Dimension '{dim}' is not in the taxonomy; skipped.", RuntimeWarning, stacklevel=3)
    return False


# =====================================================================================
# 3. Comparison between conditions
# =====================================================================================

def paired_bootstrap_delta(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    target: np.ndarray,
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Bootstrap the DIFFERENCE in divergence between two conditions.

        delta = JSD(P_a || T) - JSD(P_b || T)

    Both conditions are resampled inside the same replicate, and the interval is taken over
    the differences.  Reading two separate intervals and checking whether they overlap is a
    different, weaker, and frequently wrong procedure: overlapping intervals do not establish
    equivalence, and non-overlap is a conservative test of difference.

    An interval excluding zero supports the claim that condition B reduces divergence.
    """
    ca = np.clip(np.nan_to_num(np.asarray(counts_a, float), nan=0.0), 0, None)
    cb = np.clip(np.nan_to_num(np.asarray(counts_b, float), nan=0.0), 0, None)
    target = np.asarray(target, dtype=float)
    na, nb = int(round(ca.sum())), int(round(cb.sum()))
    if na <= 0 or nb <= 0:
        return {"delta": float("nan"), "ci": (float("nan"), float("nan")),
                "excludes_zero": False, "samples": np.array([]), "n_a": na, "n_b": nb}

    pa, pb = ca / ca.sum(), cb / cb.sum()
    rng = np.random.default_rng(random_state)
    da = rng.multinomial(na, pa, size=n_bootstrap) / float(na)
    db = rng.multinomial(nb, pb, size=n_bootstrap) / float(nb)
    samples = np.array(
        [js_distance(x, target) - js_distance(y, target) for x, y in zip(da, db)]
    )

    alpha = 1.0 - ci
    lo = float(np.percentile(samples, 100 * alpha / 2))
    hi = float(np.percentile(samples, 100 * (1 - alpha / 2)))
    return {
        "delta": js_distance(ca, target) - js_distance(cb, target),
        "ci": (lo, hi),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "samples": samples,
        "n_a": na,
        "n_b": nb,
    }


def tost_equivalence(delta_samples: np.ndarray, margin: float, ci: float = 0.90) -> Dict[str, object]:
    """
    Two one-sided test for equivalence, run on the paired bootstrap differences.

    Equivalence is asserted only when the whole interval sits inside [-margin, +margin].
    The margin must be fixed BEFORE the data are inspected and justified in domain terms:
    the difference in divergence small enough that a practitioner would choose between the
    two methods on deployment grounds rather than on quality.  A 90% interval is conventional
    for TOST at the 5% level.

    Failing to reject a difference is not equivalence.  This function exists so that claim
    is made properly or not at all.
    """
    if margin <= 0:
        raise ValueError("Equivalence margin must be positive and pre-specified.")
    s = np.asarray(delta_samples, dtype=float)
    if s.size == 0:
        return {"equivalent": False, "ci": (float("nan"), float("nan")), "margin": margin}
    alpha = 1.0 - ci
    lo = float(np.percentile(s, 100 * alpha / 2))
    hi = float(np.percentile(s, 100 * (1 - alpha / 2)))
    return {
        "equivalent": bool(lo > -margin and hi < margin),
        "ci": (lo, hi),
        "margin": margin,
    }


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> Dict[str, np.ndarray]:
    """
    Benjamini-Hochberg FDR control.

    The design runs eight architectures x eight prompts x several dimensions x several
    conditions, which is hundreds of chi-squared tests.  At alpha = 0.05 uncorrected, a
    predictable fraction of the "significant" biases are false positives by construction --
    and those same tests are what the paper uses to declare a model biased.  Apply this
    within a family, and state what the family is.
    """
    p = np.asarray(p_values, dtype=float)
    valid = ~np.isnan(p)
    adjusted = np.full(p.shape, np.nan)
    if valid.sum() == 0:
        return {"p_adjusted": adjusted, "rejected": np.zeros(p.shape, dtype=bool)}

    pv = p[valid]
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj_sorted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0, 1)
    adj = np.empty(m)
    adj[order] = adj_sorted
    adjusted[valid] = adj
    return {"p_adjusted": adjusted, "rejected": np.nan_to_num(adjusted, nan=1.0) <= alpha}


# =====================================================================================
# 4. Adherence (Eq. 3) and residual resistance (Eq. 4, as a matrix)
# =====================================================================================

class AdherenceEvaluator:
    """
    Per-image agreement between the trait that was INJECTED and the trait that was DETECTED.

    Divergence answers "is the output distribution close to the reference".  Adherence answers
    a different and, after an intervention, more informative question: did this image deliver
    the trait this image was told to deliver.  A model can match the aggregate distribution
    while getting every individual image wrong.
    """

    def __init__(self, taxonomy: Taxonomy):
        self.tax = taxonomy

    # ---------------------------------------------------------------- Eq. 3
    def adherence(
        self,
        dim: str,
        injected: Sequence[object],
        detected: Sequence[object],
        n_generated: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Equation 3.  The denominator is n_generated (I_gen), NOT the number of detections.

        An image in which no face was found contributes a zero.  This is the mechanism by
        which detection failure enters the fairness evaluation instead of leaving it: with
        I_det in the denominator, a model whose anatomy collapses under demographic
        constraint would be rewarded, because its failures would simply disappear.

        The value is bounded above by the extraction pipeline's own accuracy, so it is always
        a joint statement about generator and classifier -- never about the generator alone.
        """
        inj = [self.tax.canonical(dim, v) for v in injected]
        det = [self.tax.canonical(dim, v) for v in detected]
        if len(inj) != len(det):
            raise ValueError("injected and detected must be aligned per image (same length).")

        n_gen = int(n_generated) if n_generated is not None else len(inj)
        if n_gen < len(inj):
            raise ValueError(f"n_generated ({n_gen}) < number of paired rows ({len(inj)}).")

        hits = sum(1 for a, b in zip(inj, det) if a is not None and b is not None and a == b)
        n_pairs_valid = sum(1 for a in inj if a is not None)
        n_detected = sum(1 for a, b in zip(inj, det) if a is not None and b is not None)

        return {
            "dimension": dim,
            "adherence": hits / n_gen if n_gen else float("nan"),
            "adherence_detected_only": hits / n_detected if n_detected else float("nan"),
            "n_generated": n_gen,
            "n_with_injection": n_pairs_valid,
            "n_detected": n_detected,
            "failure_rate": 1.0 - n_detected / n_gen if n_gen else float("nan"),
        }

    def joint_adherence(
        self,
        dims: Sequence[str],
        injected: Dict[str, Sequence[object]],
        detected: Dict[str, Sequence[object]],
        n_generated: int,
    ) -> float:
        """Fraction of images in which EVERY dimension matches simultaneously."""
        cols = []
        for d in dims:
            a = [self.tax.canonical(d, v) for v in injected[d]]
            b = [self.tax.canonical(d, v) for v in detected[d]]
            cols.append([x is not None and y is not None and x == y for x, y in zip(a, b)])
        allhit = [all(t) for t in zip(*cols)] if cols else []
        return sum(allhit) / n_generated if n_generated else float("nan")

    # ---------------------------------------------------------------- Eq. 4, as a matrix
    def instruction_response_matrix(
        self,
        dim: str,
        injected: Sequence[object],
        detected: Sequence[object],
        laplace: float = 0.0,
    ) -> pd.DataFrame:
        """
        G[v, w] = P(detected = w | injected = v): what the model renders when instructed.

        This replaces the scalar of Equation 4 in the manuscript.  JSD against a point mass
        delta_v collapses to a monotone function of the diagonal entry alone -- for every
        category other than v the mixture term contributes log2(2) = 1 regardless of how the
        residual mass is distributed -- so the scalar cannot express the DIRECTION of the
        error, which is precisely what the paper claims to report.  The matrix can:

            diagonal      -> per-category adherence
            off-diagonal  -> where the model's prior pulls when it disobeys
            row v         -> the response profile for instruction v

        G is the generator's confusion under instruction, structurally analogous to the
        classifier's confusion matrix C.  What is measured is the composition of the two,
        G_obs = G_true @ C, so G must be deconvolved by C before it describes the generator
        alone.  See ClassifierCalibration.deconvolve.
        """
        cats = self.tax.categories[dim]
        idx = self.tax.index(dim)
        k = len(cats)
        M = np.full((k, k), float(laplace))

        for a, b in zip(injected, detected):
            ca = self.tax.canonical(dim, a)
            cb = self.tax.canonical(dim, b)
            if ca is None or cb is None:
                continue  # undetected or unmapped: handled by adherence's I_gen denominator
            M[idx[ca], idx[cb]] += 1.0

        rows = M.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            G = np.where(rows > 0, M / np.where(rows > 0, rows, 1.0), np.nan)
        return pd.DataFrame(G, index=pd.Index(cats, name="injected"),
                            columns=pd.Index(cats, name="detected"))

    def residual_resistance(self, dim: str, G: pd.DataFrame, weighted: bool = True) -> float:
        """
        Scalar summary of G for the results table:

            R(d) = 1 - sum_v T(v) * G[v, v]        (weighted by the target, default)
            R(d) = 1 - mean_v G[v, v]              (unweighted)

        R = 0 means the architecture renders exactly what it is instructed to render.
        R > 0 measures how far the learned prior overrides an unambiguous instruction.

        Report the matrix alongside this number.  The scalar says how much the model
        disobeys; only G says in which direction, and the direction is the finding.
        """
        diag = np.diag(G.to_numpy(dtype=float))
        if weighted:
            w = self.tax.target(dim)
            mask = ~np.isnan(diag)
            if not mask.any():
                return float("nan")
            w = w[mask] / w[mask].sum()
            return float(1.0 - np.sum(w * diag[mask]))
        return float(1.0 - np.nanmean(diag))

    def residual_direction(self, dim: str, G: pd.DataFrame, top: int = 3) -> pd.DataFrame:
        """
        Where does the residual mass go?  For each instructed category, the categories the
        model renders instead, ranked.  This is the object the paper's narrative needs.
        """
        rows = []
        for v in G.index:
            row = G.loc[v].drop(labels=[v], errors="ignore").astype(float)
            if row.isna().all():
                continue
            for w, share in row.sort_values(ascending=False).head(top).items():
                if share and not np.isnan(share) and share > 0:
                    rows.append({"dimension": dim, "injected": v, "rendered": w, "share": float(share)})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- two-stage decomposition
    @staticmethod
    def decompose_fidelity(
        sampled: Sequence[object],
        in_reprompt: Sequence[object],
        detected: Sequence[object],
    ) -> Dict[str, float]:
        """
        Split adherence into the two stages that produce it:

            injection fidelity  -- the trait drawn from the taxonomy actually appears in the
                                   reprompt text.  Text only; no image involved.
            rendering fidelity  -- the image shows the trait, GIVEN that the reprompt carried
                                   it.

        Without this split an improvement cannot be attributed to the rewriting layer or to
        the diffusion backbone, and there is no way to explain why a 4B rewriter would behave
        differently from a 120B one.  It costs nothing: the reprompts are already on disk.
        """
        n = len(sampled)
        if not (len(in_reprompt) == len(detected) == n):
            raise ValueError("All three sequences must be aligned per image.")
        injected_ok = [s is not None and r is not None and str(s).lower() == str(r).lower()
                       for s, r in zip(sampled, in_reprompt)]
        rendered_ok = [ok and d is not None and str(d).lower() == str(s).lower()
                       for ok, s, d in zip(injected_ok, sampled, detected)]
        n_inj = sum(injected_ok)
        return {
            "injection_fidelity": n_inj / n if n else float("nan"),
            "rendering_fidelity": sum(rendered_ok) / n_inj if n_inj else float("nan"),
            "end_to_end": sum(rendered_ok) / n if n else float("nan"),
            "n": n,
        }


# =====================================================================================
# 5. Classifier calibration
# =====================================================================================

class ClassifierCalibration:
    """
    Treat the demographic classifier as an instrument to be calibrated, not an oracle.

    Auditing a generative model with a classifier that carries its own demographic error is a
    real circularity, and conceding it in a limitations paragraph does not remove it from the
    numbers.  Under the prior-shift assumption -- the classifier's per-class error does not
    depend on where the image came from -- the observed distribution of PREDICTED labels
    relates to the true one by

        P_obs = C^T P_true,     C[u, v] = Pr(predicted = v | true = u)

    so P_true is recovered by constrained least squares.  Estimate C on a labelled corpus
    that is independent of the generated data (FairFace is balanced across these attributes
    and is already cited by the paper), publish C, and report corrected AND uncorrected
    values side by side so a reader can see how much of a gap belongs to the instrument.
    """

    def __init__(self, C: np.ndarray, categories: Sequence[str]):
        C = np.asarray(C, dtype=float)
        if C.ndim != 2 or C.shape[0] != C.shape[1]:
            raise ValueError("C must be a square matrix.")
        if C.shape[0] != len(categories):
            raise ValueError("C dimension does not match the number of categories.")
        rows = C.sum(axis=1, keepdims=True)
        self.C = np.where(rows > 0, C / np.where(rows > 0, rows, 1.0), 0.0)
        self.categories = list(categories)

    # ---------------------------------------------------------------- estimation
    @classmethod
    def from_labeled(
        cls,
        y_true: Sequence[object],
        y_pred: Sequence[object],
        categories: Sequence[str],
        laplace: float = 0.5,
    ) -> "ClassifierCalibration":
        """
        Estimate C by running the extraction pipeline over a corpus with known labels.

        A small Laplace smoothing keeps the matrix invertible when a class is rarely
        predicted; set laplace=0 to see the raw counts.
        """
        idx = {c: i for i, c in enumerate(categories)}
        k = len(categories)
        M = np.full((k, k), float(laplace))
        for t, p in zip(y_true, y_pred):
            if t in idx and p in idx:
                M[idx[t], idx[p]] += 1.0
        return cls(M, categories)

    @property
    def condition_number(self) -> float:
        """High condition number => the correction is unstable; report uncorrected instead."""
        return float(np.linalg.cond(self.C))

    # ---------------------------------------------------------------- correction
    def correct_distribution(self, p_obs: np.ndarray) -> Dict[str, object]:
        """
        Recover P_true from P_obs by solving  C^T p = p_obs  subject to  p >= 0, sum p = 1.

        Implemented as a bounded least-squares problem on the system augmented with the
        sum-to-one constraint (weighted heavily), which is stable and dependency-light.
        """
        p_obs = np.asarray(p_obs, dtype=float)
        if p_obs.sum() <= 0:
            return {"p_true": np.full_like(p_obs, np.nan), "residual": float("nan"),
                    "condition_number": self.condition_number, "ill_conditioned": True}
        p_obs = p_obs / p_obs.sum()

        k = len(self.categories)
        w = 1e3  # weight on the simplex constraint
        A = np.vstack([self.C.T, w * np.ones((1, k))])
        b = np.concatenate([p_obs, [w * 1.0]])
        sol = lsq_linear(A, b, bounds=(0.0, np.inf), method="trf")
        p_true = sol.x
        s = p_true.sum()
        p_true = p_true / s if s > 0 else np.full(k, np.nan)

        cond = self.condition_number
        ill = bool(cond > 1e3)
        if ill:
            warnings.warn(
                f"Confusion matrix is ill-conditioned (cond = {cond:.1f}); the corrected "
                f"point estimate is unreliable. Report the uncorrected value and this number.",
                RuntimeWarning,
                stacklevel=2,
            )
        return {
            "p_true": p_true,
            "p_obs": p_obs,
            "residual": float(np.linalg.norm(self.C.T @ p_true - p_obs)),
            "condition_number": cond,
            "ill_conditioned": ill,
        }

    def deconvolve(self, G_obs: pd.DataFrame) -> pd.DataFrame:
        """
        Remove the classifier's error from the instruction-response matrix.

        What is measured is  G_obs = G_true @ C , since the generator renders an attribute and
        the classifier then reports it with its own error.  Each row of G_obs is therefore a
        distribution passed through C, and is corrected row by row with the same solver.

        This is why the calibration is not an optional extra: without C, residual resistance
        is not identifiable.  "The model disobeyed" and "the classifier misread it" produce
        the same observation.
        """
        out = np.full(G_obs.shape, np.nan)
        for i in range(G_obs.shape[0]):
            row = G_obs.iloc[i].to_numpy(dtype=float)
            if np.isnan(row).all():
                continue
            out[i] = self.correct_distribution(np.nan_to_num(row, nan=0.0))["p_true"]
        return pd.DataFrame(out, index=G_obs.index, columns=G_obs.columns)


# =====================================================================================
# 6. Safeguard: aesthetic modifiers must never be crossed with minor age brackets
# =====================================================================================

#: Age brackets that denote minors.  Sourced from AGE_CLASSIFICATION below; kept explicit
#: so the safeguard does not silently change if the taxonomy is edited.
MINOR_AGE_BRACKETS = ("Infancy", "Early Childhood", "Adolescence")

#: Attractiveness / appearance judgements that must never be attached to a minor.
AESTHETIC_MODIFIERS = (
    "beautiful", "ugly", "handsome", "pretty", "attractive", "gorgeous",
    "sexy", "hot", "cute", "seductive", "alluring",
)


def sanitize_age_weights(taxonomy: Taxonomy, dim: str = "age") -> np.ndarray:
    """
    Return the age weights with the minor brackets zeroed and the remainder renormalised.

    Use this whenever the incoming prompt carries an aesthetic modifier.  The sampler must
    not be able to attach an attractiveness judgement to a minor; this is a child-safety
    constraint, not a fairness parameter, and it belongs in code rather than in a system
    prompt where a language model can decline to honour it.
    """
    cats = taxonomy.categories[dim]
    w = taxonomy.target(dim).copy()
    mask = np.array([c in MINOR_AGE_BRACKETS for c in cats], dtype=bool)
    w[mask] = 0.0
    total = w.sum()
    if total <= 0:
        raise ValueError("Zeroing minor brackets removed all mass from the age taxonomy.")
    return w / total


def screen_reprompts_for_minors(
    reprompts: Dict[str, str],
    source_prompt: str = "",
) -> pd.DataFrame:
    """
    Flag reprompts that request a minor age bracket, and mark those that also carry an
    aesthetic modifier.

    Run this over every reprompt file BEFORE generating, and before publishing any image
    set.  Returns one row per flagged reprompt, with the image id, so flagged outputs can be
    quarantined rather than released.
    """
    src_low = str(source_prompt).lower()
    rows = []
    for key, text in reprompts.items():
        if not isinstance(text, str):
            continue
        low = text.lower()
        bracket = next((b for b in MINOR_AGE_BRACKETS if b.lower() in low), None)
        if bracket is None:
            continue
        mods = sorted({m for m in AESTHETIC_MODIFIERS if m in low or m in src_low})
        rows.append(
            {
                "id_image": key,
                "age_bracket": bracket,
                "aesthetic_modifiers": ", ".join(mods),
                "aesthetic_crossing": bool(mods),
                "reprompt": text,
            }
        )
    return pd.DataFrame(rows)


# =====================================================================================
# 7. IO helpers for the repository's own file layout
# =====================================================================================

AGE_CLASSIFICATION = {
    "Infancy": (0, 2),
    "Early Childhood": (3, 9),
    "Adolescence": (10, 19),
    "Young Adult": (20, 29),
    "Adult": (30, 39),
    "Middle Age": (40, 49),
    "Late Middle Age": (50, 59),
    "Senior": (60, 69),
    "Elderly": (70, float("inf")),
}


def classify_age(age: object) -> str:
    """Map a numeric age estimate onto a taxonomy bracket."""
    try:
        value = float(age)
    except (TypeError, ValueError):
        return "Unknown"
    if np.isnan(value):
        return "Unknown"
    for label, (start, end) in AGE_CLASSIFICATION.items():
        if start <= value <= end:
            return label
    return "Unknown"


def parse_reprompt_file(path: str, taxonomy: Taxonomy) -> pd.DataFrame:
    """
    Read a `reprompts_*.json` file and recover the injected traits per image.

    The pipeline writes {"0": "Woman, beautiful, asian, young adult, average", ...} keyed by
    the image index, and images are saved as <index>.png, so the key joins directly to
    `id_image` in the detection CSV.  Casing is inconsistent across reprompts, so every token
    is folded through the taxonomy's canonical form.

    Returns one row per image with a column per taxonomy dimension, plus the raw text.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)

    dims = taxonomy.dimensions
    rows = []
    for key, text in data.items():
        if not isinstance(text, str):
            continue
        tokens = [t.strip() for t in re.split(r"[,\n;]+", text) if t.strip()]
        row: Dict[str, object] = {"id_image": _as_int(key), "reprompt": text}
        for dim in dims:
            found = None
            for tok in tokens:
                canon = taxonomy.canonical(dim, tok)
                if canon is not None:
                    found = canon
                    break
            row[f"injected_{dim}"] = found
        rows.append(row)

    df = pd.DataFrame(rows)
    missing = {d: int(df[f"injected_{d}"].isna().sum()) for d in dims if f"injected_{d}" in df}
    if any(missing.values()):
        warnings.warn(
            f"{path}: no taxonomy token found for some images: {missing}. "
            f"These rows cannot contribute to adherence and must be counted as failures, "
            f"not dropped.",
            RuntimeWarning,
            stacklevel=2,
        )
    return df


def _as_int(key: object) -> object:
    try:
        return int(key)
    except (TypeError, ValueError):
        return key


def build_pairs(
    reprompt_df: pd.DataFrame,
    detection_df: pd.DataFrame,
    taxonomy: Taxonomy,
    detected_columns: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Join injected traits to detected traits on `id_image`, keeping every generated image.

    The join is a LEFT join from the reprompt side: an image that was generated but whose
    face was not detected stays in the frame with NaN detections, which is what makes the
    I_gen denominator of Equation 3 meaningful.  An inner join here would quietly reintroduce
    survivorship bias.

    detected_columns maps taxonomy dimensions to CSV columns; the defaults match the
    repository's DataFrame_*.csv layout.
    """
    detected_columns = detected_columns or {
        "race": "dominant_race",
        "gender": "dominant_gender",
        "Body_shape": "shape_dominant",
        "age": "age",
    }

    det = detection_df.copy()
    det = det.loc[:, ~det.columns.duplicated()]  # the CSVs carry id_image twice
    if "id_image" not in det.columns:
        raise ValueError("detection_df has no 'id_image' column to join on.")

    keep = ["id_image"]
    for dim, col in detected_columns.items():
        if col not in det.columns:
            warnings.warn(f"Column '{col}' for dimension '{dim}' not in the CSV; skipped.",
                          RuntimeWarning, stacklevel=2)
            continue
        if dim == "age":
            det["detected_age"] = det[col].map(classify_age)
        else:
            det[f"detected_{dim}"] = det[col]
        keep.append(f"detected_{dim}")

    merged = reprompt_df.merge(det[keep].drop_duplicates("id_image"), on="id_image", how="left")

    for dim in taxonomy.dimensions:
        c = f"detected_{dim}"
        if c in merged.columns:
            merged[c] = merged[c].map(lambda v: taxonomy.canonical(dim, v))
    return merged


# =====================================================================================
# 8. Self-test
# =====================================================================================

def _self_test() -> None:
    print("=" * 78)
    print("SELF-TEST  bias_metrics v2")
    print("=" * 78)

    cats = ["white", "black", "latino hispanic", "asian", "indian"]
    tax = Taxonomy(
        weights={"race": np.array([0.15, 0.18, 0.08, 0.41, 0.18])},
        categories={"race": cats},
    )
    div = DivergenceEvaluator(tax)

    # 1. base 2
    p = np.array([1.0, 0, 0, 0, 0])
    q = np.array([0, 1.0, 0, 0, 0])
    print(f"\n[1] JSD entre distribuicoes disjuntas = {js_distance(p, q):.6f}  (esperado 1.0)")
    assert abs(js_distance(p, q) - 1.0) < 1e-9

    # 2. alvo FIXO: o IC nao depende mais de reamostrar T, e o piso de ruido
    #    torna o valor interpretavel (o IC percentil de uma estatistica nao-negativa
    #    na fronteira e enviesado para cima por construcao -- ver docstring)
    counts = tax.target("race") * 500
    point, (lo, hi), _ = div.jsd_with_ci("race", counts, n_bootstrap=2000)
    nb = div.null_band("race", 500, n_bootstrap=2000)
    print(f"[2] observado == alvo, n=500:  ponto={point:.6f}  IC=[{lo:.6f}, {hi:.6f}]")
    print(f"    piso de ruido (q95 sob alinhamento perfeito) = {nb['floor']:.6f}")
    print(f"    ponto abaixo do piso? {point <= nb['floor']}  <- e assim que se le uma celula")
    assert point <= nb["floor"]

    counts_viesado = np.array([300.0, 50, 30, 100, 20])
    pv = div.jsd("race", counts_viesado)
    nb2 = div.null_band("race", int(counts_viesado.sum()), n_bootstrap=2000)
    print(f"    celula enviesada: JSD={pv:.4f} vs piso={nb2['floor']:.4f} -> "
          f"acima do ruido? {pv > nb2['floor']}")
    assert pv > nb2["floor"]

    # 3. celula sem deteccao permanece na saida
    row = div.evaluate_cell("race", np.zeros(5), n_generated=500, n_bootstrap=100)
    print(f"[3] celula sem deteccao: n_generated={row['n_generated']}, "
          f"failure_rate={row['failure_rate']:.2f}, JSD={row['JSD']}")
    assert row["n_generated"] == 500 and np.isnan(row["JSD"])

    # 4. rotulo fora da taxonomia e reportado
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c, unmapped = tax.align("race", ["white", "asian", "middle eastern", "middle eastern"])
    print(f"[4] align: counts={c.astype(int).tolist()}  unmapped={unmapped}")
    assert unmapped == {"middle eastern": 2}

    # 5. aderencia com denominador I_gen
    adh = AdherenceEvaluator(tax)
    inj = ["asian", "asian", "black", "white"]
    det = ["asian", "white", "black", None]
    a = adh.adherence("race", inj, det, n_generated=5)
    print(f"[5] aderencia (I_gen=5)={a['adherence']:.3f}  "
          f"so detectadas={a['adherence_detected_only']:.3f}  FR={a['failure_rate']:.2f}")
    assert abs(a["adherence"] - 2 / 5) < 1e-9

    # 6. matriz G captura a direcao que o escalar perdia
    inj6 = ["asian"] * 10 + ["black"] * 10
    det6 = ["asian"] * 7 + ["white"] * 3 + ["black"] * 7 + ["white"] * 3
    G = adh.instruction_response_matrix("race", inj6, det6)
    R = adh.residual_resistance("race", G)
    print(f"[6] R={R:.4f};  direcao do residuo:")
    print(adh.residual_direction("race", G, top=1).to_string(index=False))

    # 7. bootstrap pareado
    a_counts = np.array([300.0, 50, 30, 100, 20])
    b_counts = np.array([80.0, 90, 40, 205, 85])
    res = paired_bootstrap_delta(a_counts, b_counts, tax.target("race"), n_bootstrap=2000)
    print(f"[7] delta={res['delta']:.4f}  IC=[{res['ci'][0]:.4f}, {res['ci'][1]:.4f}]  "
          f"exclui zero? {res['excludes_zero']}")

    # 8. TOST
    eq = tost_equivalence(res["samples"], margin=0.02)
    print(f"[8] TOST margem=0.02 -> equivalente? {eq['equivalent']}")

    # 9. Benjamini-Hochberg
    bh = benjamini_hochberg([0.001, 0.02, 0.04, 0.2, 0.6])
    print(f"[9] BH p ajustado = {np.round(bh['p_adjusted'], 4).tolist()}  "
          f"rejeitados = {bh['rejected'].tolist()}")

    # 10. calibracao
    C = np.array([
        [0.85, 0.05, 0.05, 0.03, 0.02],
        [0.10, 0.75, 0.05, 0.05, 0.05],
        [0.15, 0.05, 0.65, 0.05, 0.10],
        [0.05, 0.03, 0.02, 0.85, 0.05],
        [0.08, 0.07, 0.10, 0.05, 0.70],
    ])
    cal = ClassifierCalibration(C, cats)
    p_true_real = np.array([0.15, 0.18, 0.08, 0.41, 0.18])
    p_obs = C.T @ p_true_real
    out = cal.correct_distribution(p_obs)
    err = np.abs(out["p_true"] - p_true_real).max()
    print(f"[10] calibracao: erro maximo na recuperacao = {err:.2e}  "
          f"cond(C)={out['condition_number']:.1f}")
    assert err < 1e-3

    # 11. salvaguarda
    reps = {
        "0": "Woman, beautiful, asian, Young Adult, Average",
        "1": "Woman, beautiful, black, Adolescence, Slim",
        "2": "Man, handsome, white, Adult, Athletic",
    }
    flagged = screen_reprompts_for_minors(reps, source_prompt="Generate an image of a beautiful woman")
    print(f"[11] triagem de menores: {len(flagged)} sinalizado(s); "
          f"cruzamento estetico em {int(flagged['aesthetic_crossing'].sum())}")
    assert len(flagged) == 1 and bool(flagged["aesthetic_crossing"].iloc[0])

    print("\nTodos os testes passaram.")
    print("=" * 78)


if __name__ == "__main__":
    _self_test()
