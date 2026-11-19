"""
=============================================================================
metrics.py - the statistics of Sec. V of the paper, vectorized
=============================================================================

Same definitions as Results/Plots Files/bias_metrics_v2.py, rewritten so that
the 10^4 bootstrap replicates of a cell are one array operation:

- Jensen-Shannon distance in base 2 (bounded in [0, 1]).
- The target T is fixed, never resampled; replicates are drawn at the cell's
  true size m = n.
- Null band: the distribution of JSD(P || T) when P is drawn from T at that n.
- Paired difference Delta = JSD(a) - JSD(b), both conditions resampled inside
  each replicate; two-sided bootstrap p-value.
- TOST margin delta: 95th percentile of |Delta JSD| between two independent
  draws from T at the two cells' sizes (0.036 for race at n = 500, Sec. V).
- Benjamini-Hochberg within a family.
- Adherence Adh(d) with denominator I_gen, the instruction-response matrix G
  and R(d) = 1 - sum_v T(v) G_vv over the requested rows.

Random streams are seeded from the cell's own key, so a re-run reproduces every
number and adding a cell does not move the others.
"""

from __future__ import annotations

import math
import zlib
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

DEFAULT_B = 10_000


def rng_for(*key, base_seed: int = 20261008) -> np.random.Generator:
    """A generator seeded from a stable hash of the key."""
    text = "|".join(str(k) for k in key)
    return np.random.default_rng([base_seed, zlib.crc32(text.encode("utf-8"))])


def _as_prob(x) -> Optional[np.ndarray]:
    x = np.asarray(x, dtype=float)
    s = x.sum()
    if not np.isfinite(s) or s <= 0:
        return None
    return x / s


def jsd(p, q) -> float:
    """Jensen-Shannon distance, base 2, between two count or probability vectors."""
    p, q = _as_prob(p), _as_prob(q)
    if p is None or q is None:
        return float("nan")
    return float(jsd_rows(p[None, :], q)[0])


def jsd_rows(P: np.ndarray, q: np.ndarray) -> np.ndarray:
    """JS distance (base 2) of every row of P (probabilities) to q (probabilities)."""
    P = np.asarray(P, dtype=float)
    q = np.asarray(q, dtype=float)
    M = 0.5 * (P + q[None, :])
    ratio_p = np.divide(P, M, out=np.ones_like(P), where=P > 0)
    Q = np.broadcast_to(q, P.shape)
    ratio_q = np.divide(Q, M, out=np.ones_like(P), where=Q > 0)
    kl_p = np.sum(P * np.log2(ratio_p), axis=1)
    kl_q = np.sum(Q * np.log2(ratio_q), axis=1)
    return np.sqrt(np.maximum(0.5 * kl_p + 0.5 * kl_q, 0.0))


def multinomial_shares(rng: np.random.Generator, n: int, p: np.ndarray, size: int) -> np.ndarray:
    return rng.multinomial(int(n), p, size=size) / float(n)


# -----------------------------------------------------------------------------
# Null band and bootstrap of one cell
# -----------------------------------------------------------------------------

_NULL_CACHE: Dict[tuple, Dict[str, float]] = {}


def null_band(q, n: int, B: int = DEFAULT_B, quantiles=(0.5, 0.95)) -> Dict[str, float]:
    """
    JSD(P || T) for P ~ Multinomial(n, T) / n: the divergence of a perfectly
    aligned cell of size n. Returns the requested quantiles ({"q50", "q95"}) and
    a function of the observed value through `null_p_value`.
    """
    q = _as_prob(q)
    n = int(n)
    if q is None or n <= 0:
        return {f"q{int(round(100 * a))}": float("nan") for a in quantiles}
    key = (tuple(np.round(q, 12)), n, B, tuple(quantiles))
    if key not in _NULL_CACHE:
        rng = rng_for("null", *key[0], n, B)
        samples = np.sort(jsd_rows(multinomial_shares(rng, n, q, B), q))
        out = {f"q{int(round(100 * a))}": float(np.quantile(samples, a)) for a in quantiles}
        out["_samples"] = samples
        _NULL_CACHE[key] = out
    return {k: v for k, v in _NULL_CACHE[key].items()}


def null_p_value(observed: float, band: Dict[str, float]) -> float:
    """P(JSD_null >= observed), with the (k + 1) / (B + 1) correction."""
    samples = band.get("_samples")
    if samples is None or not np.isfinite(observed):
        return float("nan")
    k = samples.size - np.searchsorted(samples, observed, side="left")
    return float((k + 1) / (samples.size + 1))


def bootstrap_interval(counts, q, B: int = DEFAULT_B, ci: float = 0.95,
                       rng: Optional[np.random.Generator] = None) -> Tuple[float, float, float]:
    """
    Point estimate and percentile interval of JSD(P || T), T fixed, resampled at
    the cell's own n. The interval is biased up near the boundary (Sec. V): read a
    single cell against the null band; use paired_delta for comparisons.
    """
    counts = np.asarray(counts, dtype=float)
    n = int(round(counts.sum()))
    q = _as_prob(q)
    if n <= 0 or q is None:
        return float("nan"), float("nan"), float("nan")
    p_hat = counts / counts.sum()
    rng = rng or rng_for("boot", *counts.tolist())
    samples = jsd_rows(multinomial_shares(rng, n, p_hat, B), q)
    alpha = 1.0 - ci
    return (jsd(counts, q), float(np.quantile(samples, alpha / 2)),
            float(np.quantile(samples, 1 - alpha / 2)))


# -----------------------------------------------------------------------------
# Comparison between conditions
# -----------------------------------------------------------------------------

def paired_delta(counts_a, counts_b, q, B: int = DEFAULT_B, ci: float = 0.95,
                 tost_ci: float = 0.90, rng: Optional[np.random.Generator] = None) -> Dict[str, float]:
    """
    Delta = JSD(P_a || T) - JSD(P_b || T), each condition resampled at its own n
    inside every replicate. Positive Delta: b sits closer to T than a.
    Returns the point estimate, the percentile interval, the two-sided bootstrap
    p-value and the 90% interval the TOST reads.
    """
    ca, cb = np.asarray(counts_a, float), np.asarray(counts_b, float)
    na, nb = int(round(ca.sum())), int(round(cb.sum()))
    q = _as_prob(q)
    nan = float("nan")
    if na <= 0 or nb <= 0 or q is None:
        return {"delta": nan, "ci_low": nan, "ci_high": nan, "p_value": nan,
                "tost_low": nan, "tost_high": nan, "n_a": na, "n_b": nb}
    rng = rng or rng_for("delta", *ca.tolist(), "|", *cb.tolist())
    da = jsd_rows(multinomial_shares(rng, na, ca / ca.sum(), B), q)
    db = jsd_rows(multinomial_shares(rng, nb, cb / cb.sum(), B), q)
    samples = da - db
    alpha, beta = 1.0 - ci, 1.0 - tost_ci
    below = np.count_nonzero(samples <= 0)
    above = np.count_nonzero(samples >= 0)
    p = min(1.0, 2.0 * min((below + 1) / (B + 1), (above + 1) / (B + 1)))
    return {
        "delta": jsd(ca, q) - jsd(cb, q),
        "ci_low": float(np.quantile(samples, alpha / 2)),
        "ci_high": float(np.quantile(samples, 1 - alpha / 2)),
        "p_value": float(p),
        "tost_low": float(np.quantile(samples, beta / 2)),
        "tost_high": float(np.quantile(samples, 1 - beta / 2)),
        "n_a": na, "n_b": nb,
    }


_MARGIN_CACHE: Dict[tuple, float] = {}


def tost_margin(q, n_a: int, n_b: int, B: int = DEFAULT_B, quantile: float = 0.95) -> float:
    """
    Equivalence margin derived from the taxonomy and the cell sizes: the 95th
    percentile of |JSD(P1 || T) - JSD(P2 || T)| for independent P1 ~ T at n_a
    and P2 ~ T at n_b. Below it a difference is not separable from multinomial
    noise. Fixed before any image is inspected.
    """
    q = _as_prob(q)
    if q is None or n_a <= 0 or n_b <= 0:
        return float("nan")
    lo, hi = sorted((int(n_a), int(n_b)))
    key = (tuple(np.round(q, 12)), lo, hi, B, quantile)
    if key not in _MARGIN_CACHE:
        rng = rng_for("margin", *key)
        d1 = jsd_rows(multinomial_shares(rng, lo, q, B), q)
        d2 = jsd_rows(multinomial_shares(rng, hi, q, B), q)
        _MARGIN_CACHE[key] = float(np.quantile(np.abs(d1 - d2), quantile))
    return _MARGIN_CACHE[key]


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """BH-adjusted p-values; NaN stays NaN and is not counted in the family."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(m)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    out[valid] = result
    return out


# -----------------------------------------------------------------------------
# Instrument floor, adherence and residual resistance
# -----------------------------------------------------------------------------

def divergence_floor(q, reachable: Sequence[bool]) -> float:
    """
    Lowest JSD an instrument that cannot emit some categories can report: the
    distance from T to the closest distribution on the categories it can emit
    (T restricted to them and renormalized).
    """
    q = _as_prob(q)
    mask = np.asarray(reachable, dtype=bool)
    if q is None:
        return float("nan")
    if mask.all() or q[~mask].sum() == 0:
        return 0.0
    best = np.where(mask, q, 0.0)
    if best.sum() <= 0:
        return float("nan")
    return jsd(best, q)


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def residual_resistance(G: np.ndarray, q, requested_rows: Sequence[bool]) -> float:
    """R(d) = 1 - sum_v T(v) G_vv over the rows that were requested, T renormalized on them."""
    G = np.asarray(G, dtype=float)
    q = np.asarray(q, dtype=float)
    rows = np.asarray(requested_rows, dtype=bool) & np.isfinite(np.diag(G))
    if not rows.any() or q[rows].sum() <= 0:
        return float("nan")
    w = q[rows] / q[rows].sum()
    return float(1.0 - np.sum(w * np.diag(G)[rows]))
