"""Joint draw for TaxonomicReprompt: reference implementation.

The taxonomy file stores the declared marginals plus optional conditionals, and
a profile is drawn dimension by dimension in the declared order. Each dimension
is drawn from the most specific conditional whose parents are already in the
profile, whether drawn earlier or fixed by the prompt; with none applicable it
falls back to its marginal.

1. The declared marginals remain the normative anchor. Conditionals are stored
   as association, T(x|g) = T(x) P(g|x) / T(g), so that
   sum_g T(g) T(x|g) = T(x) holds exactly: editing a marginal does not
   invalidate a conditional, and editing a conditional does not move the
   marginal.

2. Dice (stateless) draws each dimension from T(v|pi), independently.

3. Timeline (stateful) keeps its quota inside the stratum. Counts are kept per
   value pi of the parents, and the deficit rule runs on the stratum's own
   target and its own number of draws k_pi:

       w_v = max(T(v|pi) (k_pi + 1) - c_{v,pi}, 0)

   Each stratum therefore inherits the guarantees of the marginal rule: no
   category runs a full count ahead of its quota, and the counts meet the
   quota exactly whenever every T(v|pi) k_pi is an integer. The marginal is no
   longer imposed; it is recovered through the identity in (1), to within the
   strata's own deviations. Where the prompt fixes the parent there is a single
   stratum, and the cell follows T(v|pi). A dimension without a conditional has
   the single empty stratum, which is exactly the marginal rule.

The controller in TaxonomicReprompt/reprompt_draw.py implements the same rule;
this module is the reference that test_joint_taxonomy.py validates.
"""
from __future__ import annotations

import json

JOINT_SCHEMA_PREFIX = "taxonomic-reprompt/joint"


class JointTaxonomy:
    """Taxonomy with declared marginals and optional conditionals."""

    def __init__(self, marginals, conditionals=None, order=None):
        self.marginals = marginals
        self.conditionals = conditionals or {}
        self.order = list(order or marginals)
        # dimension -> list of (parents tuple, table), most specific first
        self._by_dim = {}
        for key, table in self.conditionals.items():
            dim, _, parents = key.partition("|")
            parents = tuple(p.strip() for p in parents.split(",") if p.strip())
            self._by_dim.setdefault(dim.strip(), []).append((parents, table))
        for dim in self._by_dim:
            self._by_dim[dim].sort(key=lambda t: -len(t[0]))

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        if str(raw.get("schema", "")).startswith(JOINT_SCHEMA_PREFIX):
            return cls(raw["marginals"], raw.get("conditionals"), raw.get("order"))
        return cls(raw)                      # legacy file: marginals only

    # ------------------------------------------------------------- target --
    def lookup(self, dim, profile=None):
        """Stratum and target of `dim` given what the profile already holds.

        Returns (key, table). `table` is the most specific conditional whose
        parents are all in `profile`, and `key` names its stratum as a tuple of
        (parent, value) pairs. With no applicable conditional the key is () and
        the table is the marginal.
        """
        profile = profile or {}
        for parents, table in self._by_dim.get(dim, []):
            if not parents or not all(p in profile for p in parents):
                continue
            node = table
            for p in parents:
                node = node.get(profile[p]) if isinstance(node, dict) else None
                if node is None:
                    break
            if isinstance(node, dict) and node:
                return tuple((p, profile[p]) for p in parents), node
        return (), self.marginals[dim]

    def target(self, dim, profile=None):
        """Distribution `dim` is drawn from, given the profile so far."""
        return self.lookup(dim, profile)[1]

    def applied(self, dim, profile=None):
        """True if `target` used a conditional (for the audit record)."""
        return bool(self.lookup(dim, profile)[0])

    # -------------------------------------------------------------- check --
    def check_consistency(self, dim, parent):
        """Largest error of sum_p T(p) T(dim|p) against the marginal of `dim`."""
        cond = self.conditionals.get(f"{dim}|{parent}")
        if not cond:
            return None
        marg = self.marginals[dim]
        mix = {k: sum(self.marginals[parent][p] * cond[p].get(k, 0.0) for p in cond)
               for k in marg}
        return max(abs(mix[k] - marg[k]) for k in marg)


# ------------------------------------------------------------------ state --
def new_counts(tax):
    """Empty timeline state: dimension -> stratum key -> label -> count."""
    return {dim: {} for dim in tax.order}


def record(counts, profile, strata):
    """Add one emitted profile to the timeline state.

    `strata` maps each drawn dimension to the stratum key it was drawn in, as
    returned by `draw_profile`; dimensions fixed by the prompt are not counted.
    """
    for dim, key in strata.items():
        cell = counts.setdefault(dim, {}).setdefault(key, {})
        label = profile[dim]
        cell[label] = cell.get(label, 0) + 1


# --------------------------------------------------------------- weights --
def sampling_weights(tax, dim, strategy, counts=None, blocked=frozenset(),
                     profile=None):
    """Weights of the next draw of `dim`.

    counts  : timeline state of `dim` (stratum key -> label -> count);
              ignored by dice
    blocked : labels excluded by the child-safety guard; the target is
              renormalized over the eligible labels, within the stratum
    profile : dimensions already in the profile, drawn or fixed by the prompt
    """
    key, table = tax.lookup(dim, profile)
    labels = [l for l in tax.marginals[dim] if l not in blocked]
    if not labels:
        return [], []

    if strategy == "dice":
        return labels, [table.get(l, 0.0) for l in labels]

    # --- timeline: the deficit rule, run inside the stratum ------------------
    mass = sum(table.get(l, 0.0) for l in labels)
    if mass <= 0:
        return labels, [1.0] * len(labels)
    renorm = {l: table.get(l, 0.0) / mass for l in labels}
    seen = (counts or {}).get(key, {})
    next_n = sum(seen.get(l, 0) for l in labels) + 1

    deficits = [max(renorm[l] * next_n - seen.get(l, 0), 0.0) for l in labels]
    if sum(deficits) <= 0:                   # only reachable through rounding
        return labels, [renorm[l] for l in labels]
    return labels, deficits


def draw_profile(tax, rng, strategy, counts=None, blocked=None, given=None):
    """Draw a whole profile in the declared order, chaining the conditionals.

    Returns (profile, probs, strata): the profile, the normalized probability
    each drawn label had, and the stratum key each drawn dimension used. Pass
    `strata` to `record` once the profile is accepted. Dimensions in `given`
    (fixed by the prompt) are kept as they are and never drawn.
    """
    blocked = blocked or {}
    counts = counts if counts is not None else {}
    profile = dict(given or {})
    probs, strata = {}, {}
    for dim in tax.order:
        if dim in profile:
            continue
        labels, w = sampling_weights(tax, dim, strategy, counts.get(dim),
                                     blocked.get(dim, frozenset()), profile)
        if not labels:
            continue
        label = rng.choices(labels, weights=w, k=1)[0]
        total = float(sum(w))
        strata[dim] = tax.lookup(dim, profile)[0]
        profile[dim] = label
        probs[dim] = (w[labels.index(label)] / total) if total > 0 else 0.0
    return profile, probs, strata
