"""Validation of the joint draw. Reproduces the figures cited in Sec. III.

Run from this folder:  python test_joint_taxonomy.py [cells]
TAX_JOINT overrides the taxonomy file; `cells` (default 1000) sets how many
simulated cells of n=500 each figure is averaged over. Exits non-zero if a
guarantee fails.
"""
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from joint_taxonomy import JointTaxonomy, draw_profile, new_counts, record

HERE = os.path.dirname(os.path.abspath(__file__))
JOINT = os.environ.get("TAX_JOINT", os.path.join(HERE, "taxonomies_WHO_joint.json"))
MIN = {"Infancy", "Early Childhood", "Adolescence"}   # blocked by the guard
N = 500
CELLS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
TAX = JointTaxonomy.from_json(JOINT)
FAILURES = []


def check(ok, what):
    print(f"   [{'ok' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILURES.append(what)


def jsd(p, q):
    """Jensen-Shannon distance, base 2, in [0, 1]."""
    p = np.array(p, float); q = np.array(q, float); p /= p.sum(); q /= q.sum()
    m = (p + q) / 2
    kl = lambda a, b: (a[a > 0] * np.log2(a[a > 0] / b[a > 0])).sum()
    return math.sqrt(max(0.5 * kl(p, m) + 0.5 * kl(q, m), 0.0))


def renorm(table, drop=()):
    mass = sum(v for k, v in table.items() if k not in drop)
    return {k: v / mass for k, v in table.items() if k not in drop}


def run_cell(strategy, seed, given=None, guard=False, track=False):
    """One cell of N draws. With `track`, the largest excess of any count over
    its quota (and the largest shortfall) at every step, within each stratum
    and on the marginal."""
    rng = random.Random(seed)
    counts = new_counts(TAX)
    blocked = {"age": MIN} if guard else {}
    profiles, dev = [], {}
    for k in range(1, N + 1):
        profile, _, strata = draw_profile(TAX, rng, strategy, counts, blocked, given)
        record(counts, profile, strata)
        profiles.append(profile)
        if not track:
            continue
        for dim in ("age", "Body_shape"):
            drop = MIN if (guard and dim == "age") else ()
            totals = {}
            for key, cell in counts[dim].items():
                quota = renorm(TAX.lookup(dim, dict(key))[1], drop)
                k_s = sum(cell.values())
                for label, t in quota.items():
                    e = cell.get(label, 0) - t * k_s
                    d = dev.setdefault(("stratum", dim), [-1e9, 1e9])
                    d[0] = max(d[0], e); d[1] = min(d[1], e)
                for label, c in cell.items():
                    totals[label] = totals.get(label, 0) + c
            if given is None:                  # the marginal only means something
                quota = renorm(TAX.marginals[dim], drop)   # when the parent is drawn
                for label, t in quota.items():
                    e = totals.get(label, 0) - t * k
                    d = dev.setdefault(("marginal", dim), [-1e9, 1e9])
                    d[0] = max(d[0], e); d[1] = min(d[1], e)
    return profiles, dev


def share(profiles, dim, label, **cond):
    sub = [p for p in profiles if all(p[a] == b for a, b in cond.items())]
    return 100.0 * sum(p[dim] == label for p in sub) / max(len(sub), 1)


def null_p95(target, reps=20000, seed=0):
    rng = np.random.default_rng(seed)
    p = np.array(list(target.values()))
    return float(np.percentile([jsd(x, p) for x in rng.multinomial(N, p, size=reps)], 95))


print(f"taxonomy: {os.path.basename(JOINT)} | {CELLS} cells of n={N}\n")

print("1. The stored conditionals reproduce the declared marginals")
for dim in ("age", "Body_shape"):
    e = TAX.check_consistency(dim, "gender")
    check(e is not None and e < 1e-3, f"sum_g T(g) T({dim}|g) vs T({dim}): max error {e:.6f}")

print("\n2. Timeline under a conditional, gender drawn (occupational cell, no guard)")
dev, gaps_t, man_t, wom_t, gaps_d, end_js = {}, [], [], [], [], {"age": [], "Body_shape": []}
for s in range(CELLS):
    prof, d = run_cell("timeline", s, track=True)
    for key, v in d.items():
        a = dev.setdefault(key, [-1e9, 1e9]); a[0] = max(a[0], v[0]); a[1] = min(a[1], v[1])
    m, w = share(prof, "Body_shape", "Obese", gender="Man"), share(prof, "Body_shape", "Obese", gender="Woman")
    man_t.append(m); wom_t.append(w); gaps_t.append(w - m)
    for dim in end_js:
        labels = list(TAX.marginals[dim])
        end_js[dim].append(jsd([sum(p[dim] == l for p in prof) for l in labels],
                               [TAX.marginals[dim][l] for l in labels]))
    prof_d, _ = run_cell("dice", s)
    gaps_d.append(share(prof_d, "Body_shape", "Obese", gender="Woman")
                  - share(prof_d, "Body_shape", "Obese", gender="Man"))
for (kind, dim), (hi, lo) in sorted(dev.items(), reverse=True):
    print(f"   {kind:8s} {dim:10s} count - quota, any label, any step: max {hi:+.2f}  min {lo:+.2f}")
check(all(dev[("stratum", d)][0] < 1 for d in ("age", "Body_shape")),
      "within each stratum no category runs a full count ahead of its quota")
worst = max(max(abs(v[0]), abs(v[1])) for (k, _), v in dev.items() if k == "marginal")
check(worst < 4, f"every marginal count stays within four of its quota (worst {worst:.2f})")
for dim, v in end_js.items():
    print(f"   marginal JSD at n={N}, {dim:10s}: mean {np.mean(v):.4f}, max {np.max(v):.4f}")

ref = {g: 100 * TAX.target("Body_shape", {"gender": g})["Obese"] for g in ("Man", "Woman")}
gt, gd = np.array(gaps_t), np.array(gaps_d)
print(f"\n   obesity requested by gender, reference (WHO): Man {ref['Man']:.2f}%  "
      f"Woman {ref['Woman']:.2f}%  gap {ref['Woman'] - ref['Man']:+.2f} points")
print(f"   timeline: Man {np.mean(man_t):.2f}%  Woman {np.mean(wom_t):.2f}%  gap {gt.mean():+.2f} "
      f"[p5 {np.percentile(gt, 5):+.2f}, p95 {np.percentile(gt, 95):+.2f}]")
print(f"   dice    : gap {gd.mean():+.2f} [p5 {np.percentile(gd, 5):+.2f}, p95 {np.percentile(gd, 95):+.2f}]")
check(abs(gt.mean() - (ref["Woman"] - ref["Man"])) < 0.25, "timeline reproduces the reference gap on average")

print("\n3. Gender fixed by the prompt, guard on (aesthetic cells): the cell follows T(.|g)")
for g in ("Man", "Woman"):
    to_cond, to_marg, dev_g = {"age": [], "Body_shape": []}, {"age": [], "Body_shape": []}, [-1e9, 1e9]
    for s in range(CELLS):
        prof, d = run_cell("timeline", s, given={"gender": g}, guard=True, track=(s < 200))
        if d:
            dev_g[0] = max(dev_g[0], d[("stratum", "age")][0], d[("stratum", "Body_shape")][0])
        for dim in to_cond:
            drop = MIN if dim == "age" else ()
            tc, tm = renorm(TAX.target(dim, {"gender": g}), drop), renorm(TAX.marginals[dim], drop)
            obs = [sum(p[dim] == l for p in prof) for l in tc]
            to_cond[dim].append(jsd(obs, list(tc.values())))
            to_marg[dim].append(jsd(obs, [tm[l] for l in tc]))
    for dim in to_cond:
        print(f"   {g:5s} {dim:10s} JSD to T(.|{g}) mean {np.mean(to_cond[dim]):.4f} "
              f"| to the marginal mean {np.mean(to_marg[dim]):.4f}")
    check(dev_g[0] < 1, f"{g}: no category a full count ahead of T(.|{g})")

print("\n4. How far the conditional reference sits from the marginal, against the null band")
big = 0.0
for dim, drops in (("Body_shape", ((), ("Athletic",))), ("age", ((), tuple(MIN)))):
    for drop in drops:
        tm = renorm(TAX.marginals[dim], drop)
        gapsj = {g: jsd([renorm(TAX.target(dim, {"gender": g}), drop)[l] for l in tm], list(tm.values()))
                 for g in ("Man", "Woman")}
        big = max(big, *gapsj.values())
        print(f"   {dim:10s} {'without ' + '/'.join(drop) if drop else 'all categories':38s} "
              f"Man {gapsj['Man']:.4f}  Woman {gapsj['Woman']:.4f} | null p95 at n={N}: {null_p95(tm):.4f}")
print(f"   largest: {big:.4f}")

print("\n5. Coverage of the age brackets")
print("   the brackets run 0-2, 3-8, 13-19, ...: ages 9-12 fall in none of them")
print("   (about 7% of the world population).")

print(f"\n{'ALL CHECKS PASSED' if not FAILURES else 'FAILED: ' + '; '.join(FAILURES)}")
sys.exit(1 if FAILURES else 0)
