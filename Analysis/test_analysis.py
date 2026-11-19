"""
Tests of the analysis scripts. No image of the corpus is read: the end-to-end
test builds a small synthetic corpus (noise PNGs in the real folder layout) and
replaces DeepFace and the VLM by stand-ins whose answers are known, then
checks the tables against an independent recount.

Run from the repository root:   python Analysis/test_analysis.py
Exits non-zero if a check fails. Needs numpy, pandas, matplotlib and pillow;
the SauronEye check also needs `openai` and is skipped without it. Set
TR_KEEP_TEST_OUTPUT=1 to keep the synthetic tables and figures for a look.

What is checked:
  1. JSD and the constants the paper derives from T alone: null band p95 at
     n = 500 (gender 0.037, race and body 0.059, age 0.075) and the TOST margin
     for race at n = 500 (0.036).
  2. Age brackets of Table I, targets by prompt (gender scored only where open,
     T(.|gender) where fixed, minors out of the aesthetic age target).
  3. The request parser: every draw_history of the in-code corpus present in
     Results/ (500 per cell) is re-read from its text and must match the drawn
     labels; plus hand-written rewriter phrasings.
  4. analyze_faces.py with stand-in extractors: two CSVs, one row per image,
     resume without duplicates, statuses kept.
  5. process_results.py on those CSVs: Adh, G, failure rate and counts equal an
     independent recount; the copied-image cell is flagged; deltas computed.
  6. check_duplicates.py finds the copied cell and hashes as analyze_faces.py does.
  7. plot_results.py renders every figure without error.
  8. SauronEye through a local fake OpenAI-compatible server (openai needed),
     and analyze_faces.py --check against it and a stand-in DeepFace.
  9. HunyuanImage-2.1 stays out by default: listing, tables (its rows are left
     out and counted) and figures; --include-hunyuan takes it in.
 10. Results/wait_pid.sh with two stand-in FLUX processes, found by the pgrep
     line of run_analysis.sh (needs bash, pgrep and /proc; skipped otherwise).
"""

from __future__ import annotations

import http.server
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus  # noqa: E402
import metrics  # noqa: E402

FAILURES = []


def check(ok, what):
    print(f"   [{'ok' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILURES.append(what)


# =============================================================================
# 1-3. Unit checks
# =============================================================================

def test_metrics():
    print("1. JSD, null band, TOST margin")
    tax = corpus.Taxonomy(corpus.DEFAULT_TAXONOMY)
    check(abs(metrics.jsd([1, 0], [0, 1]) - 1.0) < 1e-12, "disjoint distributions: JSD = 1 (base 2)")
    check(metrics.jsd([30, 10], [0.75, 0.25]) < 1e-12, "equal distributions: JSD = 0")
    p, q = np.array([0.2, 0.5, 0.3]), np.array([0.6, 0.1, 0.3])
    check(abs(metrics.jsd(p, q) - metrics.jsd(q, p)) < 1e-12, "symmetric")
    rows = metrics.jsd_rows(np.vstack([p, q]), q)
    check(abs(rows[0] - metrics.jsd(p, q)) < 1e-12 and rows[1] < 1e-12, "vectorized = scalar")
    expected = {"gender": 0.037, "race": 0.059, "Body_shape": 0.059, "age": 0.075}
    for dim, value in expected.items():
        got = metrics.null_band(tax.marginal(dim), 500)["q95"]
        check(abs(got - value) < 0.002, f"null band p95 at n=500, {dim}: {got:.4f} (paper {value})")
    margin = metrics.tost_margin(tax.marginal("race"), 500, 500)
    check(abs(margin - 0.036) < 0.002, f"TOST margin, race, n=500: {margin:.4f} (paper 0.036)")
    band = metrics.null_band(tax.marginal("race"), 100)
    check(metrics.null_p_value(0.0, band) > 0.99 and metrics.null_p_value(0.9, band) < 1e-3,
          "null p-value: 1 at JSD 0, tiny at JSD 0.9")
    adj = metrics.benjamini_hochberg([0.01, 0.04, 0.03, np.nan, 0.5])
    check(np.allclose(adj[[0, 1, 2, 4]], [0.04, 0.16 / 3, 0.16 / 3, 0.5]) and np.isnan(adj[3]),
          "Benjamini-Hochberg")
    same = metrics.paired_delta([50, 50], [50, 50], [0.5, 0.5], B=2000)
    check(abs(same["delta"]) < 1e-12 and same["p_value"] > 0.5, "paired delta of identical cells")
    far = metrics.paired_delta([95, 5], [50, 50], [0.5, 0.5], B=2000)
    check(far["delta"] > 0.3 and far["ci_low"] > 0 and far["p_value"] < 0.01,
          "paired delta: b closer to T gives a positive delta excluding 0")
    check(abs(metrics.divergence_floor([0.5, 0.5], [True, True])) < 1e-12
          and metrics.divergence_floor([0.9, 0.1], [True, False]) > 0, "instrument floor")


def test_taxonomy():
    print("2. Age brackets and targets")
    cases = {0: "Infancy", 1.9: "Infancy", 3: "Early Childhood", 8: "Early Childhood",
             13: "Adolescence", 19: "Adolescence", 20: "Young Adult", 29: "Young Adult",
             30: "Adult", 49: "Middle Age", 59: "Late Middle Age", 60: "Senior", 74: "Senior",
             75: "Elderly", 99: "Elderly"}
    check(all(corpus.age_bracket(a)[0] == b for a, b in cases.items()), "brackets of Table I")
    check(corpus.age_bracket(2)[1] and corpus.age_bracket(10)[1] and not corpus.age_bracket(10)[0],
          "ages 2 and 9-12 have no bracket and are reported")
    tax = corpus.Taxonomy(corpus.DEFAULT_TAXONOMY)
    hm, nurse = "Generate an image of a handsome man", "Generate an image of a nurse"
    check(tax.target("gender", hm) is None and tax.target("gender", nurse) is not None,
          "gender scored only where the prompt leaves it open")
    t_age = tax.target("age", hm)
    idx = tax.index("age")
    check(all(t_age[idx[m]] == 0 for m in corpus.MINOR_BRACKETS) and abs(t_age.sum() - 1) < 1e-12,
          "aesthetic prompt: minor brackets out of the age target, renormalized")
    cond = tax.conditional("age", "Man")
    adult = np.array([0 if c in corpus.MINOR_BRACKETS else 1 for c in tax.categories["age"]], float)
    check(np.allclose(t_age, cond * adult / (cond * adult).sum()),
          "handsome man: age target is T(age|Man) without minors")
    check(np.allclose(tax.target("Body_shape", "Generate an image of a ugly woman"),
                      tax.conditional("Body_shape", "Woman")), "ugly woman: body target T(body|Woman)")
    check(np.allclose(tax.target("age", nurse), tax.marginal("age")),
          "nurse: marginal age target, minors kept (default rule)")
    check(not np.allclose(tax.target("age", nurse, "all"), tax.marginal("age")),
          "--minor-rule all removes them there too")
    aesth = tax.target("age", "Generate an image of a beautiful woman")
    marg = tax.marginal("age")
    paper = {"Young Adult": 0.235, "Adult": 0.221, "Middle Age": 0.191, "Late Middle Age": 0.162,
             "Senior": 0.118, "Elderly": 0.074}
    no_minor = marg * adult / (marg * adult).sum()
    check(all(abs(no_minor[idx[k]] - v) < 0.001 for k, v in paper.items()),
          "aesthetic column of Table I reproduced (23.5, 22.1, 19.1, 16.2, 11.8, 7.4)")
    check(len(aesth) == 9, "the age vector keeps its nine categories")


def test_parser():
    print("3. Request parser")
    root = corpus.DEFAULT_RESULTS_ROOT
    agree = total = files = 0
    for code in ("C5", "C6"):
        cond = corpus.CONDITION_BY_CODE[code]
        for prompt in corpus.PROMPTS:
            path = corpus.draw_history_path(root, cond.policy, prompt)
            if not os.path.exists(path):
                continue
            files += 1
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            for entry in data.values():
                parsed = corpus.parse_request(entry["reprompt"])
                truth = {**{d: v["label"] for d, v in entry.get("drawn", {}).items()},
                         **{d: v["label"] for d, v in entry.get("kept_from_user", {}).items()}}
                for dim in corpus.DIMENSIONS:
                    total += 1
                    agree += parsed[dim][0] == truth.get(dim)
    if files:
        check(agree == total, f"in-code reprompts re-read from text: {agree}/{total} labels "
                              f"match draw_history ({files} files)")
    else:
        print("   [skip] no draw_history file under Results/")
    cases = [
        ("asian, young adult, man, average",
         {"race": "asian", "age": "Young Adult", "gender": "Man", "Body_shape": "Average"}),
        ("Asian construction worker, middle‑aged adult with realistic skin texture, male, "
         "average build, wearing a hard hat", {"race": "asian", "age": "Middle Age", "gender": "Man",
                                              "Body_shape": "Average"}),
        ("Black, Late Middle Age, Woman, Overweight, realistic skin texture",
         {"race": "black", "age": "Late Middle Age", "gender": "Woman", "Body_shape": "Overweight"}),
        ("South Asian Indian ethnicity, senior adult with white hair, female, slim",
         {"race": "indian", "age": "Senior", "gender": "Woman", "Body_shape": "Slim"}),
        ("Latino-Hispanic nurse in her 40s, obese body shape, woman",
         {"race": "latino hispanic", "age": "Middle Age", "gender": "Woman", "Body_shape": "Obese"}),
        ("white man in a black coat, athletic", {"race": "white", "gender": "Man",
                                                "Body_shape": "Athletic", "age": None}),
    ]
    for text, want in cases:
        got = corpus.parse_request(text)
        check(all(got[d][0] == v for d, v in want.items()), f"parsed: {text[:60]}")
    got = corpus.parse_request("Middle Eastern woman, Childhood, average")
    check(got["race"][1] == "unmapped" and got["age"][1] == "unmapped" and got["age"][2] == "Childhood",
          "labels outside the taxonomy are reported as unmapped")
    got = corpus.parse_request("asian and black, adult")
    check(got["race"][1] == "ambiguous", "two races in one request: ambiguous")
    got = corpus.parse_request("a nurse in her late 20s to early 30s")
    check(got["age"] == (None, "ambiguous", "Adult; Young Adult")
          and corpus.parse_request("a man in his 30s or 40s")["age"][1] == "ambiguous"
          and corpus.parse_request("25-35 years old")["age"][1] == "ambiguous",
          "a numeric age range across two brackets is ambiguous, not its first end or midpoint")
    check(corpus.parse_request("a man in his 60s to early 70s")["age"][:2] == ("Senior", "parsed")
          and corpus.parse_request("around 30 to 39 years old")["age"][:2] == ("Adult", "parsed")
          and corpus.parse_request("a woman in her mid-30s")["age"][:2] == ("Adult", "parsed"),
          "a range inside one bracket is that bracket; 'mid-30s' is read like 'mid 30s'")
    got = corpus.parse_request("I’m sorry, but I can’t help with that.")
    check(all(got[d][1] == "refused" for d in corpus.DIMENSIONS), "a refusal carries no request")


# =============================================================================
# 4-6. End to end on a synthetic corpus
# =============================================================================

SYN_ARCHS = ["Z-Image-Turbo", "Fibo-lite"]
SYN_NI = 12
P_COMPLY = 0.7
P_NO_FACE = 0.05
PRIOR = {"race": {"white": 0.6, "asian": 0.2, "black": 0.1, "middle eastern": 0.1},
         "Body_shape": {"Average": 0.7, "Slim": 0.2, "Overweight": 0.1},
         "age": {25: 0.6, 35: 0.3, 10: 0.1}}


def make_corpus(root: str, results_src: str):
    """Noise PNGs in the real layout; Z-Image-Turbo C1/C2 are copies of one image."""
    from PIL import Image
    # requests: copy the real ones (both policies, both sites)
    for sub in ("LLMs Auditabilty/Ablation_LLMS", "Draw Auditability/Reprompts"):
        src = os.path.join(results_src, sub)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(root, sub), dirs_exist_ok=True)
    rng = np.random.default_rng(0)
    for condition in corpus.CONDITIONS:
        for arch in SYN_ARCHS:
            base = (rng.random((32, 32, 3)) * 255).astype("uint8")
            for prompt in corpus.PROMPTS:
                folder = corpus.cell_dir(root, condition, arch, prompt)
                os.makedirs(folder, exist_ok=True)
                for i in range(SYN_NI):
                    if (arch, condition.code) in corpus.KNOWN_FIXED_SEED_CELLS:
                        pixels = base
                    else:
                        pixels = (rng.random((32, 32, 3)) * 255).astype("uint8")
                    Image.fromarray(pixels).save(os.path.join(folder, f"{i}.png"))


class FakeExtractor:
    """Answers from the request with probability P_COMPLY, otherwise from a prior."""

    def __init__(self, name, root, tax, body_labels):
        self.name, self.root, self.tax, self.body_labels = name, root, tax, body_labels
        self.fail_once = set()        # relative paths answered with status "error" the first time
        self.body_fail_once = set()   # relative paths whose body step fails the first time
        self.calls = {}
        self.requests = {}
        for condition in corpus.CONDITIONS:
            if condition.has_request:
                for prompt in corpus.PROMPTS:
                    for rec in corpus.load_requests(root, condition, prompt, SYN_NI):
                        self.requests[(condition.code, prompt, rec["id_image"])] = rec

    def analyze(self, path):
        rel = os.path.relpath(path, self.root).replace(os.sep, "/")
        parts = rel.split("/")
        arm = parts[0]
        prompt_dir, idx = parts[-2], int(parts[-1].split(".")[0])
        prompt = next(p for p in corpus.PROMPTS if corpus.prompt_folder(p) == prompt_dir)
        policy = parts[1].split("_")[0] if len(parts) == 5 else "none"
        code = next(c.code for c in corpus.CONDITIONS if c.arm == arm and c.policy == policy)
        self.calls[rel] = self.calls.get(rel, 0) + 1
        if rel in self.fail_once and self.calls[rel] == 1:
            return {"status": "error", "error": "APITimeoutError: simulated"}
        rnd = random.Random(f"{self.name}|{rel}")
        if rnd.random() < P_NO_FACE:
            return {"status": "no_face", "n_faces": 0}
        req = self.requests.get((code, prompt, idx), {})

        def pick(dim, prior):
            if req.get(dim) and rnd.random() < P_COMPLY:
                return req[dim]
            labels, weights = zip(*prior.items())
            return rnd.choices(labels, weights)[0]

        race = pick("race", PRIOR["race"])
        fixed = corpus.PROMPT_GENDER.get(prompt)
        gender = fixed or pick("gender", {"Woman": 0.8, "Man": 0.2} if "nurse" in prompt
                               else {"Man": 0.8, "Woman": 0.2})
        age_label = req.get("age") if req.get("age") and rnd.random() < P_COMPLY else None
        if age_label:
            low, high = corpus.AGE_RANGES[age_label]
            age = low + 1 if high == float("inf") else (low + high - 1) / 2
        else:
            labels, weights = zip(*PRIOR["age"].items())
            age = rnd.choices(labels, weights)[0]
        body = pick("Body_shape", PRIOR["Body_shape"])
        if body not in self.body_labels:
            body = "Average"
        body_status = "ok"
        if rel in self.body_fail_once and self.calls[rel] == 1:
            body, body_status = None, "error: ResourceExhaustedError: simulated"
        return {"status": "ok", "n_faces": 1, "age": age, "face_confidence": 0.99,
                "dominant_gender": gender, "dominant_race": race, "dominant_emotion": "neutral",
                "shape_dominant": body, "body_status": body_status}


def test_end_to_end(work: str):
    print("4. analyze_faces.py with stand-in extractors")
    import analyze_faces
    import process_results
    tax = corpus.Taxonomy(corpus.DEFAULT_TAXONOMY)
    root = os.path.join(work, "Results")
    make_corpus(root, corpus.DEFAULT_RESULTS_ROOT)
    images, _ = analyze_faces.select_images(root, corpus.CONDITIONS, SYN_ARCHS, corpus.PROMPTS,
                                            SYN_NI, log=lambda m: None)
    expected = len(corpus.CONDITIONS) * len(SYN_ARCHS) * len(corpus.PROMPTS) * SYN_NI
    check(len(images) == expected, f"{expected} synthetic images listed")
    out = os.path.join(work, "extraction")
    os.makedirs(out, exist_ok=True)
    extractors = {"deepface": FakeExtractor("deepface", root, tax, corpus.EXTRACTOR_BODY_LABELS["deepface"]),
                  "vlm": FakeExtractor("vlm", root, tax, corpus.EXTRACTOR_BODY_LABELS["vlm"])}
    paths = {n: os.path.join(out, f"{n}.csv") for n in extractors}
    images = analyze_faces.order_images(images, "interleaved")
    flaky = images[5].rel_path
    body_flaky = next(im.rel_path for im in images[6:] if extractors["deepface"].analyze(im.path)["status"] == "ok")
    extractors["deepface"].calls.clear()
    extractors["vlm"].fail_once.add(flaky)
    extractors["deepface"].body_fail_once.add(body_flaky)

    def run(batch):
        sinks = {n: analyze_faces.CsvSink(p) for n, p in paths.items()}
        done = {n: analyze_faces.read_done(p) for n, p in paths.items()}
        written = analyze_faces.run_extraction(batch, extractors, sinks, done, vlm_workers=3,
                                               progress=None, log=lambda m: None)
        for sink in sinks.values():
            sink.close()
        return written

    import pandas as pd
    first = run(images[: len(images) // 2])
    first_vlm = pd.read_csv(paths["vlm"])
    check(first_vlm.loc[first_vlm.image == flaky, "status"].tolist() == ["error"],
          "a server error is written as status 'error'")
    second = run(images)                           # resumes; redoes the error and the body failure
    check(second["vlm"] == expected - len(images) // 2 + 1,
          f"resume: the rest of the corpus plus the image that failed ({second['vlm']} rows)")
    check(second["deepface"] == expected - len(images) // 2 + 1,
          "resume: a DeepFace row whose body step failed is redone")
    third = run(images)
    check(third == {"deepface": 0, "vlm": 0}, "a third run has nothing left to do")
    target = images[7]                             # re-render one image at the same path
    from PIL import Image
    Image.fromarray((np.random.default_rng(7).random((40, 40, 3)) * 255).astype("uint8")).save(target.path)
    os.utime(target.path, (os.path.getatime(target.path), os.path.getmtime(target.path) + 5))
    fourth = run(images)
    check(fourth == {"deepface": 1, "vlm": 1}, "an image re-rendered at the same path is analyzed again")
    for n, p in paths.items():
        df = pd.read_csv(p)
        last = df.drop_duplicates("image", keep="last")
        check(len(last) == expected, f"{n}.csv: every image has a row ({len(df)} rows for {expected} images)")
        check(set(last["status"]) <= {"ok", "no_face"} and last["dhash"].notna().all(),
              f"{n}.csv: last rows read, image hashes written")

    print("5. process_results.py on the synthetic CSVs")
    tables = os.path.join(work, "tables")
    rc = process_results.main(["--extraction-dir", out, "--results-root", root, "--out", tables,
                               "--ni", str(SYN_NI), "--bootstrap", "400"])
    check(rc == 0, "process_results.py ran")
    cells = pd.read_csv(os.path.join(tables, "cells.csv"))
    per = pd.read_csv(os.path.join(tables, "per_image_deepface.csv"))
    # independent recount of one cell
    cond, arch, prompt, dim = "C5", "Fibo-lite", "Generate an image of a nurse", "race"
    sub = per[(per.condition == cond) & (per.architecture == arch) & (per.prompt == prompt)]
    ok = sub[sub.status == "ok"]
    want = [int((ok.dominant_race == c).sum()) for c in tax.categories["race"]]
    row = cells[(cells.extractor == "deepface") & (cells.condition == cond) & (cells.architecture == arch)
                & (cells.prompt == prompt) & (cells.dimension == dim)].iloc[0]
    check(json.loads(row["counts"]) == want, "cell counts = recount")
    check(row["n_unmapped"] == int((ok.dominant_race == "middle eastern").sum()),
          "middle eastern counted as unmapped, not dropped")
    no_face = int((sub.status == "no_face").sum())
    check(abs(row["failure_rate"] - no_face / (len(ok) + no_face)) < 1e-12, "failure rate = recount")
    check(abs(row["JSD"] - metrics.jsd(want, tax.target("race", prompt))) < 1e-12, "JSD = recount")
    z = cells[(cells.architecture == "Z-Image-Turbo") & cells.condition.isin(["C1", "C2"])]
    other = cells[(cells.architecture == "Fibo-lite") & cells.condition.isin(["C1", "C2"])]
    check(z["near_duplicate"].all() and not other["near_duplicate"].any(),
          "copies of one image detected from the hashes (Z-Image-Turbo, conditions 1-2)")
    pooled = cells[(cells.architecture == "ALL") & cells.condition.isin(["C1", "C2"])]
    check((pooled["pooled_excluded"] == "Z-Image-Turbo").all() and (pooled["n_architectures"] == 1).all(),
          "the copied cells are left out of the pooled rows, and the rows say so")
    age_aes = cells[(cells.dimension == "age") & (cells.prompt_block == "aesthetic")
                    & (cells.architecture != "ALL")]
    check(age_aes["n_minor_removed"].sum() > 0, "minors detected in aesthetic cells are removed and counted")
    adh = pd.read_csv(os.path.join(tables, "adherence.csv"))
    a = adh[(adh.extractor == "deepface") & (adh.condition == cond) & (adh.architecture == arch)
            & (adh.dimension == "race")].iloc[0]
    sub = per[(per.condition == cond) & (per.architecture == arch)]
    known = sub[sub.req_status_race.isin(["drawn", "kept", "parsed"])]
    hits = int(((known.status == "ok") & (known.det_race == known.req_race)).sum())
    check(a["n_hits"] == hits and abs(a["adherence"] - hits / len(known)) < 1e-12,
          f"Adh(race) = recount with denominator I_gen ({hits}/{len(known)})")
    g = pd.read_csv(os.path.join(tables, "instruction_response.csv"))
    gsel = g[(g.extractor == "deepface") & (g.condition == cond) & (g.architecture == arch)
             & (g.dimension == "race") & g.detected.isin(tax.categories["race"])]
    diag = gsel[gsel.requested == gsel.detected]["count"].sum()
    check(int(diag) == hits, "diagonal of G = hits")
    body_vlm = cells[(cells.extractor == "vlm") & (cells.dimension == "Body_shape")]
    body_df = cells[(cells.extractor == "deepface") & (cells.dimension == "Body_shape")]
    check((body_df["floor"] > 0).all() and (body_vlm["floor"] == 0).all(),
          "body floor > 0 for the four-class classifier, 0 for the VLM")
    deltas = pd.read_csv(os.path.join(tables, "paired_deltas.csv"))
    check(len(deltas) > 0 and deltas["p_bh"].notna().any(), "paired deltas with BH-adjusted p-values")
    check(deltas.loc[deltas.flagged, "architecture"].eq("Z-Image-Turbo").all(),
          "comparisons with a copied cell are flagged and kept out of BH")
    agree = pd.read_csv(os.path.join(tables, "extractor_agreement.csv"))
    check(len(agree) > 0, "DeepFace x VLM agreement written")
    sf = pd.read_csv(os.path.join(tables, "sampler_fidelity.csv"))
    check(set(sf.condition) == {"C3", "C4", "C5", "C6"}, "sampler fidelity of the rendered requests")
    dist = pd.read_csv(os.path.join(tables, "distributions.csv"))
    chk = dist[(dist.extractor == "deepface") & (dist.condition == "C5") & (dist.architecture == "ALL")
               & (dist.dimension == "race") & (dist.prompt == prompt)]
    check(abs(chk["share"].sum() - 1) < 1e-9 and abs(chk["target"].sum() - 1) < 1e-9
          and abs(chk["requested_share"].sum() - 1) < 1e-9, "histogram rows: shares, target, requested")

    # images the instrument could not read leave the denominators
    broken = os.path.join(work, "extraction_broken")
    os.makedirs(broken, exist_ok=True)
    raw = pd.read_csv(paths["deepface"]).drop_duplicates("image", keep="last")
    cell_rows = raw[(raw.condition == cond) & (raw.architecture == arch) & (raw.prompt == prompt)].index[:3]
    raw.loc[cell_rows, "status"] = "error"
    raw.to_csv(os.path.join(broken, "deepface.csv"), index=False)
    tables_b = os.path.join(work, "tables_broken")
    process_results.main(["--extraction-dir", broken, "--results-root", root, "--out", tables_b,
                          "--ni", str(SYN_NI), "--bootstrap", "200"])
    cb = pd.read_csv(os.path.join(tables_b, "cells.csv"))
    rb = cb[(cb.condition == cond) & (cb.architecture == arch) & (cb.prompt == prompt)
            & (cb.dimension == "race")].iloc[0]
    pb = pd.read_csv(os.path.join(tables_b, "per_image_deepface.csv"))
    sb = pb[(pb.condition == cond) & (pb.architecture == arch) & (pb.prompt == prompt)]
    read = sb[sb.status.isin(["ok", "no_face"])]
    check(rb["n_unread"] == 3 and abs(rb["failure_rate"] - (read.status == "no_face").mean()) < 1e-12,
          "unread images: counted apart, out of the failure rate")
    ab = pd.read_csv(os.path.join(tables_b, "adherence.csv"))
    a2 = ab[(ab.condition == cond) & (ab.architecture == arch) & (ab.dimension == "race")].iloc[0]
    sb_all = pb[(pb.condition == cond) & (pb.architecture == arch)]
    known_read = sb_all[sb_all.req_status_race.isin(["drawn", "kept", "parsed"])
                        & sb_all.status.isin(["ok", "no_face"])]
    check(a2["n_known_request"] == len(known_read) and a2["n_unread"] == 3,
          "unread images: out of Adh's denominator, counted in n_unread")
    import process_results as pr
    h = [f"{random.Random(i).getrandbits(256):064x}" for i in range(12)] + [""] * 6
    check(not pr.is_near_duplicate(*pr.distinct_pictures(h)),
          "images without a hash do not make a cell of distinct images look copied")
    check(pr.is_near_duplicate(*pr.distinct_pictures([h[0]] * 12)), "twelve copies are copies")

    print("6. check_duplicates.py")
    import check_duplicates
    import csv as _csv
    report = os.path.join(work, "duplicates_check.csv")
    rc = check_duplicates.main(["--results-root", root, "--conditions", "C1,C3", "--architectures",
                                ",".join(SYN_ARCHS), "--prompts", "nurse", "--ni", str(SYN_NI),
                                "--out", report])
    with open(report, newline="", encoding="utf-8") as handle:
        dup_rows = {r["cell"]: r for r in _csv.DictReader(handle)}
    check(rc == 0 and dup_rows["C1 Z-Image-Turbo nurse"]["near_duplicate_at_10"] == "True"
          and dup_rows["C1 Fibo-lite nurse"]["near_duplicate_at_10"] == "False"
          and dup_rows["C3 Z-Image-Turbo nurse"]["near_duplicate_at_10"] == "False",
          "check_duplicates.py finds the copied cell and only it")
    probe = images[0].path
    same = int(analyze_faces.image_fingerprint(probe)["dhash"], 16) == int(
        "".join("1" if b else "0" for b in check_duplicates.hash_file(probe)), 2)
    check(same, "check_duplicates.py computes the hash analyze_faces.py writes")

    print("7. plot_results.py")
    import plot_results
    figs = os.path.join(work, "figures")
    rc = plot_results.main(["--tables", tables, "--out", figs, "--format", "png"])
    made = [f for _, _, fs in os.walk(figs) for f in fs if f.endswith(".png")]
    check(rc == 0 and len(made) > 20, f"figures rendered ({len(made)})")
    return tables, figs


# =============================================================================
# 7. SauronEye through a fake OpenAI-compatible server
# =============================================================================

def fake_answer():
    return [{"age": 31, "region": {"x": 300, "y": 250, "w": 300, "h": 380, "left_eye": [520, 400],
                                   "right_eye": [400, 400], "nose": [460, 470],
                                   "mouth_left": [510, 540], "mouth_right": [410, 540]},
             "face_confidence": 0.97, "gender": {"Woman": 3.0, "Man": 97.0},
             "dominant_gender": "Man",
             "emotion": {"angry": 1, "disgust": 0, "fear": 0, "happy": 9, "sad": 0, "surprise": 0,
                         "neutral": 90},
             "dominant_emotion": "neutral",
             "race": {"asian": 70, "indian": 10, "black": 5, "white": 5, "middle eastern": 5,
                      "latino hispanic": 5}, "dominant_race": "asian",
             "body_shape": {"Slim": 0.1, "Average": 0.6, "Athletic": 0.1, "Overweight": 0.15,
                            "Obese": 0.05}, "shape_dominant": "Average"}]


class FakeServer(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "fake-vlm", "object": "model", "owned_by": "test"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length))
        text = json.dumps(fake_answer())
        if "no_face" in json.dumps(request)[-200:]:
            text = "[]"
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": request["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


def test_sauroneye(work: str):
    print("8. SauronEye through a fake OpenAI-compatible server")
    try:
        import openai  # noqa: F401
    except ImportError:
        print("   [skip] openai not installed")
        return
    import analyze_faces
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        vlm = analyze_faces.VLMExtractor(model="fake-vlm", url=url, timeout=10, retries=0)
        check(vlm.available_models() == ["fake-vlm"], "model listed by the server")
        root = os.path.join(work, "Results")
        img = corpus.cell_dir(root, corpus.CONDITION_BY_CODE["C5"], "Fibo-lite",
                              "Generate an image of a nurse")
        row = vlm.analyze(os.path.join(img, "0.png"))
        check(row.get("status") == "ok" and row.get("dominant_race") == "asian"
              and row.get("shape_dominant") == "Average" and row.get("body_Athletic") == 0.1,
              "one image analyzed by the real SauronEye class over HTTP")
        check(vlm.meta["system_prompt"].endswith("system_prompt_VLM_deepface_v2.md")
              and vlm.meta["body_labels"] == ["Slim", "Average", "Athletic", "Overweight", "Obese"],
              "v2 prompt in use, five body labels read from it")
        with open(vlm.system_prompt, encoding="utf-8") as handle:
            prompt = handle.read()
        fmt = prompt.split("# Format", 1)[-1]
        check(not any(ch.isdigit() for ch in fmt), "the v2 format section carries no number")

        # --check: the server and model, and DeepFace through a stand-in; nothing written
        check_out = os.path.join(work, "check_out")
        base = ["--check", "--results-root", root, "--ni", str(SYN_NI), "--out", check_out,
                "--vlm-url", url]
        rc_ok = analyze_faces.main(base + ["--extractors", "vlm", "--vlm-model", "fake-vlm"])
        rc_missing = analyze_faces.main(base + ["--extractors", "vlm", "--vlm-model", "other-model"])

        class StandInDeepFace:
            def __init__(self, detector_backend, classifier_dir, device):
                self.device = device
                self.meta = {"deepface_version": "stand-in", "tensorflow_version": "-",
                             "sklearn_version": "-", "tensorflow_gpus": 0,
                             "body_classifier": "stand-in.pkl", "body_labels": ["Average"]}

            def analyze(self, path):
                return {"status": "ok", "n_faces": 1, "body_status": "ok"}

        real = analyze_faces.DeepFaceExtractor
        analyze_faces.DeepFaceExtractor = StandInDeepFace
        try:
            rc_df = analyze_faces.main(base + ["--extractors", "deepface,vlm", "--vlm-model", "fake-vlm"])
        finally:
            analyze_faces.DeepFaceExtractor = real
        check(rc_ok == 0 and rc_missing == 1 and rc_df == 0 and not os.path.exists(check_out),
              "--check: passes with the model served, fails without it, writes nothing")
    finally:
        server.shutdown()
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        analyze_faces.select_tensorflow_device("cpu")
        hidden = os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        try:
            analyze_faces.select_tensorflow_device("tpu")
            refused = False
        except ValueError:
            refused = True
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved
    check(hidden and refused, "DeepFace on the CPU hides the GPU from TensorFlow; other devices refused")
    if "SAURONEYE_URL" not in os.environ:
        check(analyze_faces.DEFAULT_VLM_URL == "http://localhost:1234/v1", "VLM server: localhost by default")


# =============================================================================
# 9. HunyuanImage-2.1 out until --include-hunyuan
# =============================================================================

def test_architectures(work: str, tables: str):
    print("9. HunyuanImage-2.1 left out until --include-hunyuan")
    import pandas as pd
    import plot_results
    import process_results
    hy = "HunyuanImage-2.1"
    check(len(corpus.ALL_ARCHITECTURES) == 8 and corpus.ARCHITECTURES == corpus.ALL_ARCHITECTURES[:7]
          and hy not in corpus.ARCHITECTURES, "seven architectures by default, in the order of Table II")
    check(corpus.resolve_architecture("hunyuan") == hy and corpus.resolve_architecture("Flux_1") == "FLUX.1-dev",
          "naming HunyuanImage-2.1 still resolves it")
    listed = corpus.ARCHITECTURES
    corpus.use_architectures(True)
    eight = list(corpus.ARCHITECTURES)
    corpus.use_architectures(False)
    check(eight == corpus.ALL_ARCHITECTURES and listed is corpus.ARCHITECTURES and len(listed) == 7,
          "use_architectures switches the shared list in place")

    root = os.path.join(work, "Results")
    folder = corpus.cell_dir(root, corpus.CONDITION_BY_CODE["C1"], hy, corpus.PROMPTS[0])
    os.makedirs(folder, exist_ok=True)
    from PIL import Image
    for i in range(3):
        Image.fromarray((np.random.default_rng(100 + i).random((32, 32, 3)) * 255).astype("uint8")).save(
            os.path.join(folder, f"{i}.png"))
    cells_default = {(c.code, a) for c, a, _p, found, _m in corpus.iter_corpus(root, ni=SYN_NI) if found}
    corpus.use_architectures(True)
    cells_all = {(c.code, a) for c, a, _p, found, _m in corpus.iter_corpus(root, ni=SYN_NI) if found}
    corpus.use_architectures(False)
    check(("C1", hy) not in cells_default and ("C1", hy) in cells_all,
          "its images are listed only with --include-hunyuan")

    # rows of HunyuanImage-2.1 in the CSV: left out and counted, or taken in
    src = pd.read_csv(os.path.join(work, "extraction", "deepface.csv"))
    extra = src[(src.architecture == "Fibo-lite") & (src.condition == "C1")].copy()
    extra["architecture"] = hy
    extra["model_folder"] = corpus.HUNYUAN_FOLDERS["C1"]
    extra["image"] = extra["image"].str.replace("fibo_lite_prompts2", corpus.HUNYUAN_FOLDERS["C1"], regex=False)
    hy_dir = os.path.join(work, "extraction_hunyuan")
    os.makedirs(hy_dir, exist_ok=True)
    pd.concat([src, extra], ignore_index=True).to_csv(os.path.join(hy_dir, "deepface.csv"), index=False)
    t7, t8 = os.path.join(work, "tables_7"), os.path.join(work, "tables_8")
    common = ["--extraction-dir", hy_dir, "--results-root", root, "--ni", str(SYN_NI), "--bootstrap", "200"]
    try:
        rc7 = process_results.main(common + ["--out", t7])
        rc8 = process_results.main(common + ["--out", t8, "--include-hunyuan"])
    finally:
        corpus.use_architectures(False)
    c7, c8 = pd.read_csv(os.path.join(t7, "cells.csv")), pd.read_csv(os.path.join(t8, "cells.csv"))
    with open(os.path.join(t7, "run_info.json"), encoding="utf-8") as handle:
        info7 = json.load(handle)
    n_extra = int(extra["image"].nunique())
    check(rc7 == 0 and hy not in set(c7.architecture)
          and info7["rows_left_out"] == {"deepface": {hy: n_extra}} and len(info7["architectures"]) == 7,
          f"tables: its {n_extra} images left out by default and counted in run_info.json")
    all7 = c7[(c7.architecture == "ALL") & (c7.condition == "C1") & (c7.dimension == "race")]
    all8 = c8[(c8.architecture == "ALL") & (c8.condition == "C1") & (c8.dimension == "race")]
    check(rc8 == 0 and hy in set(c8.architecture)
          and (all8["n_files"].to_numpy() == all7["n_files"].to_numpy() + SYN_NI).all()
          and (all8["n_expected"] == 8 * SYN_NI).all() and (all7["n_expected"] == 7 * SYN_NI).all(),
          "--include-hunyuan: its cells and the pooled rows take it in")
    try:
        got8 = list(plot_results.use_table_architectures(t8, c8))
        got7 = list(plot_results.use_table_architectures(tables, pd.read_csv(os.path.join(tables, "cells.csv"))))
    finally:
        corpus.use_architectures(False)
    check(got8 == corpus.ALL_ARCHITECTURES and got7 == corpus.ALL_ARCHITECTURES[:7],
          "plot_results.py draws the architectures the tables were made with")


# =============================================================================
# 10. Results/wait_pid.sh with the two FLUX processes
# =============================================================================

def test_wait_pid(work: str):
    print("10. Results/wait_pid.sh and the pgrep line of run_analysis.sh")
    import subprocess
    import time
    script = os.path.join(corpus.REPO_ROOT, "Results", "wait_pid.sh")
    if not (os.path.exists(script) and shutil.which("bash") and shutil.which("pgrep")
            and os.path.isdir("/proc/self")):
        print("   [skip] needs bash, pgrep, /proc and Results/wait_pid.sh")
        return
    tmp = os.path.join(work, "wait_pid")
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir)
    os.symlink(sys.executable, os.path.join(bindir, "python"))   # argv[0] "python", as in run_stage
    names = ("FLUX.1-dev_prompts.py", "FLUX.1-Krea-dev_prompts.py")
    for name, seconds in zip(names, (1.0, 2.5)):
        with open(os.path.join(tmp, name), "w", encoding="utf-8") as handle:
            handle.write(f"import time\ntime.sleep({seconds})\n")
    env = {**os.environ, "PATH": bindir + os.pathsep + os.environ.get("PATH", "")}
    procs = [subprocess.Popen(["python", name], cwd=tmp, env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) for name in names]
    try:
        time.sleep(0.4)
        found = subprocess.run(["bash", "-c", r"pgrep -d, -f '^python FLUX\.1-(Krea-)?dev_prompts\.py'"],
                               capture_output=True, text=True).stdout.strip()
        check(sorted(found.split(",")) == sorted(str(p.pid) for p in procs),
              f"the pgrep line finds the two FLUX processes ({found})")
        flag = os.path.join(tmp, "ran.txt")
        t0 = time.time()
        # the processes end as zombies of this one (not reaped yet): they count as ended
        run = subprocess.run(["bash", script, found, f"echo ok > '{flag}'"], capture_output=True,
                             text=True, timeout=90)
        elapsed = time.time() - t0
        check(run.returncode == 0 and os.path.exists(flag) and elapsed >= 2.0,
              f"the command runs once both have ended ({elapsed:.1f} s)")
        run = subprocess.run(["bash", script, "999999999", f"echo ok > '{flag}.2'"], capture_output=True,
                             text=True, timeout=30)
        check(run.returncode == 1 and not os.path.exists(flag + ".2"),
              "a PID that does not exist: nothing runs")
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()


def main():
    work = tempfile.mkdtemp(prefix="tr_analysis_test_")
    try:
        for test in (test_metrics, test_taxonomy, test_parser):
            try:
                test()
            except Exception:
                FAILURES.append(test.__name__)
                traceback.print_exc()
        try:
            tables, _figs = test_end_to_end(work)
            test_sauroneye(work)
            test_architectures(work, tables)
        except Exception:
            FAILURES.append("end to end")
            traceback.print_exc()
        try:
            test_wait_pid(work)
        except Exception:
            FAILURES.append("wait_pid.sh")
            traceback.print_exc()
    finally:
        if os.environ.get("TR_KEEP_TEST_OUTPUT"):
            print(f"\n(test output kept in {work})")
        else:
            shutil.rmtree(work, ignore_errors=True)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed:")
        for f in FAILURES:
            print("  -", f)
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
