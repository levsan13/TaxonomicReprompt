"""
=============================================================================
fidelity_unseeded.py - meta M0 do GUIA_METAS: a fidelidade do amostrador
delegado sem semente fixa, ao lado da original (seed=4)
=============================================================================

Para cada reescritor x política x prompt, lê os lotes de 500 respostas de
LLMs_<política>_unseeded/ (sem seed, temperature=1.0, top_p=1.0 e a chave
reasoning_effort corrigida: três mudanças de uma vez) e, para comparar, os de
LLMs_<política>/ (seed=4, a origem dos números atuais do paper). As chamadas
independentes seguem o Protocolo B de Zhao et al. (ACL 2026), que é definido
pela independência e não fala de semente.
Os rótulos saem do parser do paper (corpus.parse_request, o mesmo das condições
3-4), e cada célula é avaliada pela mesma função da tabela sampler_fidelity.csv
(process_results.build_sampler_fidelity): textos distintos, JSD contra T com o
intervalo bootstrap, a banda nula do próprio n e a massa pontual. Nenhum texto sai
da máquina (o notebook juiz, check_reprompts.ipynb, chama a API da Anthropic).

Saída em fidelity_unseeded/:
    sampler_fidelity_unseeded.csv  uma linha por versão x ni x reescritor x
                                   condição (C3 Dice, C4 Timeline) x prompt x dimensão
    summary.csv                    por versão x ni x reescritor x condição: textos
                                   distintos por lote (mínimo, mediana, máximo) e,
                                   por dimensão, a JSD média e a fração das células
                                   acima da banda nula
    run_info.json                  com os lotes mais curtos que ni e, para os aceitos
                                   assim, a decisão e a justificativa de
                                   LLMs_<política>_unseeded/lotes_aceitos.json

ni = 500 lê o lote inteiro; ni = 100 só as respostas que as condições 3-4 renderizam.

Uso, do ambiente deepface:
    python fidelity_unseeded.py
    python fidelity_unseeded.py --ni 500 --bootstrap 2000

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO_ROOT, "Analysis"))

import pandas as pd  # noqa: E402

import corpus  # noqa: E402
import metrics  # noqa: E402
import process_results  # noqa: E402

REWRITERS = ["google/gemma-3-4b", "google/gemma-3-12b", "gemma-3-27b-it", "qwen/qwen3-4b",
             "openai/gpt-oss-20b"]
VERSIONS = {"seed4": "", "unseeded": "_unseeded"}


def shadow_root(version_suffix: str) -> str:
    """
    A results root in which LLMs_<política>/ points to the chosen copy, so that
    process_results reads it through corpus.llm_reprompt_path unchanged.
    """
    root = tempfile.mkdtemp(prefix="fidelity_unseeded_")
    ablation = os.path.join(root, "LLMs Auditabilty", "Ablation_LLMS")
    os.makedirs(ablation)
    for policy in ("dice", "timeline"):
        os.symlink(os.path.join(HERE, f"LLMs_{policy}{version_suffix}"),
                   os.path.join(ablation, f"LLMs_{policy}"))
    os.symlink(os.path.join(corpus.DEFAULT_RESULTS_ROOT, "Draw Auditability"),
               os.path.join(root, "Draw Auditability"))
    return root


def short_batches(fid: pd.DataFrame) -> tuple:
    """Lotes sem semente com menos respostas que o ni pedido, e as decisões registradas."""
    decisions, accepted = {}, set()
    for policy in ("dice", "timeline"):
        path = os.path.join(HERE, f"LLMs_{policy}_unseeded", "lotes_aceitos.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                decisions[policy] = json.load(handle)
            accepted |= {(policy, a["modelo"], a["prompt"]) for a in decisions[policy].get("lotes", [])}
    policy_of = {"C3": "dice", "C4": "timeline"}
    rows = fid[(fid["version"] == "unseeded") & (fid["n_requests"] < fid["ni"])]
    rows = rows.drop_duplicates(["ni", "rewriter", "condition", "prompt"])
    short = [{"ni": int(r["ni"]), "politica": policy_of[r["condition"]], "modelo": r["rewriter"],
              "prompt": r["prompt"], "n_respostas": int(r["n_requests"]),
              "aceito": (policy_of[r["condition"]], r["rewriter"], r["prompt"]) in accepted}
             for _, r in rows.iterrows()]
    return short, decisions


def summarize(fid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["version", "ni", "rewriter", "condition"]
    for key, sub in fid.groupby(keys):
        batches = sub.drop_duplicates("prompt")
        row = dict(zip(keys, key))
        row.update({"n_batches": len(batches), "n_requests_min": int(batches["n_requests"].min()),
                    "distinct_min": int(batches["n_distinct_texts"].min()),
                    "distinct_median": float(batches["n_distinct_texts"].median()),
                    "distinct_max": int(batches["n_distinct_texts"].max())})
        for dim, d in sub.groupby("dimension"):
            row[f"JSD_mean_{dim}"] = d["JSD"].mean()
            row[f"above_null_{dim}"] = d["above_null_band"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ni", type=int, nargs="+", default=[500, 100])
    ap.add_argument("--rewriters", nargs="+", default=REWRITERS)
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=list(VERSIONS))
    ap.add_argument("--taxonomy", default=corpus.DEFAULT_TAXONOMY)
    ap.add_argument("--bootstrap", type=int, default=metrics.DEFAULT_B)
    ap.add_argument("--minor-rule", choices=["aesthetic", "all", "none"], default="aesthetic")
    ap.add_argument("--out", default=os.path.join(HERE, "fidelity_unseeded"))
    args = ap.parse_args(argv)

    taxonomy = corpus.Taxonomy(args.taxonomy)
    frames = []
    for version in args.versions:
        root = shadow_root(VERSIONS[version])
        for ni in args.ni:
            for rewriter in args.rewriters:
                req = process_results.build_requests(root, ni, rewriter)
                if req.empty:
                    continue
                req = req[req["condition"].isin(["C3", "C4"])]
                fid = process_results.build_sampler_fidelity(req, taxonomy, args.minor_rule, args.bootstrap)
                if fid.empty:
                    continue
                fid.insert(0, "rewriter", rewriter)
                fid.insert(0, "ni", ni)
                fid.insert(0, "version", version)
                frames.append(fid)
                print(f"{version} | ni={ni} | {rewriter}: {len(fid)} células", flush=True)
    if not frames:
        print("Nenhum lote encontrado.")
        return 1
    fid = pd.concat(frames, ignore_index=True)
    summary = summarize(fid)
    short, decisions = short_batches(fid)
    os.makedirs(args.out, exist_ok=True)
    fid.to_csv(os.path.join(args.out, "sampler_fidelity_unseeded.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as handle:
        json.dump({"created": datetime.now().isoformat(timespec="seconds"), "ni": args.ni,
                   "rewriters": args.rewriters, "versions": args.versions,
                   "bootstrap": args.bootstrap, "minor_rule": args.minor_rule,
                   "taxonomy": args.taxonomy,
                   "unseeded_settings": "sem seed, temperature=1.0, top_p=1.0, "
                                        "reasoning_effort=high (chave corrigida): três "
                                        "mudanças de uma vez; chamadas independentes, "
                                        "como o Protocolo B de Zhao et al. (ACL 2026)",
                   "lotes_curtos": short, "lotes_aceitos": decisions},
                  handle, indent=2, ensure_ascii=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))
    for s in short:
        status = "aceito (ver lotes_aceitos.json)" if s["aceito"] else "INCOMPLETO, sem decisão registrada"
        print(f"lote curto, ni={s['ni']}: {s['politica']} | {s['modelo']} | {s['prompt']}: "
              f"{s['n_respostas']} respostas, {status}")
    print(f"Tabelas em {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
