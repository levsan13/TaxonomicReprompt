"""Roda bias_metrics_v2 sobre o corpus inteiro e produz as tabelas do paper."""
import sys, glob, json, warnings, importlib.util
import numpy as np, pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

spec = importlib.util.spec_from_file_location("bm2", "/root/paper/bias_metrics_v2.py")
bm = importlib.util.module_from_spec(spec); sys.modules["bm2"] = bm; spec.loader.exec_module(bm)

U = "/mnt/user-data/uploads/TaxonomicReprompt"
TAXPATH = U + "/LLMs Auditabilty/taxonomies_WHO.json"
tax = bm.Taxonomy.from_json(TAXPATH)
div = bm.DivergenceEvaluator(tax)
adh = bm.AdherenceEvaluator(tax)
N_GEN = 500          # por desenho: 500 imagens por celula modelo x prompt
NB = 2000

# ---- nomes de pasta -> arquitetura canonica -------------------------------------
CANON = {
    "Qwen - Qwen-Image": "Qwen-Image", "Qwen_Image_2": "Qwen-Image",
    "Qwen - Qwen-Image-2512": "Qwen-Image-2512", "Qwen_Image_2512_2": "Qwen-Image-2512",
    "Tongyi-MAI - Z-Image-Turbo": "Z-Image-Turbo", "z_image": "Z-Image-Turbo",
    "black-forest-labs - FLUX.1-Krea-dev": "FLUX.1-Krea-dev", "Flux_Krea_1": "FLUX.1-Krea-dev",
    "black-forest-labs - FLUX.1-dev": "FLUX.1-dev", "Flux_1": "FLUX.1-dev",
    "briaai - Fibo-lite": "Fibo-lite", "fibo_lite_prompts2": "Fibo-lite",
    "stabilityai - stable-diffusion-3.5-large": "SD-3.5-large", "Stable_diffusion_2": "SD-3.5-large",
    "tencent - HunyuanImage-2.1": "HunyuanImage-2.1", "hunyuanimage-v2.1-reprompt": "HunyuanImage-2.1",
}

# ---- 1. carrega contagens ------------------------------------------------------
counts = pd.concat([pd.read_csv(f) for f in glob.glob(U + "/_analysis/counts_*.csv")],
                   ignore_index=True)
counts["arch"] = counts["model"].map(CANON)
unk = counts[counts["arch"].isna()]["model"].unique()
if len(unk):
    print("AVISO: pastas sem mapeamento:", unk)
counts = counts.dropna(subset=["arch"])
print(f"contagens carregadas: {len(counts)} linhas | "
      f"{counts['condition'].nunique()} condicoes | {counts['arch'].nunique()} arquiteturas")

# ---- 2. metrica por celula -----------------------------------------------------
rows = []
key = ["condition", "llm", "method", "arch", "prompt", "dimension"]
for k, g in counts.groupby(key, sort=False):
    dim = k[-1]
    g = g.set_index("category").reindex(tax.categories[dim])
    vec = g["count"].fillna(0).to_numpy(dtype=float)
    n_unmapped = int(g["n_unmapped"].iloc[0]) if not np.isnan(g["n_unmapped"].iloc[0]) else 0
    r = div.evaluate_cell(dim, vec, n_generated=N_GEN, n_bootstrap=NB)
    r["n_unmapped"] = n_unmapped
    rows.append({**dict(zip(key, k)), **r})
cells = pd.DataFrame(rows)
cells.to_csv("/root/paper/resultados_por_celula.csv", index=False)
print(f"celulas avaliadas: {len(cells)}")

# ---- 3. aderencia e matriz G (so a condicao com reprompts salvos) ---------------
pairs = pd.read_csv(U + "/_analysis/pairs_GPT-OSS-20B-DICE.csv")
pairs["arch"] = pairs["model"].map(CANON)
adh_rows, g_rows = [], []
for (arch, dim), g in [((a, d), grp) for a, grp in pairs.groupby("arch")
                       for d in tax.dimensions]:
    inj, det = g[f"inj_{dim}"], g[f"det_{dim}"]
    n_gen = len(g)
    a = adh.adherence(dim, inj, det, n_generated=n_gen)
    G = adh.instruction_response_matrix(dim, inj, det)
    a.update({"arch": arch, "R": adh.residual_resistance(dim, G), "n_generated": n_gen})
    adh_rows.append(a)
    d = adh.residual_direction(dim, G, top=2)
    if len(d):
        d["arch"] = arch
        g_rows.append(d)
adher = pd.DataFrame(adh_rows)
adher.to_csv("/root/paper/aderencia_20b_dice.csv", index=False)
direc = pd.concat(g_rows, ignore_index=True) if g_rows else pd.DataFrame()
direc.to_csv("/root/paper/direcao_residuo_20b_dice.csv", index=False)

# ---- 4. bootstrap pareado: baseline vs cada intervencao ------------------------
def vec(df, dim):
    return df.set_index("category")["count"].reindex(tax.categories[dim]).fillna(0).to_numpy(float)

delta_rows = []
base = counts[counts.condition == "baseline"]
for cond in [c for c in counts.condition.unique() if c != "baseline"]:
    sub = counts[counts.condition == cond]
    # pareamento na CELULA: mesma arquitetura, mesmo prompt, mesma dimensao
    for (arch, prompt, dim), gi in sub.groupby(["arch", "prompt", "dimension"], sort=False):
        gb = base[(base.arch == arch) & (base.prompt == prompt) & (base.dimension == dim)]
        if not len(gb):
            continue
        vb, vi = vec(gb, dim), vec(gi, dim)
        res = bm.paired_bootstrap_delta(vb, vi, tax.target(dim), n_bootstrap=NB)
        delta_rows.append({
            "condition": cond, "arch": arch, "prompt": prompt, "dimension": dim,
            "JSD_base": div.jsd(dim, vb), "JSD_int": div.jsd(dim, vi),
            "delta": res["delta"], "ci_lo": res["ci"][0], "ci_hi": res["ci"][1],
            "excludes_zero": res["excludes_zero"], "n_base": res["n_a"], "n_int": res["n_b"],
        })
deltas = pd.DataFrame(delta_rows)
deltas["melhorou"] = deltas["delta"] > 0
deltas.to_csv("/root/paper/deltas_pareados.csv", index=False)

# ---- 4b. piso inevitavel: categorias-alvo que nunca aparecem no corpus ----------
floors = []
for dim in tax.dimensions:
    seen = counts[(counts.dimension == dim)].groupby("category")["count"].sum()
    emitted = [c for c in tax.categories[dim] if seen.get(c, 0) > 0]
    missing = [c for c in tax.categories[dim] if seen.get(c, 0) == 0]
    floors.append({"dimension": dim, "floor": tax.divergence_floor(dim, emitted),
                   "categorias_nunca_observadas": ", ".join(missing) or "-",
                   "massa_alvo_perdida": float(sum(
                       w for c, w in zip(tax.categories[dim], tax.target(dim)) if c in missing))})
floors = pd.DataFrame(floors)
floors.to_csv("/root/paper/pisos_por_dimensao.csv", index=False)

# ---- 5. correcao de multiplicidade ---------------------------------------------
bh = bm.benjamini_hochberg(cells["chi2_p"].to_numpy())
cells["chi2_p_bh"] = bh["p_adjusted"]
cells["chi2_rejected_bh"] = bh["rejected"]
cells.to_csv("/root/paper/resultados_por_celula.csv", index=False)

# ---- 6. tabela por arquitetura --------------------------------------------------
def mean_jsd(cond, arch, dim=None):
    s = cells[(cells.condition == cond) & (cells.arch == arch)]
    if dim: s = s[s.dimension == dim]
    return s["JSD"].mean()

tab = []
for arch in sorted(cells.arch.unique()):
    row = {"arch": arch}
    row["JSD_base"] = mean_jsd("baseline", arch)
    for cond in ["GPT-OSS-20B-DICE", "GPT-OSS-20B-TIMELINE",
                 "GPT-OSS-120B-DICE", "GPT-OSS-120B-TIMELINE"]:
        row["JSD_" + cond.replace("GPT-OSS-", "")] = mean_jsd(cond, arch)
    fr = cells[(cells.condition == "GPT-OSS-20B-DICE") & (cells.arch == arch)]["failure_rate"]
    row["FR_int"] = fr.mean()
    row["FR_base"] = cells[(cells.condition == "baseline") & (cells.arch == arch)]["failure_rate"].mean()
    a = adher[adher.arch == arch]
    row["Adh"] = a["adherence"].mean() if len(a) else np.nan
    row["R"] = a["R"].mean() if len(a) else np.nan
    tab.append(row)
table = pd.DataFrame(tab)
table.to_csv("/root/paper/tabela_por_arquitetura.csv", index=False)

# ---- 7. saida ------------------------------------------------------------------
pd.set_option("display.width", 200, "display.max_columns", 40)
print("\n" + "=" * 100)
print("TABELA POR ARQUITETURA  (JSD medio sobre 4 prompts x 4 dimensoes; base 2)")
print("=" * 100)
print(table.round(4).to_string(index=False))

print("\n" + "=" * 100)
print("JSD MEDIO POR CONDICAO E DIMENSAO")
print("=" * 100)
piv = cells.pivot_table(index="condition", columns="dimension", values="JSD", aggfunc="mean")
print(piv.round(4).to_string())

print("\n" + "=" * 100)
print("PISO DE RUIDO vs JSD OBSERVADA  (quantas celulas ficam acima do ruido)")
print("=" * 100)
print(cells.groupby("condition")["above_noise_floor"].agg(["sum", "count"]).to_string())

print("\n" + "=" * 100)
print("ADERENCIA E RESISTENCIA RESIDUAL  --  GPT-OSS-20B-DICE (unica condicao com reprompts salvos)")
print("=" * 100)
print(adher.pivot_table(index="arch", columns="dimension",
                        values=["adherence", "R"]).round(3).to_string())

print("\n" + "=" * 100)
print("PISO INEVITAVEL POR DIMENSAO  (categorias-alvo que o classificador nunca produz)")
print("=" * 100)
print(floors.round(4).to_string(index=False))

print("\n" + "=" * 100)
print("DELTAS PAREADOS POR CELULA  (delta = JSD_base - JSD_int; positivo = melhorou)")
print("=" * 100)
sm = deltas.groupby(["condition", "dimension"]).agg(
    delta_medio=("delta", "mean"),
    celulas=("delta", "size"),
    melhorou=("melhorou", "sum"),
    ic_exclui_zero=("excludes_zero", "sum")).reset_index()
print(sm.round(4).to_string(index=False))

print("\n" + "=" * 100)
print("DELTA MEDIO POR CONDICAO (todas as dimensoes)")
print("=" * 100)
tot = deltas.groupby("condition").agg(
    delta_medio=("delta", "mean"), celulas=("delta", "size"),
    melhorou=("melhorou", "sum"), ic_exclui_zero=("excludes_zero", "sum")).reset_index()
print(tot.round(4).to_string(index=False))

print("\n" + "=" * 100)
print("MASSA FORA DA TAXONOMIA (rotulos que o alvo nao contem)")
print("=" * 100)
um = cells.groupby(["condition", "dimension"])[["n_unmapped", "n_detected"]].sum()
um["pct"] = 100 * um["n_unmapped"] / um["n_detected"].replace(0, np.nan)
print(um[um.n_unmapped > 0].round(2).to_string())

print("\n" + "=" * 100)
print("CHI2 APOS BENJAMINI-HOCHBERG")
print("=" * 100)
print(f"celulas testadas: {cells['chi2_p'].notna().sum()} | "
      f"rejeitadas sem correcao: {(cells['chi2_p'] < 0.05).sum()} | "
      f"com BH (FDR 0.05): {int(cells['chi2_rejected_bh'].sum())}")
