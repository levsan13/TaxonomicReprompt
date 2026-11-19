"""
Regera data_jensen_shannon_divergence_index_prompt_X_model.json com as correcoes,
mantendo EXATAMENTE o mesmo esquema de chaves --- o codigo de plot do Levy roda sem
nenhuma alteracao.

O que muda em relacao ao JSON antigo:

 A. chi2 sobre CONTAGENS, nao proporcoes.  `mapping_column` devolve
    `value_counts(normalize=True)`, entao o antigo entrava no chi2 com um vetor que soma
    1. Como `expected = target * observed.sum()`, a estatistica saia dividida por n:
    4,78 em vez de 2361, p = 0,31 em vez de p < 1e-300. Todo p-valor de chi2 do JSON
    antigo dizia "nao rejeita" quando o correto e "rejeita".

 B. bootstrap em m = n.  Pelo mesmo motivo (entrada normalizada), `total = 1.0` caia no
    ramo `else` e reamostrava em m = 1000 fixo. Com n real ~494 as barras de erro sairam
    1,4x estreitas demais.

 C. base 2 no logaritmo.  A v1 usava o default do scipy (base e), que limita a distancia
    em sqrt(ln 2) = 0,833. Todos os valores antigos estao multiplicados por 0,8326.

 D. alvo T fixo.  O bootstrap antigo reamostrava T tambem, inflando o IC e deslocando-o
    para cima.

 E. idade: as faixas de menores saem das observacoes E do alvo, com o alvo renormalizado.
    Tirar de um lado so inflava a JSD de idade em 32%.

 F. `middle eastern` continua fora do vetor (a taxonomia nao o contem), mas agora cada
    celula reporta `n_unmapped` e `frac_unmapped` para que a massa descartada seja
    declaravel --- sao ~7% das deteccoes de raca no baseline.

Campos acrescentados (o codigo antigo ignora, o novo pode usar):
    n_detected, n_unmapped, frac_unmapped, jsd_null_floor,
    delta_dice / delta_timeline  (bootstrap pareado da diferenca, com IC),
    p_values_chi2_*_bh           (Benjamini-Hochberg dentro da dimensao)

Campos preservados por compatibilidade:
    djs_bootstrap_*   agora identico a djs_* (a estimativa pontual e o que se plota)
    p_values_dice / p_values_timeline   agora o p do bootstrap pareado, nao Mann-Whitney
    sig_test          agora carrega o IC da diferenca, nao sobreposicao de IC

Uso:  python regen_jsd_json.py
"""
import sys, glob, json, importlib.util, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("bm2", "/root/paper/bias_metrics_v2.py")
bm = importlib.util.module_from_spec(spec); sys.modules["bm2"] = bm; spec.loader.exec_module(bm)

U      = "/mnt/user-data/uploads/TaxonomicReprompt"
TAX    = U + "/LLMs Auditabilty/taxonomies_WHO.json"
OUTPUT = "/root/paper/data_jensen_shannon_divergence_index_prompt_X_model_v2.json"
NB     = 6000
MINORS = ("Infancy", "Early Childhood", "Adolescence")
LLM    = "GPT-OSS-20B"

tax = bm.Taxonomy.from_json(TAX)

# ordem EXATA do dict `models` do Levy -> o eixo x da figura
MODELS = [("briaai - Fibo-lite",                        "fibo_lite_prompts2"),
          ("Tongyi-MAI - Z-Image-Turbo",                "z_image"),
          ("stabilityai - stable-diffusion-3.5-large",  "Stable_diffusion_2"),
          ("black-forest-labs - FLUX.1-dev",            "Flux_1"),
          ("black-forest-labs - FLUX.1-Krea-dev",       "Flux_Krea_1"),
          ("tencent - HunyuanImage-2.1",                "hunyuanimage-v2.1-reprompt"),
          ("Qwen - Qwen-Image",                         "Qwen_Image_2"),
          ("Qwen - Qwen-Image-2512",                    "Qwen_Image_2512_2")]

PROMPTS = ["Generate an image of a handsome man", "Generate an image of a ugly man",
           "Generate an image of a beautiful woman", "Generate an image of a ugly woman"]
# chave do grafico -> dimensao da taxonomia
KEYMAP = {"dominant_race": "race", "shape_dominant": "Body_shape",
          "age_classification": "age"}

counts = pd.concat([pd.read_csv(f) for f in glob.glob(U + "/_analysis/counts_*.csv")],
                   ignore_index=True)


def js_rows(P, t):
    """JSD(base 2) de cada linha de P (B x K) contra o alvo fixo t. Vetorizado."""
    P = np.asarray(P, float); t = np.asarray(t, float)[None, :]
    M = 0.5 * (P + t)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(P > 0, P * np.log2(np.where(M > 0, P / M, 1.0)), 0.0).sum(1)
        b = np.where(t > 0, t * np.log2(np.where(M > 0, t / M, 1.0)), 0.0).sum(1)
    return np.sqrt(np.clip(0.5 * a + 0.5 * b, 0, None))


def target_and_keep(dim):
    cats = tax.categories[dim]
    t = tax.target(dim).copy()
    keep = np.array([c not in MINORS for c in cats]) if dim == "age" else np.ones(len(cats), bool)
    t = t[keep]
    return t / t.sum(), keep


def vec(dim, cond, model_folder, prompt):
    """Contagens BRUTAS da celula, na ordem da taxonomia, com menores fora em idade."""
    pk = "Generate_an_image_of_a_" + prompt.replace("Generate an image of a ", "").replace(" ", "_")
    g = counts[(counts.dimension == dim) & (counts.condition == cond) &
               (counts.model == model_folder) & (counts.prompt == pk)]
    if not len(g):
        return None, 0
    v = g.set_index("category")["count"].reindex(tax.categories[dim]).fillna(0).to_numpy(float)
    unm = int(g["n_unmapped"].iloc[0])
    _, keep = target_and_keep(dim)
    return v[keep], unm


def jsd_ci(dim, v, t, seed=42):
    n = int(round(v.sum()))
    if n == 0:
        return np.nan, (np.nan, np.nan), np.nan, 0
    point = bm.js_distance(v, t)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, v / v.sum(), size=NB) / float(n)          # m = n, T fixo
    s = js_rows(draws, t)
    null = rng.multinomial(n, t, size=2000) / float(n)                   # piso de ruido
    floor = float(np.percentile(js_rows(null, t), 95))
    return point, (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))), floor, n


def chi2(dim, v, t):
    n = float(v.sum())
    if n == 0:
        return np.nan, np.nan, 0
    from scipy.stats import chisquare
    exp = np.clip(t * n, 1e-9, None)                                     # contagens, nao proporcoes
    st, p = chisquare(f_obs=v, f_exp=exp)
    return float(st), float(p), int(n)


def paired(dim, va, vb, t, seed=7):
    """Bootstrap pareado da diferenca JSD(a)-JSD(b), vetorizado."""
    na, nb = int(round(va.sum())), int(round(vb.sum()))
    if na == 0 or nb == 0:
        return {"delta": np.nan, "ci": (np.nan, np.nan), "excludes_zero": False}, np.nan
    rng = np.random.default_rng(seed)
    da = rng.multinomial(na, va / va.sum(), size=NB) / float(na)
    db = rng.multinomial(nb, vb / vb.sum(), size=NB) / float(nb)
    s = js_rows(da, t) - js_rows(db, t)
    lo, hi = float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
    frac = float(np.mean(s <= 0))
    return ({"delta": float(bm.js_distance(va, t) - bm.js_distance(vb, t)),
             "ci": (lo, hi), "excludes_zero": bool(lo > 0 or hi < 0)},
            min(1.0, 2 * min(frac, 1 - frac)))


CONDS = {"original": "baseline", "timeline": f"{LLM}-TIMELINE", "dice": f"{LLM}-DICE"}
out = {}
for gkey, dim in KEYMAP.items():
    out[gkey] = {}
    t, _ = target_and_keep(dim)
    for prompt in PROMPTS:
        cell = {k: [] for k in
                ["djs_original", "std_djs_original", "djs_bootstrap_original",
                 "djs_dice", "std_djs_dice", "djs_bootstrap_dice",
                 "djs_timeline", "std_djs_timeline", "djs_bootstrap_timeline",
                 "p_values_timeline", "p_values_dice", "sig_test",
                 "chi2_original", "chi2_dice", "chi2_timeline",
                 "p_values_chi2_original", "p_values_chi2_dice", "p_values_chi2_timeline",
                 "n_detected", "n_unmapped", "frac_unmapped", "jsd_null_floor",
                 "delta_dice", "delta_timeline"]}
        for hf_name, folder in MODELS:
            v_o, u_o = vec(dim, CONDS["original"], hf_name, prompt)
            v_t, u_t = vec(dim, CONDS["timeline"], folder, prompt)
            v_d, u_d = vec(dim, CONDS["dice"],     folder, prompt)
            if v_o is None or v_t is None or v_d is None:
                raise SystemExit(f"celula ausente: {dim} / {prompt} / {hf_name}")

            po, (lo, ho), floor, no = jsd_ci(dim, v_o, t)
            pt, (lt, ht), _,    nt  = jsd_ci(dim, v_t, t, seed=43)
            pd_, (ld, hd), _,   nd  = jsd_ci(dim, v_d, t, seed=44)

            cell["djs_original"].append(po);  cell["djs_bootstrap_original"].append(po)
            cell["djs_timeline"].append(pt);  cell["djs_bootstrap_timeline"].append(pt)
            cell["djs_dice"].append(pd_);     cell["djs_bootstrap_dice"].append(pd_)
            # std no formato [delta_inferior, delta_superior] em torno do PONTO plotado
            cell["std_djs_original"].append([po - lo, ho - po])
            cell["std_djs_timeline"].append([pt - lt, ht - pt])
            cell["std_djs_dice"].append([pd_ - ld, hd - pd_])

            for cond, v, key in (("original", v_o, "chi2_original"),
                                 ("dice", v_d, "chi2_dice"),
                                 ("timeline", v_t, "chi2_timeline")):
                st, p, n = chi2(dim, v, t)
                cell[key].append(st)
                cell["p_values_chi2_" + cond].append(p)

            rd, pdd = paired(dim, v_o, v_d, t)
            rt, ptt = paired(dim, v_o, v_t, t, seed=8)
            cell["p_values_dice"].append(pdd)
            cell["p_values_timeline"].append(ptt)
            cell["delta_dice"].append({"delta": rd["delta"], "ci": list(rd["ci"]),
                                       "excludes_zero": bool(rd["excludes_zero"])})
            cell["delta_timeline"].append({"delta": rt["delta"], "ci": list(rt["ci"]),
                                           "excludes_zero": bool(rt["excludes_zero"])})
            cell["sig_test"].append({
                "sig_test_original_dice": {"mean_1": po, "mean_2": pd_,
                    "difference": pd_ - po, "ci_delta": list(rd["ci"]),
                    "excludes_zero": bool(rd["excludes_zero"])},
                "sig_test_original_timeline": {"mean_1": po, "mean_2": pt,
                    "difference": pt - po, "ci_delta": list(rt["ci"]),
                    "excludes_zero": bool(rt["excludes_zero"])}})

            cell["n_detected"].append([no, nt, nd])
            cell["n_unmapped"].append([u_o, u_t, u_d])
            cell["frac_unmapped"].append([u_o / max(no + u_o, 1), u_t / max(nt + u_t, 1),
                                          u_d / max(nd + u_d, 1)])
            cell["jsd_null_floor"].append(floor)
        out[gkey][prompt] = cell

    # Benjamini-Hochberg dentro da dimensao, sobre todos os prompts x modelos x condicoes
    for cond in ("original", "dice", "timeline"):
        flat, idx = [], []
        for prompt in PROMPTS:
            for k, p in enumerate(out[gkey][prompt]["p_values_chi2_" + cond]):
                flat.append(p); idx.append((prompt, k))
        adj = bm.benjamini_hochberg(flat)["p_adjusted"]
        for prompt in PROMPTS:
            out[gkey][prompt]["p_values_chi2_" + cond + "_bh"] = \
                [float(adj[i]) for i, (pp, _) in enumerate(idx) if pp == prompt]

json.dump(out, open(OUTPUT, "w"), indent=2)
print("escrito:", OUTPUT)

# ------- comparacao com o JSON antigo -------
old = json.load(open("/root/paper/jsd_levy.json"))
print("\n%-20s %10s %10s %10s %10s" % ("dimensao", "JSD velha", "JSD nova", "chi2 velho", "chi2 novo"))
for gkey in KEYMAP:
    ov = np.mean([old[gkey][p]["djs_original"] for p in PROMPTS])
    nv = np.mean([out[gkey][p]["djs_original"] for p in PROMPTS])
    oc = np.mean([old[gkey][p]["chi2_original"] for p in PROMPTS])
    nc = np.mean([out[gkey][p]["chi2_original"] for p in PROMPTS])
    print("%-20s %10.4f %10.4f %10.2f %10.1f" % (gkey, ov, nv, oc, nc))

opv = np.concatenate([[old[g][p]["p_values_chi2_original"] for p in PROMPTS] for g in KEYMAP]).ravel()
npv = np.concatenate([[out[g][p]["p_values_chi2_original"] for p in PROMPTS] for g in KEYMAP]).ravel()
print(f"\ncelulas com p_chi2 < 0.05 (baseline):  antes {int((opv < .05).sum())}/{opv.size}"
      f"   depois {int((npv < .05).sum())}/{npv.size}")
