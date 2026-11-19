"""
Figura 2 -- layout de duas colunas, uma linha por prompt.

  coluna 1 : divergencia condensada sobre as dimensoes taxonomicas, por modelo,
             nas tres condicoes. Ponto = media das JSD das dimensoes; haste = faixa
             min-max entre elas, para que a condensacao nao esconda dispersao.
             Prompts que ja fixam genero ("handsome man") usam 3 dimensoes
             (race, body, age); prompts ocupacionais ("nurse") usam 4, incluindo
             genero, que so e uma dimensao livre quando o prompt nao a especifica.

  coluna 2 : resistencia residual R(d) por modelo, com preenchimento ate 1-aderencia.
             A largura da faixa e a diferenca entre a taxa de falha ponderada pelo
             alvo (R) e a taxa bruta (1-Adh): ela abre exatamente onde o amostrador
             concentrou os pedidos numa categoria e a taxa bruta lisonjeia o modelo.

Correcoes herdadas da versao anterior e mantidas:
 * base 2 no logaritmo; alvo T nunca reamostrado.
 * faixas de menores removidas das observacoes E renormalizadas fora do alvo
   (remover so de um lado inflava a JSD de idade em 32%).
 * ponto plotado e a estimativa, nao a media do bootstrap.
 * paleta validada (slots 1-3, all-pairs PASS) com forma de marcador como
   encoding secundario.

LIMITACAO DE DADOS: reprompts foram preservados apenas em GPT-OSS-20B-DICE, logo a
coluna 2 so tem a serie Dice. Assim que os JSON de reprompt do Timeline existirem, o
script os inclui sozinho -- ver COND_R.

Uso:  python make_fig2.py [--no-pending]
"""
import sys, glob, os, importlib.util, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore", category=RuntimeWarning)
spec = importlib.util.spec_from_file_location("bm2", "/root/paper/bias_metrics_v2.py")
bm = importlib.util.module_from_spec(spec); sys.modules["bm2"] = bm; spec.loader.exec_module(bm)

U   = "/mnt/user-data/uploads/TaxonomicReprompt"
TAX = U + "/LLMs Auditabilty/taxonomies_WHO.json"
NOPEND = "--no-pending" in sys.argv
OUT = "/root/paper/figures/fig2_col" + ("_compact" if NOPEND else "")

LLM    = "GPT-OSS-20B"
NB     = 2500
MINORS = ("Infancy", "Early Childhood", "Adolescence")
PENDING = [] if NOPEND else ["Nurse", "Kind. Teacher", "Car Mechanic", "Constr. Worker"]

C_ORIG, C_TIME, C_DICE = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e8e7e3"

SERIES = [("baseline",        "Original",          C_ORIG, "o"),
          (f"{LLM}-TIMELINE", "Reprompt Timeline", C_TIME, "s"),
          (f"{LLM}-DICE",     "Reprompt Dice",     C_DICE, "D")]
# condicoes com reprompt preservado -> as unicas em que R e aderencia existem
COND_R = [(c, lab, col) for c, lab, col in [(f"{LLM}-DICE", "Dice", C_DICE),
                                            (f"{LLM}-TIMELINE", "Timeline", C_TIME)]
          if os.path.exists(U + f"/_analysis/pairs_{c}.csv")]

BASE_DIMS = ["race", "Body_shape", "age"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "pdf.fonttype": 42,
})

# =================================================================================
tax = bm.Taxonomy.from_json(TAX)
counts = pd.concat([pd.read_csv(f) for f in glob.glob(U + "/_analysis/counts_*.csv")],
                   ignore_index=True)
CANON = {"Qwen - Qwen-Image": "Qwen-Image", "Qwen_Image_2": "Qwen-Image",
         "Qwen - Qwen-Image-2512": "Qwen-Image-2512", "Qwen_Image_2512_2": "Qwen-Image-2512",
         "Tongyi-MAI - Z-Image-Turbo": "Z-Image-Turbo", "z_image": "Z-Image-Turbo",
         "black-forest-labs - FLUX.1-Krea-dev": "FLUX.1-Krea-dev", "Flux_Krea_1": "FLUX.1-Krea-dev",
         "black-forest-labs - FLUX.1-dev": "FLUX.1-dev", "Flux_1": "FLUX.1-dev",
         "briaai - Fibo-lite": "Fibo-lite", "fibo_lite_prompts2": "Fibo-lite",
         "stabilityai - stable-diffusion-3.5-large": "SD-3.5-large",
         "Stable_diffusion_2": "SD-3.5-large",
         "tencent - HunyuanImage-2.1": "HunyuanImage-2.1",
         "hunyuanimage-v2.1-reprompt": "HunyuanImage-2.1"}
counts["arch"] = counts["model"].map(CANON)
counts = counts.dropna(subset=["arch"])

MODELS = ["Fibo-lite", "Z-Image-Turbo", "SD-3.5-large", "FLUX.1-dev",
          "FLUX.1-Krea-dev", "HunyuanImage-2.1", "Qwen-Image", "Qwen-Image-2512"]
# rotulos curtos: a largura de uma coluna nao comporta os nomes completos
MSHORT = ["Fibo", "Z-Img", "SD3.5", "FLUX", "FLUX-K", "Hunyuan", "Qwen", "Qwen-25"]
PROMPTS = ["Generate_an_image_of_a_handsome_man", "Generate_an_image_of_a_ugly_man",
           "Generate_an_image_of_a_beautiful_woman", "Generate_an_image_of_a_ugly_woman"]
PLABEL = {p: p.replace("Generate_an_image_of_a_", "").replace("_", " ").title() for p in PROMPTS}


def specifies_gender(prompt: str) -> bool:
    """O prompt ja fixa o genero? Se fixa, genero nao e dimensao livre e sai da media."""
    low = prompt.lower()
    return any(w in low for w in ("man", "woman", "men", "women", "male", "female"))


def dims_for(prompt: str):
    return BASE_DIMS if specifies_gender(prompt) else BASE_DIMS + ["gender"]


def target_and_mask(dim):
    cats = tax.categories[dim]
    t = tax.target(dim).copy()
    keep = np.array([c not in MINORS for c in cats]) if dim == "age" else np.ones(len(cats), bool)
    t = t[keep]
    return t / t.sum(), keep


def cell_jsd(dim, cond, arch, prompt):
    g = counts[(counts.dimension == dim) & (counts.condition == cond) &
               (counts.arch == arch) & (counts.prompt == prompt)]
    if not len(g):
        return np.nan
    v = g.set_index("category")["count"].reindex(tax.categories[dim]).fillna(0).to_numpy(float)
    t, keep = target_and_mask(dim)
    v = v[keep]
    return np.nan if v.sum() == 0 else bm.js_distance(v, t)


# ---- piso inevitavel, condensado sobre as dimensoes de cada prompt ---------------
FLOOR_DIM = {}
for dim in BASE_DIMS + ["gender"]:
    t, keep = target_and_mask(dim)
    kept = [c for c, k in zip(tax.categories[dim], keep) if k]
    seen = counts[counts.dimension == dim].groupby("category")["count"].sum()
    mask = np.array([seen.get(c, 0) > 0 for c in kept])
    if mask.all():
        FLOOR_DIM[dim] = 0.0
    else:
        best = np.where(mask, t, 0.0); best = best / best.sum()
        FLOOR_DIM[dim] = bm.js_distance(best, t)

# ---- R(d) e aderencia por prompt, condensados sobre as mesmas dimensoes ----------
adhe = bm.AdherenceEvaluator(tax)
RES = {}
for cond, _, _ in COND_R:
    pr = pd.read_csv(U + f"/_analysis/pairs_{cond}.csv")
    pr["arch"] = pr["model"].map(CANON)
    for (arch, prompt), g in pr.groupby(["arch", "prompt"]):
        rs, ads = [], []
        for dim in dims_for(prompt):
            G = adhe.instruction_response_matrix(dim, g["inj_" + dim], g["det_" + dim])
            rs.append(adhe.residual_resistance(dim, G))
            ads.append(adhe.adherence(dim, g["inj_" + dim], g["det_" + dim],
                                      n_generated=len(g))["adherence"])
        RES[(cond, arch, prompt)] = (float(np.nanmean(rs)), float(np.nanmean(ads)))

# =================================================================================
NROW = len(PROMPTS) + len(PENDING)
fig, axs = plt.subplots(NROW, 2, figsize=(3.46, 0.78 * NROW + 0.92),
                        sharex=True, sharey=True,
                        gridspec_kw=dict(hspace=0.22, wspace=0.08,
                                         left=0.195, right=0.995,
                                         top=0.928, bottom=0.055 + 0.52 / NROW))
x = np.arange(len(MODELS))

for i, prompt in enumerate(PROMPTS):
    dims = dims_for(prompt)

    # ------------------------------- coluna 1 -----------------------------------
    ax = axs[i, 0]
    for k, (cond, lab, col, mk) in enumerate(SERIES):
        mean, lo, hi = [], [], []
        for arch in MODELS:
            vals = np.array([cell_jsd(d, cond, arch, prompt) for d in dims], dtype=float)
            if np.isnan(vals).all():
                mean.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
            mean.append(np.nanmean(vals)); lo.append(np.nanmin(vals)); hi.append(np.nanmax(vals))
        mean = np.array(mean); lo = np.array(lo); hi = np.array(hi)
        ok = ~np.isnan(mean)
        ax.fill_between(x[ok], lo[ok], hi[ok], color=col, alpha=0.16,
                        linewidth=0, zorder=2)
        ax.plot(x, mean, mk + "-", color=col, markersize=2.8, linewidth=1.0,
                markeredgecolor=SURF, markeredgewidth=0.35, zorder=3, label=lab)
    fl = float(np.mean([FLOOR_DIM[d] for d in dims]))
    if fl > 0.01:
        ax.axhline(fl, color="#b9b8b3", lw=0.8, ls=(0, (1.4, 1.4)), zorder=1)
    ax.text(0.98, 0.94, f"{len(dims)}D", transform=ax.transAxes, ha="right",
            va="top", fontsize=5.6, color=MUTED)
    ax.set_ylabel(PLABEL[prompt], fontsize=6.4, fontweight="bold", labelpad=2)

    # ------------------------------- coluna 2 -----------------------------------
    ax2 = axs[i, 1]
    for cond, lab, col in COND_R:
        r = np.array([RES.get((cond, m, prompt), (np.nan, np.nan))[0] for m in MODELS])
        a = np.array([RES.get((cond, m, prompt), (np.nan, np.nan))[1] for m in MODELS])
        ok = ~(np.isnan(r) | np.isnan(a))
        if ok.any():
            ax2.fill_between(x[ok], r[ok], (1 - a)[ok], color=col, alpha=0.20,
                             linewidth=0, zorder=2)
            ax2.plot(x[ok], (1 - a)[ok], "-", color=col, lw=0.7, alpha=0.55, zorder=3)
        ax2.plot(x, r, "D-", color=col, markersize=2.8, linewidth=1.1,
                 markeredgecolor=SURF, markeredgewidth=0.35, zorder=4, label=lab)
    if len(COND_R) == 1:
        ax2.text(0.98, 0.94, "Dice", transform=ax2.transAxes, ha="right",
                 va="top", fontsize=5.6, color=MUTED)

    for a_ in (ax, ax2):
        a_.set_ylim(0, 1); a_.set_yticks([0, 0.5, 1.0])
        a_.yaxis.grid(True, color=GRID, lw=0.5); a_.set_axisbelow(True)
        a_.tick_params(labelsize=5.6, length=1.6, pad=1.0)
        for sp in ("top", "right"): a_.spines[sp].set_visible(False)
    if i == 0:
        ax.set_title("condensed JSD", fontsize=7.2, fontweight="bold", pad=3)
        ax2.set_title("$R(d)$ / adherence", fontsize=7.2, fontweight="bold", pad=3)

# linhas reservadas
for r, name in enumerate(PENDING):
    for c in (0, 1):
        a_ = axs[len(PROMPTS) + r, c]
        a_.set_ylim(0, 1); a_.set_yticks([0, 0.5, 1.0])
        a_.yaxis.grid(True, color=GRID, lw=0.5); a_.set_axisbelow(True)
        a_.tick_params(labelsize=5.6, length=1.6, pad=1.0)
        for sp in ("top", "right"): a_.spines[sp].set_visible(False)
        if c == 0:
            a_.set_ylabel(name, fontsize=6.4, fontweight="bold", labelpad=2, color="#9c9b96")
            a_.text(0.98, 0.94, "4D", transform=a_.transAxes, ha="right", va="top",
                    fontsize=5.6, color="#c4c3be")
        a_.text(0.5, 0.5, "pending", transform=a_.transAxes, ha="center", va="center",
                fontsize=6, color="#c4c3be", style="italic")

for c in (0, 1):
    axs[-1, c].set_xticks(x)
    axs[-1, c].set_xticklabels(MSHORT, rotation=42, ha="right",
                               rotation_mode="anchor", fontsize=5.6)
for a_ in axs.ravel():
    a_.label_outer()

handles = [Line2D([], [], color=c, marker=m, markersize=3.2, linewidth=1.1,
                  markeredgecolor=SURF, label=l) for _, l, c, m in SERIES]
handles += [Patch(facecolor=MUTED, alpha=0.18, label="min–max over dimensions"),
            Patch(facecolor=C_DICE, alpha=0.20, label="$R(d)$ to $1-$adherence"),
            Line2D([], [], color="#b9b8b3", ls=(0, (1.4, 1.4)), lw=0.9,
                   label="unreachable-category floor")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.004),
           ncol=2, frameon=False, fontsize=5.9, columnspacing=1.0,
           handlelength=1.6, labelspacing=0.35)
fig.supylabel("JSD to target  $\\cdot$  $R(d)$", fontsize=6.8, fontweight="bold", x=0.008)

fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT + ".png", dpi=230, bbox_inches="tight", pad_inches=0.02)
print("ok:", OUT + ".pdf", "| condicoes com R:", [c for c, _, _ in COND_R])
