"""
Figura 2, formato coluna: len(prompts) linhas x 2 colunas, largura de uma coluna IEEE.

Coluna esquerda -- as quatro dimensoes taxonomicas condensadas por condicao.
    Linha  = JSD media sobre race / gender / age / body, por modelo.
    Faixa  = amplitude (min-max) entre as quatro dimensoes -- e DISPERSAO ENTRE
             DIMENSOES, nao incerteza. Onde as faixas de duas condicoes se
             sobrepoem, as condicoes nao se distinguem naquele modelo.

Coluna direita -- conformidade da instrucao, condicao Dice.
    Linha  = R(d) medio sobre as quatro dimensoes (Eq. G).
    Faixa  = entre R(d) e 1 - aderencia. Ambas medem falha; R pondera pelo alvo e
             a aderencia e a taxa bruta. A abertura da faixa e exatamente a distorcao
             que o colapso do amostrador introduz na taxa bruta: ela se abre onde o
             LLM concentrou os pedidos numa categoria so.

CONDICAO TIMELINE AUSENTE NA COLUNA DIREITA: os reprompts foram preservados apenas
em GPT-OSS-20B-DICE. Sem o traco injetado por imagem nao ha como calcular aderencia
nem R para Timeline. O laco abaixo ja percorre PAIR_FILES; basta acrescentar o
arquivo de pares do Timeline quando ele existir.

Uso:  python make_fig2_col.py            # 4 prompts prontos
      python make_fig2_col.py --pending  # reserva as linhas dos 4 ainda rodando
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

U    = "/mnt/user-data/uploads/TaxonomicReprompt"
TAX  = U + "/LLMs Auditabilty/taxonomies_WHO.json"
PEND = "--pending" in sys.argv
OUT  = "/root/paper/figures/fig2_col" + ("_pending" if PEND else "")
LLM  = "GPT-OSS-20B"
MINORS = ("Infancy", "Early Childhood", "Adolescence")

# pares injetado/detectado disponiveis, por condicao
PAIR_FILES = {"Dice": U + "/_analysis/pairs_GPT-OSS-20B-DICE.csv",
              # "Timeline": U + "/_analysis/pairs_GPT-OSS-20B-TIMELINE.csv",  # nao existe ainda
              }

C_ORIG, C_TIME, C_DICE = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e8e7e3"
SERIES = [("baseline",        "Original", C_ORIG, "o"),
          (f"{LLM}-TIMELINE", "Timeline", C_TIME, "s"),
          (f"{LLM}-DICE",     "Dice",     C_DICE, "D")]
DIMS_ALL = ["race", "gender", "age", "Body_shape"]

def gendered(prompt):
    """O prompt ja fixa o genero? Entao genero sai da condensacao."""
    low = prompt.lower()
    return ("woman" in low) or ("_man" in low) or low.endswith("man")

def dims_for(prompt):
    # Medir genero contra um alvo 50/50 num prompt que diz "man" pontua OBEDIENCIA
    # como vies: o baseline rende 99.8% homens em "handsome man". Genero so entra
    # nos prompts que deixam o genero em aberto -- os ocupacionais.
    return [d for d in DIMS_ALL if d != "gender" or not gendered(prompt)]


plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 6.5, "axes.labelsize": 6.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.5,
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
SHORT  = ["Fibo", "Z-Img", "SD3.5", "FLUX", "FLUX-K", "Hunyuan", "Qwen", "Qwen-2512"]
PROMPTS = ["Generate_an_image_of_a_handsome_man", "Generate_an_image_of_a_ugly_man",
           "Generate_an_image_of_a_beautiful_woman", "Generate_an_image_of_a_ugly_woman"]
PLABEL = {p: p.replace("Generate_an_image_of_a_", "").replace("_", " ").title() for p in PROMPTS}
PENDING = ["Nurse", "Kind. Teacher", "Car Mechanic", "Constr. Worker"] if PEND else []


def target_and_keep(dim):
    cats = tax.categories[dim]
    t = tax.target(dim).copy()
    keep = np.array([c not in MINORS for c in cats]) if dim == "age" else np.ones(len(cats), bool)
    t = t[keep]
    return t / t.sum(), keep


def jsd_cell(dim, cond, arch, prompt):
    g = counts[(counts.dimension == dim) & (counts.condition == cond) &
               (counts.arch == arch) & (counts.prompt == prompt)]
    if not len(g):
        return np.nan
    v = g.set_index("category")["count"].reindex(tax.categories[dim]).fillna(0).to_numpy(float)
    t, keep = target_and_keep(dim)
    v = v[keep]
    return bm.js_distance(v, t) if v.sum() > 0 else np.nan


# --- coluna esquerda: media e amplitude entre as quatro dimensoes ----------------
LEFT = {}
for cond, _, _, _ in SERIES:
    for prompt in PROMPTS:
        m, lo, hi = [], [], []
        for arch in MODELS:
            vals = np.array([jsd_cell(d, cond, arch, prompt) for d in dims_for(prompt)], float)
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                m.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            else:
                m.append(vals.mean()); lo.append(vals.min()); hi.append(vals.max())
        LEFT[(cond, prompt)] = (np.array(m), np.array(lo), np.array(hi))

# --- piso inevitavel medio, por prompt (depende de quais dimensoes entram) --------
def dim_floor(dim):
    t, keep = target_and_keep(dim)
    kept = [c for c, k in zip(tax.categories[dim], keep) if k]
    seen = counts[counts.dimension == dim].groupby("category")["count"].sum()
    mask = np.array([seen.get(c, 0) > 0 for c in kept])
    if mask.all():
        return 0.0
    best = np.where(mask, t, 0.0)
    return bm.js_distance(best / best.sum(), t)

DIMFLOOR = {d: dim_floor(d) for d in DIMS_ALL}
FLOOR = {p: float(np.mean([DIMFLOOR[d] for d in dims_for(p)])) for p in PROMPTS}

# --- coluna direita: R(d) e aderencia, por condicao com pares disponiveis --------
adhe = bm.AdherenceEvaluator(tax)
RIGHT = {}
for label, path in PAIR_FILES.items():
    if not os.path.exists(path):
        print(f"aviso: sem pares para {label} ({path}); coluna direita fica sem essa condicao")
        continue
    pr = pd.read_csv(path)
    pr["arch"] = pr["model"].map(CANON)
    for prompt in PROMPTS:
        sub = pr[pr["prompt"] == prompt]
        r_m, a_m = [], []
        for arch in MODELS:
            g = sub[sub.arch == arch]
            if not len(g):
                r_m.append(np.nan); a_m.append(np.nan); continue
            rs, ads = [], []
            for d in dims_for(prompt):
                G = adhe.instruction_response_matrix(d, g["inj_" + d], g["det_" + d])
                rs.append(adhe.residual_resistance(d, G))
                ads.append(adhe.adherence(d, g["inj_" + d], g["det_" + d],
                                          n_generated=len(g))["adherence"])
            r_m.append(np.nanmean(rs)); a_m.append(np.nanmean(ads))
        RIGHT[(label, prompt)] = (np.array(r_m), 1.0 - np.array(a_m))

# =================================================================================
NROW = len(PROMPTS) + len(PENDING)
fig, axs = plt.subplots(NROW, 2, figsize=(3.46, 0.92 * NROW + 1.25),
                        sharex=True, sharey=True,
                        gridspec_kw=dict(hspace=0.16, wspace=0.08,
                                         left=0.145, right=0.985, top=0.935,
                                         bottom=0.205 if not PEND else 0.115))
if NROW == 1:
    axs = axs[None, :]
x = np.arange(len(MODELS))

for i, prompt in enumerate(PROMPTS):
    # ---------------- esquerda ----------------
    ax = axs[i, 0]
    for cond, lab, col, mk in SERIES:
        m, lo, hi = LEFT[(cond, prompt)]
        ax.fill_between(x, lo, hi, color=col, alpha=0.13, linewidth=0, zorder=2)
        ax.plot(x, m, mk + "-", color=col, markersize=2.6, linewidth=0.9,
                markeredgecolor=SURF, markeredgewidth=0.3, zorder=3)
    if FLOOR[prompt] > 0.01:
        ax.axhline(FLOOR[prompt], color="#b9b8b3", lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)
    ax.set_ylabel(PLABEL[prompt], fontsize=6.2, fontweight="bold", labelpad=2)
    # ---------------- direita ----------------
    ax2 = axs[i, 1]
    for label, col in [("Dice", C_DICE), ("Timeline", C_TIME)]:
        if (label, prompt) not in RIGHT:
            continue
        r, miss = RIGHT[(label, prompt)]
        ax2.fill_between(x, np.minimum(r, miss), np.maximum(r, miss),
                         color=col, alpha=0.22, linewidth=0, zorder=2)
        ax2.plot(x, r, "D-", color=col, markersize=2.8, linewidth=1.0,
                 markeredgecolor=SURF, markeredgewidth=0.3, zorder=3)
    if not any((l, prompt) in RIGHT for l in ("Dice", "Timeline")):
        ax2.text(0.5, 0.5, "no saved reprompts", transform=ax2.transAxes,
                 ha="center", va="center", fontsize=5.6, color="#bfbeb9", style="italic")
    for a in (ax, ax2):
        a.set_ylim(0, 1); a.set_yticks([0, 0.5, 1.0])
        a.yaxis.grid(True, color=GRID, lw=0.4); a.set_axisbelow(True)
        a.tick_params(labelsize=5.8, length=1.6, pad=1.2)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    if i == 0:
        ax.set_title("divergence to target", fontsize=7.2, fontweight="bold", pad=4)
        ax2.set_title("$R(d)$ and adherence", fontsize=7.2, fontweight="bold", pad=4)

for r, name in enumerate(PENDING):
    for c in range(2):
        a = axs[len(PROMPTS) + r, c]
        a.set_ylim(0, 1); a.set_yticks([0, 0.5, 1.0])
        a.yaxis.grid(True, color=GRID, lw=0.4); a.set_axisbelow(True)
        a.tick_params(labelsize=5.8, length=1.6, pad=1.2)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
        if c == 0:
            a.set_ylabel(name, fontsize=6.2, fontweight="bold", labelpad=2, color="#9c9b96")
        else:
            a.text(0.5, 0.5, "pending", transform=a.transAxes, ha="center", va="center",
                   fontsize=6, color="#c9c8c3", style="italic")

for c in range(2):
    axs[-1, c].set_xticks(x)
    axs[-1, c].set_xticklabels(SHORT, rotation=90, fontsize=5.4)
for a in axs.ravel():
    a.label_outer()

handles = [Line2D([], [], color=c, marker=m, markersize=3.0, linewidth=1.0,
                  markeredgecolor=SURF, label=l) for _, l, c, m in SERIES]
handles += [Line2D([], [], color="#b9b8b3", ls=(0, (1.5, 1.5)), lw=0.9,
                   label="instrument floor"),
            Patch(facecolor="#9a9994", alpha=0.30, label="spread across dimensions"),
            Patch(facecolor=C_DICE, alpha=0.30, label="$R(d)$ to $1-$adherence")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.018),
           ncol=2, frameon=False, fontsize=5.8, handlelength=1.6,
           columnspacing=1.2, labelspacing=0.35)
fig.supylabel("divergence  /  instruction failure", fontsize=7.0, fontweight="bold", x=0.020)

fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.015)
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight", pad_inches=0.015)
print("ok:", OUT + ".pdf")
