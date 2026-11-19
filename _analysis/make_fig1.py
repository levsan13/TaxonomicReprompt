"""Figura 1 (workflow) redesenhada para largura dupla do IEEEtran.

Tela = 7.16 x 2.48 in, exatamente \textwidth de figure*, entao a escala na pagina
e 1.0: o corpo de fonte visto aqui e o corpo impresso. Nada abaixo de 7 pt.
Paleta e tipografia herdadas de make_fig2.py (Dice verde, Timeline laranja, Times).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path

# ---- identidade visual -----------------------------------------------------------
C_TIME, C_DICE = "#eb6834", "#1baf7a"
INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb"
C_CODE, C_LLM = "#2a78d6", "#8a6bbf"          # sitio de execucao: codigo vs LLM
C_CODE_D, C_LLM_D = "#1b568f", "#5f4489"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "text.color": INK, "pdf.fonttype": 42,
    "figure.facecolor": SURF, "savefig.facecolor": SURF,
})

W, H = 7.16, 2.48
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

DASH = (0, (2.2, 1.8))

def box(x, y, w, h, fc, ec, lw=0.7, r=0.030, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fc,
                 edgecolor=ec, linewidth=lw, zorder=z))

def txt(x, y, s, size=8, color=INK, weight="normal", style="normal",
        ha="center", va="center", z=6):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
            fontstyle=style, ha=ha, va=va, zorder=z)

def arrow(x0, y0, x1, y1, color=INK2, lw=1.0, rad=0.0, ls="solid", z=4, ms=6,
          cs=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                 mutation_scale=ms, color=color, linewidth=lw, zorder=z,
                 linestyle=ls, shrinkA=1.0, shrinkB=1.0,
                 connectionstyle=cs or f"arc3,rad={rad}"))

# ==================================================================================
# geometria
# ==================================================================================
PX, PW, PH = 2.50, 3.16, 1.00
TIME_Y, DICE_Y = 0.34, 1.42
MIDY = (TIME_Y + DICE_Y + PH) / 2                     # 1.38
BYPASS_Y = 0.20
GX, GW = 5.86, 1.26
GY, GH = TIME_Y, DICE_Y + PH - TIME_Y                 # acompanha os dois paineis

# ---- 1. entrada -------------------------------------------------------------------
box(0.02, MIDY - 0.23, 0.70, 0.46, "#f2f1ed", MUTED, 0.7)
txt(0.37, MIDY + 0.07, "under-specified", 7.4, INK2)
txt(0.37, MIDY - 0.08, "prompt", 7.4, INK2)
arrow(0.74, MIDY, 0.88, MIDY, MUTED, 0.9)

# ---- 2. decisao -------------------------------------------------------------------
DX, DW, DH = 0.90, 1.06, 0.70
DY = MIDY - DH / 2
box(DX, DY, DW, DH, "#fdf0ee", "#d9857a", 0.8)
txt(DX + DW / 2, DY + DH - 0.14, "which dimensions", 7.6, "#a8493c", "bold")
txt(DX + DW / 2, DY + DH - 0.28, "did the prompt fix?", 7.6, "#a8493c", "bold")
txt(DX + DW / 2, DY + 0.21, "race $\\cdot$ gender", 7.2, INK2)
txt(DX + DW / 2, DY + 0.09, "age $\\cdot$ body shape", 7.2, INK2)

# ---- 3. paineis -------------------------------------------------------------------
def panel(y, name, col, tint, qualifier, feedback):
    box(PX, y, PW, PH, tint, col, 0.9)
    txt(PX + 0.10, y + PH - 0.135, name, 9.0, col, "bold", ha="left")

    tx, tw, th = PX + 0.09, 0.58, 0.34
    ty = y + PH / 2 - th / 2 - 0.06
    box(tx, ty, tw, th, SURF, MUTED, 0.6)
    txt(tx + tw / 2, ty + th - 0.115, "taxonomy", 7.2, INK2)
    txt(tx + tw / 2, ty + 0.105, "$T$", 8.4, INK)

    bx, bw, bh = PX + 1.02, 1.32, 0.32
    y_code, y_llm = y + 0.42, y + 0.05
    box(bx, y_code, bw, bh, "#eaf2fc", C_CODE, 0.8)
    txt(bx + bw / 2, y_code + bh - 0.115, "code-side draw", 8.0, C_CODE_D, "bold")
    txt(bx + bw / 2, y_code + 0.095, qualifier, 7.2, C_CODE, style="italic")
    box(bx, y_llm, bw, bh, "#f3eefa", C_LLM, 0.8)
    txt(bx + bw / 2, y_llm + bh - 0.115, "LLM rewriter", 8.0, C_LLM_D, "bold")
    txt(bx + bw / 2, y_llm + 0.095, "draw delegated", 7.2, C_LLM, style="italic")
    txt(bx - 0.13, y + PH / 2 - 0.06, "or", 7.6, MUTED, style="italic")

    arrow(tx + tw + 0.01, ty + th - 0.05, bx - 0.02, y_code + bh / 2, MUTED, 0.7,
          rad=-0.25, ls=DASH, ms=5)
    arrow(tx + tw + 0.01, ty + 0.05, bx - 0.02, y_llm + bh / 2, MUTED, 0.7,
          rad=0.25, ls=DASH, ms=5)

    ox = bx + bw
    jx, jy = ox + 0.30, y + PH / 2 - 0.06
    arrow(ox + 0.02, y_code + bh / 2, jx, jy, col, 0.9, rad=-0.18, ms=5)
    arrow(ox + 0.02, y_llm + bh / 2, jx, jy, col, 0.9, rad=0.18, ms=5)
    txt(jx + 0.05, jy + 0.09, "reprompt", 7.8, col, "bold", ha="left")
    txt(jx + 0.05, jy - 0.06, "with profile", 7.2, INK2, ha="left")

    if feedback:
        arrow(jx + 0.18, jy + 0.30, bx + bw + 0.02, y_code + bh - 0.09,
              col, 0.75, rad=0.42, ls=DASH, ms=5)
        txt(bx + bw - 0.10, y + PH - 0.135, "emitted counts $c^{(k)}$",
            7.0, "#9c4415", ha="right")
    return jx + 0.62

panel(DICE_Y, "Dice", C_DICE, "#eefaf5", "weighted", False)
panel(TIME_Y, "Timeline", C_TIME, "#fdf1ec", "deficit-weighted", True)

# ---- 4. decisao -> paineis ---------------------------------------------------------
arrow(DX + DW, DY + DH - 0.16, PX - 0.02, DICE_Y + PH / 2, MUTED, 1.1, rad=-0.16)
arrow(DX + DW, DY + 0.16, PX - 0.02, TIME_Y + PH / 2, MUTED, 1.1, rad=0.16)
txt(2.20, DICE_Y + PH - 0.16, "unspecified", 7.4, INK2)
txt(2.20, DICE_Y + PH - 0.30, "dimensions", 7.4, INK2)

# ---- 5. desvio: o que o prompt ja fixou --------------------------------------------
_bx0, _by1 = DX + DW / 2, BYPASS_Y
_bx1 = GX + GW / 2
ax.add_patch(PathPatch(Path([(_bx0, DY - 0.02), (_bx0, _by1), (_bx1, _by1),
                             (_bx1, GY - 0.10)],
                            [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]),
                       fill=False, edgecolor=MUTED, lw=1.0, linestyle=DASH,
                       joinstyle="round", zorder=3))
arrow(_bx1, GY - 0.10, _bx1, GY - 0.005, MUTED, 1.0, ms=6)
txt(3.90, BYPASS_Y - 0.135,
    "dimensions the prompt already fixed are preserved, not drawn",
    7.2, MUTED, style="italic")

# ---- 6. difusao --------------------------------------------------------------------
box(GX, GY, GW, GH, "#eef6f0", "#5f9d78", 0.9)
txt(GX + GW / 2, GY + GH - 0.19, "diffusion model", 8.6, "#2f6b48", "bold")
txt(GX + GW / 2, GY + GH / 2 + 0.20,
    "$\\mathbf{x}_L \\!\\rightarrow\\! \\mathbf{x}_0$", 9.6, INK)
arrow(GX + GW / 2, GY + GH / 2 + 0.06, GX + GW / 2, GY + GH / 2 - 0.10,
      "#5f9d78", 0.9, ms=5)
txt(GX + GW / 2, GY + GH / 2 - 0.22, "image", 7.8, INK2)

arrow(PX + PW, DICE_Y + PH / 2 - 0.06, GX - 0.02, GY + GH - 0.66, C_DICE, 1.2, rad=0.10)
arrow(PX + PW, TIME_Y + PH / 2 - 0.06, GX - 0.02, GY + 0.62, C_TIME, 1.2, rad=-0.10)

fig.savefig("/root/paper/figures/fig1_workflow.pdf", pad_inches=0.0)
fig.savefig("/root/paper/figures/fig1_workflow.png", dpi=260, pad_inches=0.0)
print("ok -> figures/fig1_workflow.pdf  (%.2f x %.2f in)" % (W, H))
