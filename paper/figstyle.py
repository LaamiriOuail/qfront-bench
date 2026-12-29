"""One figure style for the paper (make_numbers.py and make_results_numbers.py both import it).

Rules (style.md): text in the paper's Computer Modern (matplotlib's bundled TrueType cmr10/cmb10, which embed
cleanly; usetex would need cm-super), no text below 8 pt (IOP: 8-12 pt at final size), figures drawn at their
printed width (IOP: 8.5 cm single column, 15 cm full width) so nothing is rescaled, Okabe-Ito colours with one meaning each, direct labels where they fit, no grid.
The colour sets were checked with the dataviz validator (all-pairs CVD and normal-vision separation pass):
  reduction groups  #0072B2 / #D55E00 / #009E73, random projection in neutral grey (context, not a hue);
  encodings (Fig. 6) #56B4E9 / #CC79A7 / #E69F00 (contrast below 3:1 on white: always direct-labelled).
"""
from __future__ import annotations

import matplotlib
import matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXTWIDTH = 15 / 2.54            # IOP full-width figure (15 cm); iopjournal text width is 153 mm
COLUMN = 8.5 / 2.54              # IOP single-column figure (8.5 cm)
MIN_PT = 8                       # IOP minimum text size at final size

INK, MUTED, RULE, BAND = "#1a1a1a", "#6b6b6b", "#b5b5b5", "#ececec"
BLUE, VERMILION, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#8C8C8C"
SKY, PURPLE, ORANGE = "#56B4E9", "#CC79A7", "#E69F00"

# The four groups of reductions used in the text: label, members (display order), colour.
GROUPS = [("supervised", ["nca", "mutual_info"], BLUE),
          ("unsupervised, linear", ["pca", "fastica"], VERMILION),
          ("unsupervised, non-linear", ["kernel_pca", "umap", "autoencoder"], GREEN),
          ("uninformed", ["random_projection"], GREY)]
GROUP_OF = {dr: (lab, col) for lab, members, col in GROUPS for dr in members}
DR_LABEL = {"pca": "PCA", "kernel_pca": "kernel PCA", "fastica": "FastICA", "nca": "NCA", "umap": "UMAP",
            "autoencoder": "autoencoder", "random_projection": "random projection",
            "mutual_info": "mutual information", "nca_perm": "NCA, permuted labels", "pls": "PLS"}
ENC_LABEL = {"E1": "E1", "E2": "E2", "E2p": "E2$'$", "E3": "E3", "E5": "E5", "E6": "E6"}
ENC_COLOUR = {"E2p": SKY, "E5": PURPLE, "E6": ORANGE}


def use():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": True, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.0, "lines.markersize": 4, "errorbar.capsize": 0,
        "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
        "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
    })


def panel(ax, letter, x=None, y=1.0, fig=None):
    """Bold panel letter (Springer and Nature style), level with the top of the axes.

    With fig given, the letter sits at the figure's left edge (same place in every figure); otherwise at x in axes
    coordinates."""
    import matplotlib.transforms as mtrans
    if fig is not None:
        tr = mtrans.blended_transform_factory(fig.transFigure, ax.transAxes)
        ax.text(0.004, y, letter, transform=tr, ha="left", va="bottom", fontsize=10, family="cmb10")
    else:
        ax.text(-0.02 if x is None else x, y, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                family="cmb10")


def save(fig, path):
    """Save at printed size; refuse any text below MIN_PT (the IOP rule), naming it."""
    fig.canvas.draw()                       # tick labels exist only after a draw
    small = [(t.get_text()[:30], t.get_fontsize()) for t in fig.findobj(matplotlib.text.Text)
             if t.get_text().strip() and t.get_visible() and t.get_fontsize() < MIN_PT - 1e-9]
    if small:
        raise ValueError(f"{path}: text below {MIN_PT} pt: {small[:8]}")
    fig.savefig(path)
    plt.close(fig)


def group_rows(gap=1.05):
    """y positions (top to bottom) of the eight reductions in their groups, with a gap between groups.

    Returns (positions: dict dr -> y, spans: list of (label, colour, y_top, y_bottom))."""
    pos, spans, y = {}, [], 0.0
    for lab, members, col in GROUPS:
        top = y
        for dr in members:
            pos[dr] = y
            y += 1
        spans.append((lab, col, top, y - 1))
        y += gap
    return pos, spans


def draw_groups(ax, spans, x_bar=-0.012, x_text=None, fontsize=8):
    """A coloured bar beside each group of rows and the group's name, muted, above its first row."""
    import matplotlib.transforms as mtrans
    tr = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
    for lab, col, top, bot in spans:
        ax.plot([x_bar, x_bar], [top - 0.4, bot + 0.4], transform=tr, color=col, lw=2.2, clip_on=False,
                solid_capstyle="butt")
        ax.text(x_bar if x_text is None else x_text, top - 0.62, lab, transform=tr, ha="right",
                va="bottom", fontsize=fontsize, color=MUTED, clip_on=False)
