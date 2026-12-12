"""Render the effective-support routed CarveKV pipeline as a vector PDF.

The legacy draw.io figure is intentionally not read or overwritten.  This file
creates a separate publication asset whose geometry and palette follow the
existing figure while reflecting the current algorithm.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ALGORITHM_LABELS = (
    "RoPE-complete MLA scoring",
    "prompt-wide rank-coverage global score",
    "exact tail attention mass",
    "effective support routing",
    "tail quota + global fill",
    "shared mask across layers",
)

FIGURE_SIZE = (10.87, 4.00)

INK = "#181818"
FRAME = "#666666"
BLUE = "#4379B0"
MID_GRAY = "#E7E7E7"
GREEN = "#5AAA61"
LIME = "#D1ED22"
ROPE = "#E9B447"
LAYER = "#74B2BB"
LIGHT_TEAL = "#D9EAEA"
TEAL = "#3B9C91"
LIGHT_ORANGE = "#F3D0B2"
ORANGE = "#D9793A"
SOFT_GRAY = "#F6F6F6"


def _panel(ax, x: float, width: float, title: str) -> None:
    ax.add_patch(
        Rectangle(
            (x, 3.2),
            width,
            39.0,
            facecolor="white",
            edgecolor=FRAME,
            linewidth=1.05,
            linestyle=(0, (3.2, 3.2)),
        )
    )
    ax.text(
        x + width / 2,
        38.9,
        title,
        ha="center",
        va="center",
        fontsize=12.3,
        fontweight="bold",
        linespacing=1.15,
    )


def _box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    facecolor: str = "white",
    edgecolor: str = FRAME,
    radius: float = 0.45,
    linewidth: float = 0.9,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle=f"round,pad=0.12,rounding_size={radius}",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
        )
    )


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    linewidth: float = 0.95,
    mutation_scale: float = 9.0,
    color: str = INK,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def _bracket(ax, x0: float, x1: float, y: float, label: str, *, below=False) -> None:
    direction = -1 if below else 1
    ax.plot([x0, x0, x1, x1], [y, y + direction * 0.55, y + direction * 0.55, y],
            color=INK, linewidth=0.75)
    ax.text(
        (x0 + x1) / 2,
        y + direction * 2.0,
        label,
        ha="center",
        va="center",
        fontsize=7.7,
    )


def _draw_input(ax, x: float) -> None:
    ax.text(x + 13.6, 33.7, "Input Data", ha="center", fontsize=11.0)
    _arrow(ax, x + 13.6, 32.2, x + 13.6, 27.5, linewidth=1.8, mutation_scale=14)

    token_y = 18.4
    token_w = 1.25
    gap = 0.92
    token_x = [x + 2.0 + index * (token_w + gap) for index in range(11)]
    colors = [BLUE, BLUE] + [MID_GRAY] * 6 + [GREEN] * 3
    for tx, color in zip(token_x, colors):
        ax.add_patch(
            Rectangle(
                (tx, token_y), token_w, 4.15,
                facecolor=color, edgecolor=INK, linewidth=0.8,
            )
        )

    _bracket(ax, token_x[0] - 0.25, token_x[1] + token_w + 0.25, 24.3,
             "Sink\n$N_s=4$")
    _bracket(ax, token_x[2] - 0.25, token_x[7] + token_w + 0.25, 24.3,
             "Mid tokens")
    _bracket(ax, token_x[8] - 0.25, token_x[10] + token_w + 0.25, 24.3,
             "Recent\n$N_r=16$")

    for tx in token_x[2:8]:
        _arrow(ax, tx + token_w / 2, 18.2, tx + token_w / 2, 14.3,
               linewidth=0.72, mutation_scale=6.8)
        ax.add_patch(
            Rectangle(
                (tx, 10.8), token_w, 3.45,
                facecolor=LIME, edgecolor=INK, linewidth=0.75,
            )
        )
    ax.text(x + 13.6, 7.1, "Protect boundaries;\nscore the mid region",
            ha="center", va="center", fontsize=7.7, linespacing=1.15)


def _draw_mla(ax, x: float) -> None:
    column_x = [x + 4.6, x + 12.0, x + 19.4]
    labels = [r"$t\!-\!1$", r"$t$", r"$n$"]
    for cx, label in zip(column_x, labels):
        ax.text(cx + 1.1, 32.3, label, ha="center", fontsize=10.5, fontweight="bold")
        ax.add_patch(Rectangle((cx, 25.0), 2.2, 5.0, facecolor=LIME,
                               edgecolor=INK, linewidth=0.8))
        ax.text(cx + 1.1, 27.5, r"$\mathbf{c}^{KV}$", ha="center", va="center",
                fontsize=9.8, fontweight="bold")
        ax.add_patch(Rectangle((cx, 17.4), 2.2, 4.3, facecolor=ROPE,
                               edgecolor=INK, linewidth=0.8))
        ax.text(cx + 1.1, 19.55, r"$\mathbf{k}^{R}$", ha="center", va="center",
                fontsize=9.8, fontweight="bold")
        _arrow(ax, cx + 1.1, 24.7, cx + 1.1, 21.9, mutation_scale=7.0)

    ax.text(x + 8.8, 27.5, r"$\cdots$", ha="center", va="center", fontsize=12)
    ax.text(x + 16.2, 27.5, r"$\cdots$", ha="center", va="center", fontsize=12)
    ax.text(x + 12.0, 14.0,
            r"$L_{ij}^{(h)}\!\propto\!(\mathbf{q}_i^{\rm abs,h})^\top\mathbf{c}_j^{KV}$"
            "\n" r"$+(\mathbf{q}_i^{R,h})^\top\mathbf{k}_j^R$",
            ha="center", va="center", fontsize=8.1, linespacing=1.2)
    ax.text(x + 12.0, 7.5,
            "RoPE-complete logits + value-aware norm\n"
            "No persistent expanded MHA KV",
            ha="center", va="center", fontsize=7.5, linespacing=1.25)


def _draw_views(ax, x: float) -> None:
    ax.text(x + 15.8, 34.1, "Global view", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#276A71")
    layer_y = [30.6, 27.6, 24.6, 21.6, 18.6]
    for layer, ly in zip([4, 6, 8, 12, 16], layer_y):
        _box(ax, x + 2.1, ly, 5.3, 2.1, facecolor=LAYER, radius=0.22)
        ax.text(x + 4.75, ly + 1.05, f"L{layer}", ha="center", va="center",
                fontsize=8.3)
        _arrow(ax, x + 7.7, ly + 1.05, x + 11.0, 25.7,
               linewidth=0.7, mutation_scale=6.2)
    _box(ax, x + 10.7, 23.2, 7.3, 5.0, facecolor=LIGHT_TEAL, radius=0.28)
    ax.text(x + 14.35, 25.7, "percentile\nranks", ha="center", va="center",
            fontsize=7.4)
    _arrow(ax, x + 18.25, 25.7, x + 20.0, 25.7, mutation_scale=7.0)
    _box(ax, x + 20.1, 23.2, 8.0, 5.0, facecolor="white", radius=0.28)
    ax.text(x + 24.1, 25.7, "rank-coverage\n$G$", ha="center", va="center",
            fontsize=7.5, fontweight="bold")
    ax.text(x + 19.0, 30.7, r"$\leq512$ prompt-wide" "\nstratified queries",
            ha="center", va="center", fontsize=7.1)
    ax.text(x + 20.5, 19.2, "mean rank + top-2 mean",
            ha="center", va="center", fontsize=7.1)

    ax.plot([x + 1.7, x + 29.3], [16.1, 16.1], color="#B2B2B2",
            linewidth=0.7, linestyle=(0, (2.5, 2.5)))
    ax.text(x + 5.1, 13.4, "Tail view", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#A95522")
    _box(ax, x + 9.0, 10.7, 6.0, 4.4, facecolor=LIGHT_ORANGE, radius=0.28)
    ax.text(x + 12.0, 12.9, "L16\nlast 512", ha="center", va="center",
            fontsize=7.2)
    _arrow(ax, x + 15.3, 12.9, x + 18.0, 12.9, mutation_scale=7.0)
    _box(ax, x + 18.2, 10.7, 9.9, 4.4, facecolor="white", radius=0.28)
    ax.text(x + 23.15, 12.9, "exact tail mass\n$T$",
            ha="center", va="center", fontsize=7.3, fontweight="bold",
            linespacing=1.0)
    ax.text(x + 15.7, 7.0, "Complete MLA logit; causal final-window queries",
            ha="center", va="center", fontsize=6.9)


def _draw_router(ax, x: float) -> None:
    # Align the two upper branches with the two lower allocation segments:
    # tail support controls the orange quota, while the global curve determines
    # the total budget whose remaining slots are filled from G.
    _box(ax, x + 2.1, 31.0, 10.1, 3.6, facecolor=LIGHT_ORANGE, radius=0.3)
    ax.text(x + 7.15, 32.8, "Tail $T$", ha="center", va="center",
            fontsize=9.0, fontweight="bold")
    _box(ax, x + 15.1, 31.0, 10.1, 3.6, facecolor=LIGHT_TEAL, radius=0.3)
    ax.text(x + 20.15, 32.8, "Global $G$", ha="center", va="center",
            fontsize=9.0, fontweight="bold")

    # Left: tail entropy and effective support.
    _arrow(ax, x + 7.15, 30.7, x + 7.15, 29.0, mutation_scale=7.0)
    ax.text(x + 7.15, 27.7, r"$p_T=T/\sum_jT[j]$",
            ha="center", va="center", fontsize=7.4)
    ax.text(x + 7.15, 24.2, r"$N_{\rm eff}=\exp(H(p_T))$",
            ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.text(x + 7.15, 20.7,
            r"$K_{\rm tail}=\min(K,\mathrm{round}(N_{\rm eff}))$",
            ha="center", va="center", fontsize=6.8)

    # Right: the original knee/coverage view, now explicitly responsible for K.
    axis_x0, axis_x1 = x + 15.3, x + 25.2
    axis_y0, axis_y1 = 20.0, 29.2
    knee_x, cov_x = x + 19.2, x + 22.2
    ax.add_patch(Rectangle((axis_x0, axis_y0), cov_x - axis_x0,
                           axis_y1 - axis_y0, facecolor=TEAL,
                           edgecolor="none", alpha=0.62))
    ax.add_patch(Rectangle((cov_x, axis_y0), axis_x1 - cov_x,
                           axis_y1 - axis_y0, facecolor=ORANGE,
                           edgecolor="none", alpha=0.66))
    _arrow(ax, axis_x0, axis_y0, axis_x1 + 0.5, axis_y0,
           linewidth=0.75, mutation_scale=6.5)
    _arrow(ax, axis_x0, axis_y0, axis_x0, axis_y1 + 0.6,
           linewidth=0.75, mutation_scale=6.5)
    ax.plot(
        [x + 16.1, x + 16.5, x + 17.2, x + 18.2, x + 19.5,
         x + 21.0, x + 22.7, x + 24.5],
        [27.8, 26.4, 24.7, 23.2, 22.0, 21.2, 20.7, 20.5],
        color=BLUE,
        linewidth=1.25,
    )
    ax.plot([knee_x, knee_x], [axis_y0, axis_y1 + 0.3],
            color=ORANGE, linewidth=0.75, linestyle=(0, (2.5, 2.5)))
    ax.plot([cov_x, cov_x], [axis_y0, axis_y1 + 0.3],
            color="#B43B3B", linewidth=0.75, linestyle=(0, (2.5, 2.5)))
    ax.text(x + 14.75, 24.6, "importance", ha="center", va="center",
            fontsize=5.3, rotation=90)
    ax.text(x + 25.5, 19.4, "rank", ha="center", va="center",
            fontsize=5.3)
    ax.text(knee_x, 18.8, "knee", ha="center", va="center",
            fontsize=5.0, color="#B36A2A")
    ax.text(cov_x, 18.8, "cov", ha="center", va="center",
            fontsize=5.0, color="#9B2D2D")
    ax.text(x + 17.0, 20.7, "keep", ha="center", va="center",
            fontsize=5.5, color="white", fontweight="bold")
    ax.text(x + 23.7, 20.7, "pool", ha="center", va="center",
            fontsize=5.5, color="white", fontweight="bold")
    _arrow(ax, x + 20.15, 30.7, x + 20.15, 29.5, mutation_scale=6.5)
    ax.text(x + 20.15, 16.2,
            r"$K=\max(k_{\rm knee},k_{\rm cov})$",
            ha="center", va="center", fontsize=6.8, fontweight="bold")

    # Both quantities feed the routed allocation below.
    _arrow(ax, x + 7.15, 19.3, x + 7.15, 13.35, mutation_scale=7.0)
    _arrow(ax, x + 20.15, 15.1, x + 20.15, 13.35, mutation_scale=7.0)
    _box(ax, x + 3.0, 9.4, 21.2, 4.0, facecolor=SOFT_GRAY, radius=0.3)
    ax.add_patch(Rectangle((x + 3.9, 10.35), 7.2, 2.1, facecolor=ORANGE,
                           edgecolor=INK, linewidth=0.75))
    ax.add_patch(Rectangle((x + 11.1, 10.35), 12.2, 2.1, facecolor=TEAL,
                           edgecolor=INK, linewidth=0.75))
    ax.text(x + 7.5, 11.4, "tail quota", ha="center", va="center",
            fontsize=7.1, color="white", fontweight="bold")
    ax.text(x + 17.2, 11.4, "global fill", ha="center", va="center",
            fontsize=7.1, color="white", fontweight="bold")
    ax.text(x + 13.6, 7.4, "Tail quota + global fill",
            ha="center", va="center", fontsize=8.3, fontweight="bold")
    ax.text(x + 13.6, 5.1,
            r"pool rank: $\alpha r_T+(1-\alpha)r_G$, $\alpha=K_{\rm tail}/K$",
            ha="center", va="center", fontsize=6.7)


def _draw_cache(ax, x: float) -> None:
    ax.text(x + 11.4, 34.2, "One shared mask across layers",
            ha="center", va="center", fontsize=8.4)
    ax.text(x + 11.4, 31.5, "exact physical budget",
            ha="center", va="center", fontsize=7.8)

    segments = [
        (x + 2.2, 3.2, BLUE, "sink"),
        (x + 5.4, 8.5, TEAL, "kept"),
        (x + 13.9, 4.1, ORANGE, "super"),
        (x + 18.0, 2.8, GREEN, "recent"),
    ]
    for sx, width, color, label in segments:
        ax.add_patch(Rectangle((sx, 23.3), width, 4.25, facecolor=color,
                               edgecolor=INK, linewidth=0.85))
        ax.add_patch(Rectangle((sx, 17.6), width, 3.15, facecolor=color,
                               edgecolor=INK, linewidth=0.85, alpha=0.72))
        ax.text(sx + width / 2, 14.6, label, ha="center", va="center",
                fontsize=6.6)
    ax.text(x + 0.9, 25.4, r"$\mathbf{c}^{KV}$", ha="center", va="center",
            fontsize=8.0, rotation=90, fontweight="bold")
    ax.text(x + 0.9, 19.2, r"$\mathbf{k}^{R}$", ha="center", va="center",
            fontsize=8.0, rotation=90, fontweight="bold")
    _bracket(ax, x + 2.2, x + 20.8, 27.9, "50--70% of MLA baseline")

    ax.text(x + 11.4, 10.7,
            r"Evicted mid tokens $\rightarrow$" "\npooled super tokens",
            ha="center", va="center", fontsize=7.2, linespacing=1.05)
    ax.text(x + 11.4, 6.7,
            "Latent and RoPE tracks aligned",
            ha="center", va="center", fontsize=7.2)


def render(output_path: str | Path) -> None:
    """Write the publication-ready vector PDF to ``output_path``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, facecolor="white")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 50)
    ax.axis("off")

    ax.text(75, 47.0, "CarveKV Pipeline", ha="center", va="center",
            fontsize=18.5, fontweight="bold")

    panels = [
        (1.7, 27.4, "Input Token Sequence"),
        (30.4, 25.2, "RoPE-Complete\nMLA Scoring"),
        (58.8, 31.2, "Global + Tail\nImportance Views"),
        (93.2, 27.4, "Effective-Support\nRouting"),
        (123.6, 24.6, "Shared Physical\nCache Layout"),
    ]
    for px, width, title in panels:
        _panel(ax, px, width, title)

    _draw_input(ax, panels[0][0])
    _draw_mla(ax, panels[1][0])
    _draw_views(ax, panels[2][0])
    _draw_router(ax, panels[3][0])
    _draw_cache(ax, panels[4][0])

    for left, right in zip(panels[:-1], panels[1:]):
        _arrow(ax, left[0] + left[1] + 0.35, 22.7, right[0] - 0.35, 22.7,
               linewidth=1.1, mutation_scale=10.0)

    fig.subplots_adjust(left=0.002, right=0.998, bottom=0.01, top=0.99)
    fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).with_name(
        "pipeline_effective_support_routed_combined.pdf"
    ))
