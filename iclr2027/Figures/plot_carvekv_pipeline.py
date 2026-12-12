"""Render the current CarveKV pipeline as a compact vector figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


PANEL_TEXT = (
    "RoPE-complete | Rank coverage | Effective support | "
    "Tail quota + global fill"
)
FIGURE_SIZE = (12.8, 3.05)


def _box(ax, x, y, width, height, *, facecolor="white", edgecolor="#606060",
         linewidth=1.0, radius=0.45):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.18,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.2,
            color="#333333",
        )
    )


def render(output_path: str | Path) -> None:
    """Write the publication-ready vector diagram to output_path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "pdf.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26)
    ax.axis("off")

    panel_x = [1, 20.2, 39.5, 60.2, 80.9]
    panel_w = [17.0, 17.0, 18.2, 18.5, 18.0]
    titles = [
        "Input token sequence",
        "Compressed MLA cache",
        "Global rank-coverage score",
        "Effective-support routing",
        "Shared physical cache",
    ]
    for x, width, title in zip(panel_x, panel_w, titles):
        _box(ax, x, 1, width, 22.5, edgecolor="#6A6A6A", radius=0.25)
        ax.text(
            x + width / 2,
            21.4,
            title,
            ha="center",
            va="center",
            fontsize=10.8,
            fontweight="bold",
        )

    token_x = [2.6 + 1.45 * idx for idx in range(10)]
    token_colors = ["#4077AD", "#4077AD"] + ["#E6E6E6"] * 6 + ["#5AAA61"] * 2
    for x, color in zip(token_x, token_colors):
        ax.add_patch(Rectangle((x, 8.1), 0.9, 3.1, facecolor=color,
                               edgecolor="#202020", linewidth=0.8))
    ax.text(4.1, 13.0, "sink\n$N_s=4$", ha="center", va="center", fontsize=8.2)
    ax.text(9.5, 13.0, "mid tokens", ha="center", va="center", fontsize=8.2)
    ax.text(15.4, 13.0, "recent\n$N_r=16$", ha="center", va="center", fontsize=8.2)
    ax.text(9.5, 5.3, "protect boundaries;\nscore the mid region",
            ha="center", va="center", fontsize=8.5)

    for x in [22.6, 27.1, 31.6]:
        ax.add_patch(Rectangle((x, 12.2), 2.5, 3.0, facecolor="#CBEA38",
                               edgecolor="#303030", linewidth=0.8))
        ax.add_patch(Rectangle((x, 8.5), 2.5, 2.2, facecolor="#E8B44D",
                               edgecolor="#303030", linewidth=0.8))
        ax.text(x + 1.25, 13.7, r"$\mathbf{c}^{KV}$", ha="center", va="center")
        ax.text(x + 1.25, 9.6, r"$\mathbf{k}^{R}$", ha="center", va="center")
    ax.text(28.7, 17.6, "latent + decoupled RoPE key",
            ha="center", va="center", fontsize=8.6)
    ax.text(28.7, 5.3, "weight absorption:\nno persistent expanded KV",
            ha="center", va="center", fontsize=8.5)

    layer_y = [16.7, 14.2, 11.7, 9.2, 6.7]
    for layer, y in zip([4, 6, 8, 12, 16], layer_y):
        _box(ax, 41.0, y, 5.0, 1.5, facecolor="#7FC1C7", radius=0.18)
        ax.text(43.5, y + 0.75, f"L{layer}", ha="center", va="center", fontsize=8.0)
        _arrow(ax, 46.2, y + 0.75, 49.0, 12.5)
    _box(ax, 48.7, 10.4, 6.3, 4.2, facecolor="#EEF5F5", radius=0.25)
    ax.text(51.85, 12.5, "percentile\nranks", ha="center", va="center",
            fontsize=8.3)
    _arrow(ax, 55.2, 12.5, 56.2, 12.5)
    ax.text(56.9, 12.5, r"$G$", ha="center", va="center",
            fontsize=15, fontweight="bold")
    ax.text(49.0, 18.8, "RoPE-complete attention\n<=512 stratified queries",
            ha="center", va="center", fontsize=8.4)
    ax.text(49.0, 4.2, "Rank coverage:\nmean rank + top-2 mean",
            ha="center", va="center", fontsize=8.5)

    _box(ax, 62.0, 15.1, 6.1, 2.8, facecolor="#DDEDEE", radius=0.2)
    ax.text(65.05, 16.5, "Global $G$", ha="center", va="center", fontsize=8.6)
    _box(ax, 70.5, 15.1, 6.1, 2.8, facecolor="#F5D4B8", radius=0.2)
    ax.text(73.55, 16.5, "Tail $T$\nfinal 512", ha="center", va="center",
            fontsize=8.2)
    _arrow(ax, 65.1, 14.8, 69.3, 11.8)
    _arrow(ax, 73.5, 14.8, 69.3, 11.8)
    ax.text(69.3, 11.1, r"$N_{\rm eff}=\exp(H(p_T))$",
            ha="center", va="center", fontsize=9.0)
    ax.text(69.3, 8.3, r"$k_{\rm tail}=\min(k^\star,\mathrm{round}(N_{\rm eff}))$",
            ha="center", va="center", fontsize=8.5)
    _box(ax, 63.0, 3.8, 12.6, 2.7, facecolor="#F2F2F2", radius=0.2)
    ax.text(69.3, 5.15, "Tail quota + global fill",
            ha="center", va="center", fontsize=9.0, fontweight="bold")

    segments = [
        (83.0, 3.0, "#4077AD", "sink"),
        (86.0, 6.8, "#3C9E93", "kept"),
        (92.8, 3.0, "#D97838", "super"),
        (95.8, 2.1, "#5AAA61", "recent"),
    ]
    for x, width, color, label in segments:
        ax.add_patch(Rectangle((x, 10.2), width, 4.4, facecolor=color,
                               edgecolor="#202020", linewidth=0.9))
        ax.text(x + width / 2, 8.4, label, ha="center", va="center", fontsize=8.1)
    ax.text(90.5, 17.4, "one mask for every layer",
            ha="center", va="center", fontsize=8.8)
    ax.text(90.5, 5.0, "exact physical budget;\nlatent and RoPE tracks aligned",
            ha="center", va="center", fontsize=8.5)

    for index in range(len(panel_x) - 1):
        _arrow(
            ax,
            panel_x[index] + panel_w[index] + 0.25,
            12.3,
            panel_x[index + 1] - 0.25,
            12.3,
        )

    fig.tight_layout(pad=0.1)
    fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).with_name("pipeline4.drawio.pdf"))
