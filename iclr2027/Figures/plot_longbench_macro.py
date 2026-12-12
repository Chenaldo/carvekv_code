"""Render the matched-budget LongBench task comparison used in the paper."""

from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = (
    "Full cache",
    "CarveKV (ours)",
    "Tail-only routing",
    "SnapKV-style MLA",
)

TASK_RESULTS = OrderedDict(
    [
        ("Qasper", (11.411803740088404, 9.436551645582822, 11.280744713021809, 10.663894279865975)),
        ("GovReport", (29.291891038398987, 26.145760119747642, 21.27650410617148, 23.568530993742247)),
        ("LCC", (59.21, 58.38, 58.0, 59.82)),
        ("RepoBench-P", (42.41, 42.98, 42.68, 43.31)),
        ("HotpotQA", (9.758354838530385, 9.384539495073469, 9.708434552866393, 9.716156983736065)),
        ("PassageCount", (3.5, 3.0, 3.166666666666666, 3.166666666666666)),
        ("PassageRetrieval-en", (5.566666666666666, 5.4, 5.733333333333333, 5.4)),
        ("QMSum", (21.505611937359014, 21.668876635502624, 20.726167554162565, 21.531995902858686)),
    ]
)

MACRO_RESULTS = OrderedDict(
    (
        method,
        sum(scores[method_index] for scores in TASK_RESULTS.values()) / len(TASK_RESULTS),
    )
    for method_index, method in enumerate(METHODS)
)

FIGURE_SIZE = (6.85, 2.55)
BAR_WIDTH = 0.19

TASK_LABELS = (
    "Qasper",
    "GovReport",
    "LCC",
    "RepoBench-\nP",
    "HotpotQA",
    "Passage\nCount",
    "Passage\nRetrieval",
    "QMSum",
)


def render(output_path: str | Path) -> None:
    """Write the publication-ready vector chart to ``output_path``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 8.2,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.8,
            "pdf.fonttype": 42,
        }
    )

    tasks = list(TASK_RESULTS)
    x_positions = list(range(len(tasks)))
    colors = ("#555555", "#E64B4B", "#8CB3DF", "#4C86C6")
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    for method_index, method in enumerate(METHODS):
        offset = (method_index - 1.5) * BAR_WIDTH
        scores = [TASK_RESULTS[task][method_index] for task in tasks]
        bars = ax.bar(
            [position + offset for position in x_positions],
            scores,
            width=BAR_WIDTH,
            color=colors[method_index],
            edgecolor="none",
            label=method,
        )
        ax.bar_label(
            bars,
            labels=[f"{score:.1f}" for score in scores],
            padding=1.2,
            fontsize=5.2,
            rotation=90,
            fontweight="bold" if method == "CarveKV (ours)" else "normal",
        )

    ax.set_ylim(0, 66)
    ax.set_yticks(range(0, 61, 10))
    ax.set_ylabel("LongBench score (higher is better)")
    ax.set_xticks(x_positions, TASK_LABELS)
    ax.yaxis.grid(True, color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#777777")
    ax.tick_params(axis="y", length=3, color="#777777")
    ax.tick_params(axis="x", length=0, pad=4)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        frameon=False,
        fontsize=7.0,
        handlelength=1.5,
        columnspacing=1.0,
    )

    fig.tight_layout(pad=0.25)
    fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).with_name("longbench_macro.pdf"))
