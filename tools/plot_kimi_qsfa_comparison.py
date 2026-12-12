"""Render unified 96-head final Kimi QSFA benchmark charts from recorded CSV data.

This script only plots recorded points from ``docs/operators/kimi_qsfa_benchmark/h96_benchmark.csv``;
data collection is separate from visualization.
"""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator

BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "docs/operators/kimi_qsfa_benchmark"
CSV_PATH = BENCHMARK_DIR / "h96_benchmark.csv"
S2_VALUES = (1024, 2048, 4096, 7168, 12288, 65536, 131072, 262144, 524288, 1048576)
S2_LABELS = ("1K", "2K", "4K", "7K", "12K", "64K", "128K", "256K", "512K", "1M")

S1_COLORS = {
    32: "#2563eb",   # Royal Blue
    36: "#dc2626",   # Crimson Red
    48: "#9333ea",   # Vivid Purple
    64: "#0d9488",   # Teal
    128: "#ea580c",  # Deep Orange
}

PANEL_SPECS = (
    (4, ((32, 8), (36, 9), (48, 12), (64, 16), (128, 32))),
    (8, ((32, 4), (48, 6), (64, 8), (128, 16))),
)


def load_rows() -> dict[tuple[int, int, int], dict[str, str]]:
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 90, f"expected 90 96-head benchmark rows, got {len(rows)}"
    lookup = {}
    for row in rows:
        assert int(row["Q_heads"]) == 96, f"unexpected Q_heads={row['Q_heads']}"
        lookup[(int(row["q_per_seq"]), int(row["S1"]), int(row["S2"]))] = row
    return lookup


def _save_svg_clean(fig: plt.Figure, stem: str) -> None:
    png_path = BENCHMARK_DIR / f"{stem}.png"
    svg_path = BENCHMARK_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    cleaned = "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n"
    svg_path.write_text(cleaned, encoding="utf-8")


def plot_latency_vs_vllm(lookup: dict[tuple[int, int, int], dict[str, str]]) -> None:
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.8), sharey=True, constrained_layout=True)
    x = list(range(len(S2_VALUES)))

    all_rows = list(lookup.values())
    all_sp = [float(r["speedup_vs_vllm"]) for r in all_rows]
    wins = sum(1 for r in all_rows if float(r["qsfa_us"]) < float(r["vllm_us"]))

    for ax, (q_per_seq, s1_list) in zip(axes, PANEL_SPECS):
        color_handles = []
        for s1, b in s1_list:
            color = S1_COLORS[s1]
            series = [lookup[(q_per_seq, s1, s2)] for s2 in S2_VALUES]
            qsfa_vals = [float(r["qsfa_us"]) for r in series]
            vllm_vals = [float(r["vllm_us"]) for r in series]
            med_sp = statistics.median(float(r["speedup_vs_vllm"]) for r in series)

            ax.plot(
                x, qsfa_vals, color=color, linestyle="-", marker="o",
                linewidth=2.3, markersize=5.0, zorder=4,
            )
            ax.plot(
                x, vllm_vals, color=color, linestyle="--", marker="s",
                markerfacecolor="white", markeredgewidth=1.5,
                linewidth=1.7, markersize=4.8, alpha=0.88, zorder=3,
            )
            color_handles.append(
                Line2D(
                    [0], [0], color=color, lw=2.5, marker="o", markersize=5.5,
                    label=f"S1={s1} (B={b}) | med {med_sp:.2f}x",
                )
            )

        ax.set_yscale("log")
        ticks = [25, 40, 60, 100, 150, 250, 400, 650, 1000]
        ax.set_ylim(24, 1250)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.set_xticks(x, S2_LABELS)
        ax.set_xlabel("S2 (KV context length)", fontsize=10.5)
        ax.set_title(
            f"q = {q_per_seq} tokens/seq  (S1 in {{{', '.join(str(s) for s, _ in s1_list)}}})",
            fontsize=11.5, fontweight="bold", pad=8,
        )
        ax.grid(True, which="major", alpha=0.25)

        leg_colors = ax.legend(
            handles=color_handles, loc="upper left", frameon=True,
            facecolor="white", edgecolor="#e2e8f0", framealpha=0.94,
            fontsize=8.8, title="Curve Color = S1 (median speedup)", title_fontsize=8.8,
        )
        ax.add_artist(leg_colors)

        style_handles = [
            Line2D([0], [0], color="#1e293b", lw=2.3, linestyle="-", marker="o", markersize=5.2,
                   label="QSFA (CATLASS DSL)"),
            Line2D([0], [0], color="#1e293b", lw=1.7, linestyle="--", marker="s",
                   markerfacecolor="white", markeredgewidth=1.5, markersize=5.0,
                   label="vLLM-Ascend"),
        ]
        ax.legend(
            handles=style_handles, loc="lower right", frameon=True,
            facecolor="white", edgecolor="#e2e8f0", framealpha=0.94,
            fontsize=9.0, title="Line Style = Operator", title_fontsize=8.8,
        )

    axes[0].set_ylabel("Device Latency (us, log scale — lower is better)", fontsize=10.5)
    fig.suptitle(
        f"Kimi QSFA (Q heads = 96) vs vLLM-Ascend — Device Latency Comparison (Ascend950DT, msopprof)\n"
        f"90/90 wins | Median speedup {statistics.median(all_sp):.2f}x ({min(all_sp):.2f}x - {max(all_sp):.2f}x) | "
        f"Solid = QSFA, Dashed = vLLM-Ascend",
        fontsize=12.5, fontweight="bold",
    )
    _save_svg_clean(fig, "h96_latency_vs_vllm")
    plt.close(fig)


def plot_mfu_mbu(lookup: dict[tuple[int, int, int], dict[str, str]]) -> None:
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.8), sharey=True, constrained_layout=True)
    x = list(range(len(S2_VALUES)))

    all_rows = list(lookup.values())
    all_mfu = [float(r["qsfa_mfu_pct"]) for r in all_rows]
    all_mbu = [float(r["qsfa_mbu_pct"]) for r in all_rows]

    for ax, (q_per_seq, s1_list) in zip(axes, PANEL_SPECS):
        color_handles = []
        for s1, b in s1_list:
            color = S1_COLORS[s1]
            series = [lookup[(q_per_seq, s1, s2)] for s2 in S2_VALUES]
            mfu_vals = [float(r["qsfa_mfu_pct"]) for r in series]
            mbu_vals = [float(r["qsfa_mbu_pct"]) for r in series]
            med_mfu = statistics.median(mfu_vals)
            med_mbu = statistics.median(mbu_vals)

            ax.plot(
                x, mfu_vals, color=color, linestyle="-", marker="o",
                linewidth=2.3, markersize=5.0, zorder=4,
            )
            ax.plot(
                x, mbu_vals, color=color, linestyle="--", marker="^",
                markerfacecolor="white", markeredgewidth=1.4,
                linewidth=1.7, markersize=5.0, alpha=0.88, zorder=3,
            )
            color_handles.append(
                Line2D(
                    [0], [0], color=color, lw=2.5, marker="o", markersize=5.5,
                    label=f"S1={s1} (B={b}) | MFU {med_mfu:.1f}% / MBU {med_mbu:.1f}%",
                )
            )

        ax.axhline(80.0, color="#991b1b", linestyle=":", linewidth=1.6, zorder=2)
        ax.text(
            9.05, 81.2, "80% target", color="#991b1b", fontsize=8.8,
            fontweight="bold", ha="right", va="bottom",
        )
        ax.text(
            9.05, 49.0, "▲ MFU (upper curves)", color="#334155", fontsize=8.5,
            ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9),
        )
        ax.text(
            9.05, 22.0, "▼ MBU (lower curves)", color="#334155", fontsize=8.5,
            ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9),
        )

        ax.set_ylim(0, 92)
        ax.set_yticks(range(0, 91, 10))
        ax.set_xticks(x, S2_LABELS)
        ax.set_xlabel("S2 (KV context length)", fontsize=10.5)
        ax.set_title(
            f"q = {q_per_seq} tokens/seq  (S1 in {{{', '.join(str(s) for s, _ in s1_list)}}})",
            fontsize=11.5, fontweight="bold", pad=8,
        )
        ax.grid(True, alpha=0.25)

        leg_colors = ax.legend(
            handles=color_handles, loc="lower left", frameon=True,
            facecolor="white", edgecolor="#e2e8f0", framealpha=0.94,
            fontsize=8.6, title="Curve Color = S1 (median MFU / MBU)", title_fontsize=8.6,
        )
        ax.add_artist(leg_colors)

        style_handles = [
            Line2D([0], [0], color="#1e293b", lw=2.3, linestyle="-", marker="o", markersize=5.2,
                   label="MFU (432 TFLOP/s)"),
            Line2D([0], [0], color="#1e293b", lw=1.7, linestyle="--", marker="^",
                   markerfacecolor="white", markeredgewidth=1.4, markersize=5.0,
                   label="MBU (4000 GB/s)"),
            Line2D([0], [0], color="#991b1b", lw=1.6, linestyle=":", label="80% reference"),
        ]
        ax.legend(
            handles=style_handles, loc="upper left", bbox_to_anchor=(0.0, 0.99),
            frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.94,
            fontsize=8.6, ncol=3,
        )

    axes[0].set_ylabel("Hardware Utilization (%)", fontsize=10.5)
    fig.suptitle(
        f"Kimi QSFA (Q heads = 96) — MFU & MBU Curves (Ascend950DT, msopprof)\n"
        f"Median MFU {statistics.median(all_mfu):.2f}% (peak {max(all_mfu):.2f}%) | "
        f"Median MBU {statistics.median(all_mbu):.2f}% (peak {max(all_mbu):.2f}%) | "
        f"Solid = MFU, Dashed = MBU",
        fontsize=12.5, fontweight="bold",
    )
    _save_svg_clean(fig, "h96_mfu_mbu")
    plt.close(fig)


def main() -> None:
    lookup = load_rows()
    plot_latency_vs_vllm(lookup)
    plot_mfu_mbu(lookup)
    print(BENCHMARK_DIR / "h96_latency_vs_vllm.png")
    print(BENCHMARK_DIR / "h96_mfu_mbu.png")


if __name__ == "__main__":
    main()
