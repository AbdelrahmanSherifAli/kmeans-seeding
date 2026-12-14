#!/usr/bin/env python3
"""
Statistical analysis, Wilcoxon signed-rank tests, LaTeX table export,
and publication-quality figures (PDF + PNG) for LIPIcs paper.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def iqr(series: pd.Series) -> float:
    return float(series.quantile(0.75) - series.quantile(0.25))


def sig_stars(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def analyze_main(results_dir: Path, fig_dir: Path, tab_dir: Path) -> None:
    path = results_dir / "main_results.csv"
    if not path.exists():
        print("[SKIP] main_results.csv not found")
        return

    df = pd.read_csv(path)
    summary = (
        df.groupby(["dataset", "k", "algorithm"])
        .agg(
            med_sse=("final_sse", "median"),
            iqr_sse=("final_sse", iqr),
            med_seed_ms=("seeding_time_ms", "median"),
            med_lloyd_ms=("lloyd_time_ms", "median"),
            med_total_ms=("total_time_ms", "median"),
            iqr_total_ms=("total_time_ms", iqr),
            med_iters=("iterations", "median"),
            med_dist_evals=("total_dist_evals", "median"),
        )
        .reset_index()
    )
    summary.to_csv(tab_dir / "main_summary.csv", index=False)

    # Wilcoxon signed-rank tests paired by (dataset, k, seed) against kmeans++
    print("\n=== Wilcoxon Signed-Rank Tests (Paired vs. kmeans++) ===")
    kpp = df[df["algorithm"] == "kmeans++"].set_index(["dataset", "k", "seed"])
    stat_rows = []
    for algo in sorted(df["algorithm"].unique()):
        if algo == "kmeans++":
            continue
        other = df[df["algorithm"] == algo].set_index(["dataset", "k", "seed"])
        common = kpp.index.intersection(other.index)
        if len(common) < 5:
            continue
        sse_a = kpp.loc[common, "final_sse"].values
        sse_b = other.loc[common, "final_sse"].values
        t_a = kpp.loc[common, "total_time_ms"].values
        t_b = other.loc[common, "total_time_ms"].values

        p_sse = wilcoxon(sse_a, sse_b).pvalue if not np.allclose(sse_a, sse_b) else 1.0
        p_time = wilcoxon(t_a, t_b).pvalue if not np.allclose(t_a, t_b) else 1.0
        ratio_sse = float(np.median(sse_b / sse_a))
        ratio_time = float(np.median(t_b / t_a))

        stat_rows.append({
            "comparison": f"{algo} vs kmeans++",
            "n_pairs": len(common),
            "median_sse_ratio": ratio_sse,
            "wilcoxon_p_sse": p_sse,
            "sse_sig": sig_stars(p_sse),
            "median_time_ratio": ratio_time,
            "wilcoxon_p_time": p_time,
            "time_sig": sig_stars(p_time),
        })

    stat_df = pd.DataFrame(stat_rows)
    if not stat_df.empty:
        print(stat_df.to_string(index=False))
        stat_df.to_csv(tab_dir / "wilcoxon_tests.csv", index=False)

    # Export LaTeX table with best SSE and best Total Time bolded per (dataset, k)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Main comparison across benchmarks (median over repeated seeds; best SSE and total time per instance in \textbf{bold}).}",
        r"\label{tab:main-results}",
        r"\small",
        r"\begin{tabular}{lrlrrrr}",
        r"\toprule",
        r"Dataset & $k$ & Algorithm & Final SSE & Total (ms) & Seeding (ms) & Iters \\",
        r"\midrule",
    ]
    for (ds, k_val), grp in summary.groupby(["dataset", "k"]):
        best_sse = grp["med_sse"].min()
        best_time = grp["med_total_ms"].min()
        ds_esc = str(ds).replace("_", r"\_")
        for idx, row in grp.iterrows():
            algo_esc = str(row["algorithm"]).replace("_", r"\_")
            sse_str = f"{row['med_sse']:.3e}"
            if abs(row["med_sse"] - best_sse) <= 1e-12 * max(1.0, abs(best_sse)):
                sse_str = r"\textbf{" + sse_str + "}"
            t_str = f"{row['med_total_ms']:.2f}"
            if abs(row["med_total_ms"] - best_time) <= 1e-12:
                t_str = r"\textbf{" + t_str + "}"
            lines.append(
                f"{ds_esc} & {int(k_val)} & {algo_esc} & {sse_str} & {t_str} & "
                f"{row['med_seed_ms']:.2f} & {row['med_iters']:.1f} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (tab_dir / "main_table.tex").write_text("\n".join(lines), encoding="utf-8")

    # Stacked bar chart: Seeding vs Lloyd time for the largest k per dataset
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    core_algos = [
        a for a in summary["algorithm"].unique()
        if not a.startswith("mlpack_") and not a.startswith("sklearn_") and not a.startswith("multi_")
    ]
    sub = summary[summary["algorithm"].isin(core_algos)].copy()
    max_k = sub.groupby("dataset")["k"].transform("max")
    sub = sub[sub["k"] == max_k]
    datasets = sorted(sub["dataset"].unique())
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(core_algos))

    for idx, algo in enumerate(core_algos):
        s_times = []
        l_times = []
        for ds in datasets:
            row = sub[(sub["dataset"] == ds) & (sub["algorithm"] == algo)]
            s_times.append(float(row["med_seed_ms"].iloc[0]) if not row.empty else 0.0)
            l_times.append(float(row["med_lloyd_ms"].iloc[0]) if not row.empty else 0.0)
        offset = x + (idx - len(core_algos) / 2 + 0.5) * width
        ax.bar(offset, s_times, width, label=f"{algo} (seed)", alpha=0.95)
        ax.bar(offset, l_times, width, bottom=s_times, alpha=0.45, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.set_ylabel("Median Runtime (ms)")
    ax.set_title("Seeding Time (solid) vs. Lloyd's Time (hatched)")
    ax.legend(ncol=2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.savefig(fig_dir / "time_breakdown.png")
    fig.savefig(fig_dir / "time_breakdown.pdf")
    plt.close(fig)


def analyze_scaling(results_dir: Path, fig_dir: Path) -> None:
    path = results_dir / "scaling_results.csv"
    if not path.exists():
        print("[SKIP] scaling_results.csv not found")
        return

    df = pd.read_csv(path)
    for sweep, x_col, xlabel, fname in [
        ("scale_n", "n", "Number of Points (n)", "scaling_n_loglog"),
        ("scale_k", "k", "Number of Clusters (k)", "scaling_k_loglog"),
    ]:
        sub = df[df["sweep"] == sweep]
        if sub.empty:
            continue
        grp = sub.groupby(["algorithm", x_col])["seeding_time_ms"].median().reset_index()
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for algo, g in grp.groupby("algorithm"):
            g = g.sort_values(x_col)
            ax.loglog(g[x_col], g["seeding_time_ms"].clip(lower=1e-4), marker="o", label=algo)

        # Reference O(n) or O(k) linear slope line
        xs = np.sort(grp[x_col].unique())
        kpp_g = grp[grp["algorithm"] == "kmeans++"].sort_values(x_col)
        if not kpp_g.empty:
            y0 = float(kpp_g["seeding_time_ms"].iloc[0])
            x0 = float(kpp_g[x_col].iloc[0])
            ref_y = y0 * (xs / x0)
            ax.loglog(xs, ref_y, "k--", alpha=0.6, label=f"Theoretical O({x_col}) slope")

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Median Seeding Time (ms)")
        ax.set_title(f"Seeding Runtime Scaling vs. {x_col} (Log-Log)")
        ax.legend()
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        fig.savefig(fig_dir / f"{fname}.png")
        fig.savefig(fig_dir / f"{fname}.pdf")
        plt.close(fig)


def analyze_ablations(results_dir: Path, fig_dir: Path) -> None:
    path = results_dir / "ablation_results.csv"
    if not path.exists():
        print("[SKIP] ablation_results.csv not found")
        return

    df = pd.read_csv(path)
    ts = df[df["ablation"] == "thread_scaling"]
    if not ts.empty:
        grp = ts.groupby(["algorithm", "threads"])["seeding_time_ms"].median().reset_index()
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        for algo, g in grp.groupby("algorithm"):
            g = g.sort_values("threads")
            t1 = float(g[g["threads"] == 1]["seeding_time_ms"].iloc[0])
            speedup = t1 / g["seeding_time_ms"]
            ax.plot(g["threads"], speedup, marker="s", label=algo)
        max_t = int(grp["threads"].max())
        ax.plot([1, max_t], [1, max_t], "k--", alpha=0.5, label="Ideal linear speedup")
        ax.set_xlabel("OpenMP Threads")
        ax.set_ylabel("Seeding Speedup (vs. 1 thread)")
        ax.set_title("Multicore Scaling of Seeding (OpenMP)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.savefig(fig_dir / "ablation_threads.png")
        fig.savefig(fig_dir / "ablation_threads.pdf")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    fig_dir = args.results_dir / "figures"
    tab_dir = args.results_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    analyze_main(args.results_dir, fig_dir, tab_dir)
    analyze_scaling(args.results_dir, fig_dir)
    analyze_ablations(args.results_dir, fig_dir)
    print(f"\n[OK] Figures saved in {fig_dir} and tables saved in {tab_dir}")


if __name__ == "__main__":
    main()
