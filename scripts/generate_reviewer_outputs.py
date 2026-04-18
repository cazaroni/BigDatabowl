#!/usr/bin/env python3
"""Generate reviewer-requested figures and tables for Springer submission."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.metrics import adjusted_rand_score

matplotlib.use("Agg")


@dataclass
class Paths:
    workspace_root: Path
    project_root: Path
    figures_dir: Path
    tables_dir: Path
    figure_log: Path
    baseline_metrics_parquet: Path
    supervised_metrics_parquet: Path
    optimized_metrics_parquet: Path
    supplementary_csv: Path
    umap_csv: Path


def resolve_paths() -> Paths:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    workspace_root = project_root.parent
    outputs_dir = project_root / "outputs"
    figures_dir = outputs_dir / "figures"
    tables_dir = outputs_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    return Paths(
        workspace_root=workspace_root,
        project_root=project_root,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        figure_log=outputs_dir / "figure_log.md",
        baseline_metrics_parquet=workspace_root / "metrics_playlevel_baseline.parquet",
        supervised_metrics_parquet=project_root / "metrics_playlevel_supervised.parquet",
        optimized_metrics_parquet=project_root / "metrics_playlevel_optimized.parquet",
        supplementary_csv=project_root / "supplementary_data.csv",
        umap_csv=project_root / "paper_outputs" / "representation_validation" / "umap_embeddings.csv",
    )


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", palette="colorblind")
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "font.size": 9,
            "axes.titlesize": 11,
        }
    )


def normalize_supp_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "gameId": "game_id",
        "playId": "play_id",
        "defensiveTeam": "defensive_team",
        "passResult": "pass_result",
        "expectedPointsAdded": "expected_points_added",
        "yardsToGo": "yards_to_go",
    }
    return df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})


def to_coverage_family(raw_val: object) -> str:
    if pd.isna(raw_val):
        return "Unknown"
    txt = str(raw_val).upper()
    if "ZONE" in txt:
        return "Zone"
    if "MAN" in txt:
        return "Man"
    return "Unknown"


def assign_quadrant(dci: float, dis: float, dci_med: float, dis_med: float) -> str:
    if dci >= dci_med and dis >= dis_med:
        return "Tight & Disciplined"
    if dci >= dci_med and dis < dis_med:
        return "Tight & Fragile"
    if dci < dci_med and dis >= dis_med:
        return "Loose & Disciplined"
    return "Loose & Fragile"


def resolve_metric_source(paths: Paths) -> Tuple[str, Path, str, str]:
    req = os.getenv("METRICS_SOURCE", "auto").strip().lower()
    source_map = {
        "baseline": (paths.baseline_metrics_parquet, "dci_base", "dis_base"),
        "supervised": (paths.supervised_metrics_parquet, "dci_supervised", "dis_final"),
        "optimized": (paths.optimized_metrics_parquet, "dci_opt", "dis_opt"),
    }

    if req in source_map:
        p, dci_col, dis_col = source_map[req]
        if not p.exists():
            raise FileNotFoundError(f"Requested METRICS_SOURCE='{req}', but file not found: {p}")
        return req, p, dci_col, dis_col

    # auto mode: prefer supervised (paper-aligned), then baseline, then optimized.
    auto_priority = ["supervised", "baseline", "optimized"]
    for name in auto_priority:
        p, dci_col, dis_col = source_map[name]
        if p.exists():
            return name, p, dci_col, dis_col

    raise FileNotFoundError(
        "No candidate metric artifact found. Expected one of:\n"
        f"- {paths.supervised_metrics_parquet}\n"
        f"- {paths.baseline_metrics_parquet}\n"
        f"- {paths.optimized_metrics_parquet}"
    )


def load_analysis_frame(paths: Paths) -> Tuple[pd.DataFrame, str, Path]:
    metric_source, metric_path, dci_col, dis_col = resolve_metric_source(paths)

    if not paths.supplementary_csv.exists():
        raise FileNotFoundError(f"Missing supplementary file: {paths.supplementary_csv}")
    if not paths.umap_csv.exists():
        raise FileNotFoundError(
            f"Missing precomputed UMAP coordinates: {paths.umap_csv}. "
            "Run scripts/generate_representation_validation_outputs.py to regenerate."
        )

    metrics = pd.read_parquet(metric_path)
    required_cols = {"game_id", "play_id", dci_col, dis_col, "cluster_id"}
    missing_cols = sorted(c for c in required_cols if c not in metrics.columns)
    if missing_cols:
        raise KeyError(
            f"Metric source '{metric_source}' missing required columns {missing_cols} in {metric_path}"
        )
    metrics = metrics[["game_id", "play_id", "cluster_id", dci_col, dis_col]].copy()
    metrics = metrics.rename(columns={dci_col: "dci_base", dis_col: "dis_base"})
    supp = normalize_supp_columns(pd.read_csv(paths.supplementary_csv, low_memory=False))
    umap_df = pd.read_csv(paths.umap_csv)

    keep_cols = [
        "game_id",
        "play_id",
        "defensive_team",
        "team_coverage_man_zone",
        "team_coverage_type",
        "down",
        "yards_to_go",
        "expected_points_added",
        "yards_gained",
        "pass_result",
        "pass_length",
    ]
    keep_cols = [c for c in keep_cols if c in supp.columns]
    supp = supp[keep_cols].drop_duplicates(subset=["game_id", "play_id"])
    supp = supp.rename(columns={"expected_points_added": "epa", "pass_length": "air_yards"})

    umap_cols = [c for c in ["game_id", "play_id", "umap_x", "umap_y"] if c in umap_df.columns]
    umap_df = umap_df[umap_cols].drop_duplicates(subset=["game_id", "play_id"])

    df = metrics.merge(supp, on=["game_id", "play_id"], how="left")
    df = df.merge(umap_df, on=["game_id", "play_id"], how="left")

    df["coverage_family"] = df["team_coverage_man_zone"].apply(to_coverage_family)
    df["completion_indicator"] = (df["pass_result"] == "C").astype(int)
    df["pass_outcome_group"] = df["pass_result"].map(
        {"C": "Completions", "I": "Incompletions", "IN": "Interceptions"}
    )
    return df, metric_source, metric_path


def save_figure(fig: plt.Figure, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_team_profile(df: pd.DataFrame, dci_med: float, dis_med: float) -> pd.DataFrame:
    team_df = (
        df.dropna(subset=["defensive_team"])
        .groupby("defensive_team", as_index=False)
        .agg(
            mean_dci=("dci_base", "mean"),
            mean_dis=("dis_base", "mean"),
            plays=("play_id", "count"),
        )
    )
    team_df["quadrant"] = team_df.apply(
        lambda r: assign_quadrant(float(r["mean_dci"]), float(r["mean_dis"]), dci_med, dis_med), axis=1
    )
    return team_df.sort_values("defensive_team").reset_index(drop=True)


def make_figure_a(df: pd.DataFrame, team_df: pd.DataFrame, paths: Paths, dci_med: float, dis_med: float) -> Path:
    out_path = paths.figures_dir / "figure_a_dci_dis_quadrant_scatter.png"
    palette = {"Zone": "#0173B2", "Man": "#DE8F05", "Unknown": "#949494"}

    fig, ax = plt.subplots(figsize=(10.5, 8.0))
    for family, sub in df.groupby("coverage_family"):
        ax.scatter(
            sub["dci_base"],
            sub["dis_base"],
            s=8,
            alpha=0.3,
            label=family,
            color=palette.get(family, "#949494"),
            linewidths=0,
            rasterized=True,
        )

    ax.scatter(
        team_df["mean_dci"],
        team_df["mean_dis"],
        s=95,
        c="black",
        marker="D",
        edgecolors="white",
        linewidths=0.6,
        alpha=0.95,
        label="Team mean",
        zorder=5,
    )

    for row in team_df.itertuples(index=False):
        ax.text(row.mean_dci + 0.0018, row.mean_dis + 0.0018, row.defensive_team, fontsize=7, color="black", zorder=6)

    ax.axvline(dci_med, color="gray", linestyle="--", linewidth=1.1)
    ax.axhline(dis_med, color="gray", linestyle="--", linewidth=1.1)

    xmin, xmax = float(df["dci_base"].min()), float(df["dci_base"].max())
    ymin, ymax = float(df["dis_base"].min()), float(df["dis_base"].max())
    ax.set_xlim(xmin - 0.01, xmax + 0.01)
    ax.set_ylim(ymin - 0.01, ymax + 0.01)

    left_x = (xmin + dci_med) / 2.0
    right_x = (dci_med + xmax) / 2.0
    low_y = (ymin + dis_med) / 2.0
    high_y = (dis_med + ymax) / 2.0

    labels = [
        (right_x, high_y, "Tight & Disciplined"),
        (right_x, low_y, "Tight & Fragile"),
        (left_x, high_y, "Loose & Disciplined"),
        (left_x, low_y, "Loose & Fragile"),
    ]
    for lx, ly, txt in labels:
        ax.text(
            lx,
            ly,
            txt,
            ha="center",
            va="center",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "gray", "alpha": 0.88},
        )

    ax.set_xlabel("DCI Score (0-1)")
    ax.set_ylabel("DIS Score (0-1)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True)
    save_figure(fig, out_path)
    return out_path


def make_figure_b(df: pd.DataFrame, paths: Paths) -> Path:
    out_path = paths.figures_dir / "figure_b_epa_distribution_by_dci_quartile.png"

    sub = df.dropna(subset=["dci_base", "epa"]).copy()
    if sub.empty:
        fig, ax = plt.subplots(figsize=(9.5, 6.5))
        ax.text(0.5, 0.5, "No valid DCI/EPA rows available", ha="center", va="center")
        ax.set_axis_off()
        save_figure(fig, out_path)
        return out_path

    quartiles = pd.qcut(sub["dci_base"], 4, duplicates="drop")
    n_bins = len(quartiles.cat.categories)
    quartile_order = [f"Q{i}" for i in range(1, n_bins + 1)]
    sub["dci_quartile"] = quartiles.cat.rename_categories(quartile_order)
    palette = sns.color_palette("colorblind", max(1, n_bins))

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    sns.violinplot(
        data=sub,
        x="dci_quartile",
        y="epa",
        hue="dci_quartile",
        order=quartile_order,
        palette=palette,
        dodge=False,
        cut=0,
        inner=None,
        linewidth=1.0,
        ax=ax,
    )
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    sns.boxplot(
        data=sub,
        x="dci_quartile",
        y="epa",
        order=quartile_order,
        width=0.18,
        showcaps=True,
        boxprops={"facecolor": "white", "alpha": 0.9, "zorder": 3},
        whiskerprops={"linewidth": 1.0},
        medianprops={"color": "black", "linewidth": 1.2},
        fliersize=1.5,
        ax=ax,
    )
    ax.axhline(2.0, color="gray", linestyle="--", linewidth=1.0)

    for x_pos, q in enumerate(quartile_order):
        qvals = sub.loc[sub["dci_quartile"] == q, "epa"]
        if qvals.empty:
            continue
        mean_epa = float(qvals.mean())
        explosive_pct = float((qvals > 2.0).mean() * 100.0)
        y_pos = float(qvals.quantile(0.97))
        ax.text(
            x_pos,
            y_pos + 0.1,
            f"mean={mean_epa:.2f}\nEPA>2: {explosive_pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "gray", "alpha": 0.86},
        )

    ax.set_xlabel("DCI Quartile (Q1 low to Q4 high)")
    ax.set_ylabel("EPA (expected points added)")
    save_figure(fig, out_path)
    return out_path


def make_figure_c(df: pd.DataFrame, paths: Paths) -> Path:
    out_path = paths.figures_dir / "figure_c_umap_colored_by_dci_dis.png"
    sub = df.dropna(subset=["umap_x", "umap_y", "dci_base", "dis_base"]).copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2), sharex=True, sharey=True)

    sc1 = axes[0].scatter(
        sub["umap_x"],
        sub["umap_y"],
        c=sub["dci_base"],
        cmap="viridis",
        s=7,
        alpha=0.8,
        linewidths=0,
        rasterized=True,
    )
    axes[0].set_xlabel("UMAP 1 (a.u.)")
    axes[0].set_ylabel("UMAP 2 (a.u.)")
    cbar1 = fig.colorbar(sc1, ax=axes[0], fraction=0.046, pad=0.04)
    cbar1.set_label("DCI Score (0-1)", fontsize=11)
    cbar1.ax.tick_params(labelsize=9)

    sc2 = axes[1].scatter(
        sub["umap_x"],
        sub["umap_y"],
        c=sub["dis_base"],
        cmap="viridis",
        s=7,
        alpha=0.8,
        linewidths=0,
        rasterized=True,
    )
    axes[1].set_xlabel("UMAP 1 (a.u.)")
    axes[1].set_ylabel("UMAP 2 (a.u.)")
    cbar2 = fig.colorbar(sc2, ax=axes[1], fraction=0.046, pad=0.04)
    cbar2.set_label("DIS Score (0-1)", fontsize=11)
    cbar2.ax.tick_params(labelsize=9)

    for ax in axes:
        ax.grid(alpha=0.15)

    save_figure(fig, out_path)
    return out_path


def make_figure_d(team_df: pd.DataFrame, paths: Paths, dci_med: float, dis_med: float) -> Path:
    out_path = paths.figures_dir / "figure_d_team_level_quadrant_profile.png"
    quad_colors = {
        "Tight & Disciplined": "#0173B2",
        "Tight & Fragile": "#D55E00",
        "Loose & Disciplined": "#029E73",
        "Loose & Fragile": "#CC78BC",
    }

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    for quad, sub in team_df.groupby("quadrant"):
        ax.scatter(
            sub["mean_dci"],
            sub["mean_dis"],
            s=110,
            label=quad,
            color=quad_colors.get(quad, "#949494"),
            edgecolors="black",
            linewidths=0.5,
            alpha=0.93,
        )
        for row in sub.itertuples(index=False):
            ax.text(row.mean_dci + 0.0015, row.mean_dis + 0.0015, row.defensive_team, fontsize=8)

    ax.axvline(dci_med, color="gray", linestyle="--", linewidth=1.0)
    ax.axhline(dis_med, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Team Mean DCI (0-1)")
    ax.set_ylabel("Team Mean DIS (0-1)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True)
    save_figure(fig, out_path)
    return out_path


def summarize_distribution_text(values: pd.Series) -> str:
    return (
        f"mean={values.mean():.3f}\n"
        f"sd={values.std(ddof=1):.3f}\n"
        f"min={values.min():.3f}\n"
        f"max={values.max():.3f}"
    )


def make_figure_e(df: pd.DataFrame, paths: Paths) -> Tuple[Path, float, float]:
    out_path = paths.figures_dir / "figure_e_dci_dis_marginal_distributions.png"
    sub = df.dropna(subset=["dci_base", "dis_base"]).copy()

    dci_skew = float(stats.skew(sub["dci_base"], bias=False, nan_policy="omit"))
    dis_skew = float(stats.skew(sub["dis_base"], bias=False, nan_policy="omit"))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))
    palette = sns.color_palette("colorblind", 2)

    sns.histplot(sub["dci_base"], bins=40, kde=True, ax=axes[0], color=palette[0], alpha=0.68, edgecolor=None)
    axes[0].set_xlabel("DCI Score (0-1)")
    axes[0].set_ylabel("Play Count")
    axes[0].text(
        0.03,
        0.97,
        summarize_distribution_text(sub["dci_base"]),
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "gray", "alpha": 0.9},
    )

    sns.histplot(sub["dis_base"], bins=40, kde=True, ax=axes[1], color=palette[1], alpha=0.68, edgecolor=None)
    axes[1].set_xlabel("DIS Score (0-1)")
    axes[1].set_ylabel("Play Count")
    axes[1].text(
        0.03,
        0.97,
        summarize_distribution_text(sub["dis_base"]),
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "gray", "alpha": 0.9},
    )

    save_figure(fig, out_path)
    return out_path, dci_skew, dis_skew


def export_table(df: pd.DataFrame, out_stem: str, paths: Paths) -> Tuple[Path, Path]:
    csv_path = paths.tables_dir / f"{out_stem}.csv"
    tex_path = paths.tables_dir / f"{out_stem}.tex"

    df.to_csv(csv_path, index=False)
    tex = dataframe_to_booktabs(df)
    tex_path.write_text(tex, encoding="utf-8")
    return csv_path, tex_path


def latex_escape(text: object) -> str:
    raw = str(text)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = raw
    for old, new in repl.items():
        out = out.replace(old, new)
    return out


def format_cell(val: object) -> str:
    if pd.isna(val):
        return ""
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.4f}"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return latex_escape(val)


def dataframe_to_booktabs(df: pd.DataFrame) -> str:
    headers = [latex_escape(c) for c in df.columns]
    align = "l" * max(1, len(headers))
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    lines.append(" & ".join(headers) + r" \\")
    lines.append("\\midrule")
    for row in df.itertuples(index=False):
        vals = [format_cell(v) for v in row]
        lines.append(" & ".join(vals) + r" \\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def safe_mode(values: pd.Series) -> str:
    clean = values.dropna().astype(str)
    if clean.empty:
        return "Unknown"
    return clean.mode().iloc[0]


def make_table_a(df: pd.DataFrame, paths: Paths) -> Tuple[Path, Path]:
    total_n = len(df)
    grouped = df.groupby("cluster_id")
    table = pd.DataFrame(
        {
            "Archetype Cluster": grouped.size().index.astype(int),
            "N Plays": grouped.size().values,
            "Dominant Coverage Type": grouped["team_coverage_type"].apply(safe_mode).values,
            "% Zone": grouped["coverage_family"].apply(lambda s: 100.0 * (s == "Zone").mean()).values,
            "% Man": grouped["coverage_family"].apply(lambda s: 100.0 * (s == "Man").mean()).values,
            "Mean DCI": grouped["dci_base"].mean().values,
            "Mean DIS": grouped["dis_base"].mean().values,
            "Mean EPA": grouped["epa"].mean().values,
        }
    )
    table["% Plays"] = 100.0 * table["N Plays"] / float(total_n)
    table = table[
        [
            "Archetype Cluster",
            "N Plays",
            "% Plays",
            "Dominant Coverage Type",
            "% Zone",
            "% Man",
            "Mean DCI",
            "Mean DIS",
            "Mean EPA",
        ]
    ]
    table = table.sort_values("Mean DCI", ascending=False).reset_index(drop=True)
    return export_table(table, "table_a_archetype_characterization", paths)


def make_table_b(df: pd.DataFrame, paths: Paths) -> Tuple[Tuple[Path, Path], Tuple[Path, Path], float, float]:
    sub = df.dropna(subset=["cluster_id", "team_coverage_type"]).copy()
    sub["cluster_id"] = sub["cluster_id"].astype(int)

    counts = pd.crosstab(sub["cluster_id"], sub["team_coverage_type"]).sort_index()
    conf_norm = counts.div(counts.sum(axis=1), axis=0)
    conf_table = conf_norm.reset_index().rename(columns={"cluster_id": "Archetype Cluster"})

    purity = float(counts.max(axis=1).sum() / counts.to_numpy().sum())
    overall_ari = float(adjusted_rand_score(sub["team_coverage_type"], sub["cluster_id"]))

    labels = sorted(sub["team_coverage_type"].astype(str).unique())
    one_vs_rest_ari = []
    for lbl in labels:
        binary_true = (sub["team_coverage_type"].astype(str) == lbl).astype(int)
        ari_lbl = adjusted_rand_score(binary_true, sub["cluster_id"])
        one_vs_rest_ari.append(float(ari_lbl))
    macro_ari = float(np.mean(one_vs_rest_ari)) if one_vs_rest_ari else float("nan")

    metrics_table = pd.DataFrame(
        {
            "Metric": [
                "Overall Cluster Purity",
                "Macro-Averaged ARI (coverage one-vs-rest)",
                "Overall ARI (coverage type vs cluster_id)",
                "N Plays",
                "N Coverage Labels",
            ],
            "Value": [purity, macro_ari, overall_ari, float(len(sub)), float(sub["team_coverage_type"].nunique())],
        }
    )

    cm_paths = export_table(conf_table, "table_b_coverage_label_recovery_confusion", paths)
    metrics_paths = export_table(metrics_table, "table_b_coverage_label_recovery_metrics", paths)
    return cm_paths, metrics_paths, purity, macro_ari


def safe_corr(x: pd.Series, y: pd.Series, method: str) -> Tuple[float, float]:
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 3:
        return float("nan"), float("nan")
    x0 = valid.iloc[:, 0]
    y0 = valid.iloc[:, 1]
    if x0.nunique() < 2 or y0.nunique() < 2:
        return float("nan"), float("nan")

    if method == "pearson":
        r, p = stats.pearsonr(x0, y0)
        return float(r), float(p)
    rho, p = stats.spearmanr(x0, y0, nan_policy="omit")
    return float(rho), float(p)


def make_table_c(df: pd.DataFrame, paths: Paths) -> Tuple[Path, Path]:
    outcome_map = {
        "EPA": "epa",
        "Yards Gained": "yards_gained",
        "Completion Indicator": "completion_indicator",
        "Air Yards": "air_yards",
    }
    metric_map = {"DCI": "dci_base", "DIS": "dis_base"}
    subset_map = {"Completions": "C", "Incompletions": "I", "Interceptions": "IN"}

    rows: List[Dict[str, object]] = []
    for subset_name, code in subset_map.items():
        sub = df[df["pass_result"] == code].copy()
        for metric_name, metric_col in metric_map.items():
            for outcome_name, outcome_col in outcome_map.items():
                pair = sub[[metric_col, outcome_col]].dropna()
                pearson_r, pearson_p = safe_corr(pair[metric_col], pair[outcome_col], "pearson")
                spearman_r, spearman_p = safe_corr(pair[metric_col], pair[outcome_col], "spearman")
                rows.append(
                    {
                        "Subset": subset_name,
                        "Metric": metric_name,
                        "Outcome Variable": outcome_name,
                        "N": int(len(pair)),
                        "Pearson r": pearson_r,
                        "Pearson p": pearson_p,
                        "Spearman rho": spearman_r,
                        "Spearman p": spearman_p,
                    }
                )
    table = pd.DataFrame(rows)
    return export_table(table, "table_c_metric_correlations_by_outcome_and_result", paths)


def make_table_d(df: pd.DataFrame, paths: Paths) -> Tuple[Path, Path]:
    sub = df.dropna(subset=["down", "dci_base", "dis_base", "epa"]).copy()
    sub["down"] = pd.to_numeric(sub["down"], errors="coerce")
    sub = sub[sub["down"].isin([1, 2, 3, 4])]
    table = (
        sub.groupby("down", as_index=False)
        .agg(
            **{
                "N Plays": ("play_id", "count"),
                "Mean DCI": ("dci_base", "mean"),
                "Mean DIS": ("dis_base", "mean"),
                "Mean EPA": ("epa", "mean"),
            }
        )
        .sort_values("down")
        .rename(columns={"down": "Down"})
    )
    table["Down"] = table["Down"].astype(int)
    return export_table(table, "table_d_dci_dis_breakdown_by_down", paths)


def write_figure_log(
    paths: Paths,
    metric_source: str,
    metric_path: Path,
    generated_figures: Iterable[Path],
    generated_tables: Iterable[Path],
    dci_med: float,
    dis_med: float,
    purity: float,
    macro_ari: float,
    dci_skew: float,
    dis_skew: float,
    dci_mean: float,
    dci_sd: float,
    dis_mean: float,
    dis_sd: float,
    dci_dis_corr: float,
) -> None:
    dci_shape = "approximately symmetric" if abs(dci_skew) < 0.35 else "skewed"
    if dis_skew > 0.35:
        dis_shape = "right-skewed"
    elif dis_skew < -0.35:
        dis_shape = "left-skewed"
    else:
        dis_shape = "approximately symmetric"

    lines = [
        "# Figure and Table Generation Log",
        "",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Data Sources",
        f"- Play-level metrics source: `{metric_source}`",
        f"- Play-level metrics file: `{metric_path}`",
        f"- Supplementary metadata: `{paths.supplementary_csv}`",
        f"- Precomputed 2D UMAP coordinates (reused, no refit): `{paths.umap_csv}`",
        "",
        "## Generated Figures",
    ]
    for p in generated_figures:
        lines.append(f"- `{p}`")

    lines.extend(["", "## Generated Tables"])
    for p in generated_tables:
        lines.append(f"- `{p}`")

    lines.extend(
        [
            "",
            "## Key Parameters and Notes",
            "- Output style: 300 DPI, tight layout, no titles, colorblind-safe palette, axis label font 11pt, tick labels 9pt.",
            f"- Metric source selection: `METRICS_SOURCE={os.getenv('METRICS_SOURCE', 'auto')}` resolved to `{metric_source}`.",
            f"- Figure A medians: DCI median={dci_med:.6f}, DIS median={dis_med:.6f}.",
            f"- Global score summary: DCI mean={dci_mean:.6f}, DCI SD={dci_sd:.6f}, DIS mean={dis_mean:.6f}, DIS SD={dis_sd:.6f}.",
            f"- Figure A raw Pearson correlation (DCI vs DIS): r={dci_dis_corr:.6f}.",
            "- Coverage family mapping: `team_coverage_man_zone` values containing `ZONE` -> Zone, containing `MAN` -> Man, else Unknown.",
            "- Team quadrants (Figures A and D) are assigned using play-level median thresholds from Figure A.",
            "- Table A sorted by mean DCI descending as requested.",
            "- Table B confusion matrix is row-normalized by archetype cluster.",
            f"- Table B overall cluster purity={purity:.6f}.",
            f"- Table B macro-averaged ARI={macro_ari:.6f}, defined as mean one-vs-rest ARI across coverage labels against cluster assignments.",
            "- Table C EPA source: `expected_points_added` from supplementary data.",
            "- Table C air yards proxy: `pass_length` from supplementary data (used as air-yards field).",
            "- Table C completion-indicator correlations in stratified subsets are undefined when the indicator is constant within each subset; these cells are NaN by design.",
            f"- Figure E skewness check: DCI skew={dci_skew:.6f} ({dci_shape}), DIS skew={dis_skew:.6f} ({dis_shape}).",
        ]
    )

    paths.figure_log.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    paths = resolve_paths()
    set_plot_style()
    df, metric_source, metric_path = load_analysis_frame(paths)

    valid = df.dropna(subset=["dci_base", "dis_base"]).copy()
    dci_med = float(valid["dci_base"].median())
    dis_med = float(valid["dis_base"].median())
    dci_mean = float(valid["dci_base"].mean())
    dci_sd = float(valid["dci_base"].std(ddof=1))
    dis_mean = float(valid["dis_base"].mean())
    dis_sd = float(valid["dis_base"].std(ddof=1))
    dci_dis_corr = float(valid["dci_base"].corr(valid["dis_base"], method="pearson"))
    team_df = compute_team_profile(valid, dci_med=dci_med, dis_med=dis_med)

    fig_a = make_figure_a(valid, team_df, paths, dci_med=dci_med, dis_med=dis_med)
    fig_b = make_figure_b(df, paths)
    fig_c = make_figure_c(df, paths)
    fig_d = make_figure_d(team_df, paths, dci_med=dci_med, dis_med=dis_med)
    fig_e, dci_skew, dis_skew = make_figure_e(df, paths)

    table_a_csv, table_a_tex = make_table_a(df, paths)
    (table_b_cm_csv, table_b_cm_tex), (table_b_metrics_csv, table_b_metrics_tex), purity, macro_ari = make_table_b(df, paths)
    table_c_csv, table_c_tex = make_table_c(df, paths)
    table_d_csv, table_d_tex = make_table_d(df, paths)

    generated_figures = [fig_a, fig_b, fig_c, fig_d, fig_e]
    generated_tables = [
        table_a_csv,
        table_a_tex,
        table_b_cm_csv,
        table_b_cm_tex,
        table_b_metrics_csv,
        table_b_metrics_tex,
        table_c_csv,
        table_c_tex,
        table_d_csv,
        table_d_tex,
    ]
    write_figure_log(
        paths=paths,
        metric_source=metric_source,
        metric_path=metric_path,
        generated_figures=generated_figures,
        generated_tables=generated_tables,
        dci_med=dci_med,
        dis_med=dis_med,
        purity=purity,
        macro_ari=macro_ari,
        dci_skew=dci_skew,
        dis_skew=dis_skew,
        dci_mean=dci_mean,
        dci_sd=dci_sd,
        dis_mean=dis_mean,
        dis_sd=dis_sd,
        dci_dis_corr=dci_dis_corr,
    )

    print("Generated reviewer outputs:")
    for p in generated_figures:
        print(f"- {p}")
    for p in generated_tables:
        print(f"- {p}")
    print(f"- {paths.figure_log}")


if __name__ == "__main__":
    main()
