#!/usr/bin/env python3
"""Generate statistical outputs requested for paper submission.

This script treats metrics_playlevel_baseline.parquet as the only source of
DCI/DIS values (dci_base/dis_base).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Paths:
    project_root: Path
    workspace_root: Path
    paper_outputs: Path
    bootstrap_samples: Path
    bootstrap_ci: Path
    baseline_metrics: Path
    supplementary: Path
    case_console_table: Path


def resolve_paths() -> Paths:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    workspace_root = project_root.parent
    paper_outputs = project_root / "paper_outputs"
    paper_outputs.mkdir(parents=True, exist_ok=True)

    return Paths(
        project_root=project_root,
        workspace_root=workspace_root,
        paper_outputs=paper_outputs,
        bootstrap_samples=paper_outputs / "model_comparison_bootstrap_samples.csv",
        bootstrap_ci=paper_outputs / "model_comparison_bootstrap_ci.csv",
        baseline_metrics=workspace_root / "metrics_playlevel_baseline.parquet",
        supplementary=project_root / "supplementary_data.csv",
        case_console_table=paper_outputs / "case_study_console_table.csv",
    )


def rank_biserial_correlation(diff: pd.Series) -> float:
    """Rank-biserial correlation for paired signed-rank differences."""
    d = pd.Series(diff).dropna()
    d = d[d != 0]
    if d.empty:
        return 0.0

    ranks = stats.rankdata(np.abs(d.values), method="average")
    w_plus = float(np.sum(ranks[d.values > 0]))
    w_minus = float(np.sum(ranks[d.values < 0]))
    denom = w_plus + w_minus
    if denom == 0:
        return 0.0
    return (w_plus - w_minus) / denom


def compute_wilcoxon(paths: Paths) -> pd.DataFrame:
    if not paths.bootstrap_samples.exists():
        raise FileNotFoundError(
            f"Expected bootstrap samples at {paths.bootstrap_samples}, but file was not found."
        )

    boot = pd.read_csv(paths.bootstrap_samples)
    a_cols = {c[:-2]: c for c in boot.columns if c.endswith("_a")}
    b_cols = {c[:-2]: c for c in boot.columns if c.endswith("_b")}
    metrics = sorted(set(a_cols).intersection(b_cols))

    rows: List[Dict[str, object]] = []
    for metric in metrics:
        col_a = a_cols[metric]
        col_b = b_cols[metric]
        pair = boot[[col_a, col_b]].dropna().copy()

        # SSL vs baseline: b (SSL) minus a (baseline)
        diffs = pair[col_b] - pair[col_a]
        nonzero = diffs[diffs != 0]

        if nonzero.empty:
            w_stat = 0.0
            p_val = 1.0
            effect = 0.0
        else:
            test = stats.wilcoxon(
                pair[col_b],
                pair[col_a],
                alternative="two-sided",
                zero_method="wilcox",
                method="auto",
            )
            w_stat = float(test.statistic)
            p_val = float(test.pvalue)
            effect = float(rank_biserial_correlation(diffs))

        rows.append(
            {
                "metric": metric,
                "comparison_a_label": "baseline",
                "comparison_b_label": "ssl",
                "delta_direction": "ssl_minus_baseline",
                "w_statistic": w_stat,
                "p_value": p_val,
                "effect_size": effect,
                "significant": bool(p_val < 0.05),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(paths.paper_outputs / "wilcoxon_results.csv", index=False)
    return out_df


def normalize_supp(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "gameId": "game_id",
        "playId": "play_id",
        "defensiveTeam": "defensive_team",
    }
    return df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})


def load_play_level(paths: Paths) -> pd.DataFrame:
    base = pd.read_parquet(paths.baseline_metrics)[["game_id", "play_id", "frame_id", "dci_base", "dis_base"]]
    supp = normalize_supp(pd.read_csv(paths.supplementary, low_memory=False))
    supp_cols = [
        c
        for c in [
            "game_id",
            "play_id",
            "defensive_team",
            "pass_result",
            "yards_to_go",
            "down",
        ]
        if c in supp.columns
    ]
    merged = base.merge(supp[supp_cols], on=["game_id", "play_id"], how="left")
    return merged


def select_case_study_plays(play_df: pd.DataFrame, paths: Paths) -> Tuple[List[Tuple[int, int]], List[str]]:
    notes: List[str] = []

    expected_files = [
        "ravens_play_1531_data.csv",
        "vikings_play_79_data.csv",
        "seahawks_play_101_data.csv",
        "/lustre/proyectos/p037/datasets/processed/plays_processed.parquet",
    ]

    for expected in expected_files:
        if expected.startswith("/"):
            notes.append(f"Expected source not available locally: {expected}")
        else:
            notes.append(f"Expected source not found in repository: {expected}")

    selected: List[Tuple[int, int]] = []

    # Explicitly requested in the run instructions.
    explicit_known = (2023111911, 3785)
    # Explicitly referenced in animation/docs.
    explicit_ravens = (2023122502, 1531)

    # Infer one representative SEA play from case-study team means.
    selected.append(explicit_known)
    notes.append(
        f"Added fixed case-study play: game_id={explicit_known[0]}, play_id={explicit_known[1]} (Known reference play from run request.)"
    )

    selected.append(explicit_ravens)
    notes.append(
        f"Added fixed case-study play: game_id={explicit_ravens[0]}, play_id={explicit_ravens[1]} (Ravens case play referenced in animation pipeline/docs.)"
    )

    if paths.case_console_table.exists():
        case_tbl = pd.read_csv(paths.case_console_table)
        team_rows = case_tbl[case_tbl.get("case_type", "") == "team"]
        team_code = "SEA"
        r = team_rows[team_rows["case_key"] == team_code]
        candidates = play_df[play_df["defensive_team"] == team_code].copy()
        if not r.empty and not candidates.empty:
            dci_ref = float(r.iloc[0]["dci"])
            dis_ref = float(r.iloc[0]["dis"])
            candidates["dist_to_case_mean"] = np.sqrt(
                (candidates["dci_base"] - dci_ref) ** 2
                + (candidates["dis_base"] - dis_ref) ** 2
            )
            best = candidates.sort_values("dist_to_case_mean").iloc[0]
            selected.append((int(best["game_id"]), int(best["play_id"])))
            notes.append(
                f"{team_code} play inferred as nearest to case-study team means: game_id={int(best['game_id'])}, play_id={int(best['play_id'])}."
            )

    # Ensure exactly three unique plays.
    selected_unique: List[Tuple[int, int]] = []
    for item in selected:
        if item not in selected_unique:
            selected_unique.append(item)

    if len(selected_unique) < 3:
        # Fill from extreme DCI plays as deterministic fallback.
        fallback = (
            play_df.sort_values("dci_base", ascending=[False])[["game_id", "play_id"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        for gid, pid in fallback:
            pair = (int(gid), int(pid))
            if pair not in selected_unique:
                selected_unique.append(pair)
                notes.append(
                    f"Fallback play added due missing case mapping: game_id={pair[0]}, play_id={pair[1]}."
                )
            if len(selected_unique) == 3:
                break

    selected_unique = selected_unique[:3]

    notes.append("Case-study selection computed from local baseline/supplementary files.")
    return selected_unique, notes


def export_boxplot_source(play_df: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    valid = ["C", "I", "S", "IN"]
    label_map = {
        "C": "Complete",
        "I": "Incomplete",
        "S": "Sack",
        "IN": "Interception",
    }

    data = play_df[play_df["pass_result"].isin(valid)].copy()
    data["outcome_label"] = data["pass_result"].map(label_map)

    dci_long = data[["game_id", "play_id", "pass_result", "outcome_label", "dci_base"]].copy()
    dci_long = dci_long.rename(columns={"dci_base": "value"})
    dci_long["metric"] = "dci"

    dis_long = data[["game_id", "play_id", "pass_result", "outcome_label", "dis_base"]].copy()
    dis_long = dis_long.rename(columns={"dis_base": "value"})
    dis_long["metric"] = "dis"

    out = pd.concat([dci_long, dis_long], ignore_index=True)
    out = out[["game_id", "play_id", "pass_result", "outcome_label", "metric", "value"]]
    out.to_csv(paths.paper_outputs / "boxplot_data.csv", index=False)
    return out


def assign_quadrant(mean_dci: float, mean_dis: float, mu_dci: float, mu_dis: float) -> str:
    if mean_dci >= mu_dci and mean_dis >= mu_dis:
        return "Tight & Disciplined"
    if mean_dci < mu_dci and mean_dis >= mu_dis:
        return "Soft but Disciplined"
    if mean_dci >= mu_dci and mean_dis < mu_dis:
        return "Tight but Chaotic"
    return "Soft & Chaotic"


def export_team_table(play_df: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    team_df = play_df.dropna(subset=["defensive_team"]).copy()

    agg = (
        team_df.groupby("defensive_team", as_index=False)
        .agg(
            mean_dci=("dci_base", "mean"),
            mean_dis=("dis_base", "mean"),
            play_count=("play_id", "nunique"),
        )
        .rename(columns={"defensive_team": "team"})
    )

    mu_dci = float(agg["mean_dci"].mean())
    mu_dis = float(agg["mean_dis"].mean())
    sd_dci = float(agg["mean_dci"].std(ddof=0)) or 1.0
    sd_dis = float(agg["mean_dis"].std(ddof=0)) or 1.0

    agg["dci_z"] = (agg["mean_dci"] - mu_dci) / sd_dci
    agg["dis_z"] = (agg["mean_dis"] - mu_dis) / sd_dis
    agg["composite_score"] = 0.5 * agg["dci_z"] + 0.5 * agg["dis_z"]
    agg["rank"] = agg["composite_score"].rank(method="dense", ascending=False).astype(int)

    agg["dci_percentile"] = agg["mean_dci"].rank(pct=True) * 100.0
    agg["dis_percentile"] = agg["mean_dis"].rank(pct=True) * 100.0
    agg["composite_percentile"] = agg["composite_score"].rank(pct=True) * 100.0

    agg["quadrant_label"] = agg.apply(
        lambda r: assign_quadrant(float(r["mean_dci"]), float(r["mean_dis"]), mu_dci, mu_dis),
        axis=1,
    )

    out = agg.sort_values(["rank", "team"]).reset_index(drop=True)
    out.to_csv(paths.paper_outputs / "team_dci_dis_table.csv", index=False)
    return out


def export_distribution_outputs(play_df: pd.DataFrame, paths: Paths) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    valid = play_df[["dci_base", "dis_base"]].dropna().copy()

    quartiles = pd.DataFrame(
        {
            "metric": ["dci", "dis"],
            "q0": [valid["dci_base"].quantile(0.00), valid["dis_base"].quantile(0.00)],
            "q25": [valid["dci_base"].quantile(0.25), valid["dis_base"].quantile(0.25)],
            "q50": [valid["dci_base"].quantile(0.50), valid["dis_base"].quantile(0.50)],
            "q75": [valid["dci_base"].quantile(0.75), valid["dis_base"].quantile(0.75)],
            "q100": [valid["dci_base"].quantile(1.00), valid["dis_base"].quantile(1.00)],
        }
    )
    quartiles.to_csv(paths.paper_outputs / "dci_dis_quartile_table.csv", index=False)

    dci_counts, dci_edges = np.histogram(valid["dci_base"].values, bins=30)
    dis_counts, dis_edges = np.histogram(valid["dis_base"].values, bins=30)

    dci_hist = pd.DataFrame(
        {
            "bin_left": dci_edges[:-1],
            "bin_right": dci_edges[1:],
            "count": dci_counts,
            "metric": "dci",
        }
    )
    dis_hist = pd.DataFrame(
        {
            "bin_left": dis_edges[:-1],
            "bin_right": dis_edges[1:],
            "count": dis_counts,
            "metric": "dis",
        }
    )

    dci_hist.to_csv(paths.paper_outputs / "dci_histogram_bins.csv", index=False)
    dis_hist.to_csv(paths.paper_outputs / "dis_histogram_bins.csv", index=False)
    return quartiles, dci_hist, dis_hist


def export_yards_table(play_df: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    df = play_df.copy()
    if "yards_to_go" not in df.columns:
        out = pd.DataFrame(columns=["yards_to_go", "plays", "dci_mean", "dis_mean"])
        out.to_csv(paths.paper_outputs / "table_yards_vs_dci_dis.csv", index=False)
        return out

    df = df.dropna(subset=["yards_to_go", "dci_base", "dis_base"])
    df["yards_to_go"] = pd.to_numeric(df["yards_to_go"], errors="coerce")
    df = df.dropna(subset=["yards_to_go"])
    df["yards_to_go"] = df["yards_to_go"].astype(int)

    out = (
        df.groupby("yards_to_go", as_index=False)
        .agg(
            plays=("play_id", "count"),
            dci_mean=("dci_base", "mean"),
            dis_mean=("dis_base", "mean"),
        )
        .sort_values("yards_to_go")
        .reset_index(drop=True)
    )
    out.to_csv(paths.paper_outputs / "table_yards_vs_dci_dis.csv", index=False)
    return out


def write_case_study_selection_log(paths: Paths, play_df: pd.DataFrame) -> List[Tuple[int, int]]:
    selected, notes = select_case_study_plays(play_df, paths)
    lines = [
        "Case Study Play Selection Log",
        "============================",
        "",
        "Selected plays (ordered):",
    ]
    for idx, (gid, pid) in enumerate(selected, start=1):
        lines.append(f"- case_study_{idx}: game_id={gid}, play_id={pid}")

    lines.extend(["", "Selection notes:"])
    lines.extend([f"- {n}" for n in notes])
    (paths.paper_outputs / "case_study_selection_log.txt").write_text("\n".join(lines), encoding="utf-8")
    return selected


def write_run_manifest(paths: Paths) -> None:
    base = pd.read_parquet(paths.baseline_metrics)
    cols = list(base.columns)

    formula_lines = [
        "DCI = exp(-lambda * ||z - mu_tight||^2), lambda=1.0",
        "DIS = 1 - tanh(lambda * ||A_obs - A_ideal||_F), lambda=1.0",
        "In compute_metrics_playlevel.py, ||A_obs - A_ideal||_F is represented as distance_to_ideal in latent space.",
    ]

    lines = [
        "Run Manifest",
        "============",
        f"generated_utc={datetime.now(timezone.utc).isoformat()}",
        "",
        "DCI/DIS Source (single source of truth):",
        f"- file={paths.baseline_metrics}",
        f"- row_count={len(base)}",
        f"- columns={cols}",
        "",
        "Baseline metric generator:",
        f"- script={paths.project_root / 'scripts' / 'compute_metrics_playlevel.py'}",
        "",
        "Formula definition used:",
    ]
    lines.extend([f"- {line}" for line in formula_lines])

    (paths.paper_outputs / "run_manifest.txt").write_text("\n".join(lines), encoding="utf-8")


def write_ambiguity_report(paths: Paths, play_df: pd.DataFrame) -> None:
    selected, notes = select_case_study_plays(play_df, paths)

    report_lines = [
        "Paper Submission Output Notes",
        "==============================",
        "",
        "Expected and found sources:",
        "- Expected per-frame case-study files referenced in scripts were not present locally.",
        "- Found play-level source: metrics_playlevel_baseline.parquet (frame_id constant 1).",
        "- DCI/DIS values are sourced only from baseline columns dci_base/dis_base.",
        "- Play-level baseline snapshots do not provide second-by-second trajectories.",
        "",
        "Case-study play selection used for CSV exports:",
    ]

    for i, (gid, pid) in enumerate(selected, start=1):
        report_lines.append(f"- case_study_{i}_dci_dis.csv -> game_id={gid}, play_id={pid}")

    report_lines.extend(["", "Additional notes:"])
    report_lines.extend([f"- {n}" for n in notes])

    # Team-level table provenance
    report_lines.extend(
        [
            "",
            "Team-level table provenance:",
            "- Latest preexisting team summary CSV in repo: imgs/def_elite_actual_team_stats.csv (2026-03-09).",
            "- Generated updated team_dci_dis_table.csv from local source metrics and supplementary data.",
        ]
    )

    (paths.paper_outputs / "source_ambiguity_report.txt").write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    paths = resolve_paths()

    # Manifest is written first by design so downstream outputs always have provenance.
    write_run_manifest(paths)

    wilcoxon_df = compute_wilcoxon(paths)
    play_df = load_play_level(paths)
    selected_plays = write_case_study_selection_log(paths, play_df)
    boxplot_df = export_boxplot_source(play_df, paths)
    team_df = export_team_table(play_df, paths)
    quartiles_df, dci_hist_df, dis_hist_df = export_distribution_outputs(play_df, paths)
    yards_df = export_yards_table(play_df, paths)
    write_ambiguity_report(paths, play_df)

    print("Generated files:")
    print(f"- {paths.paper_outputs / 'run_manifest.txt'}")
    print(f"- {paths.paper_outputs / 'wilcoxon_results.csv'} ({len(wilcoxon_df)} rows)")
    for idx, (gid, pid) in enumerate(selected_plays, start=1):
        print(f"- case_study_{idx}: game_id={gid}, play_id={pid} (selection logged)")
    print(f"- {paths.paper_outputs / 'case_study_selection_log.txt'}")
    print(f"- {paths.paper_outputs / 'boxplot_data.csv'} ({len(boxplot_df)} rows)")
    print(f"- {paths.paper_outputs / 'team_dci_dis_table.csv'} ({len(team_df)} rows)")
    print(f"- {paths.paper_outputs / 'dci_dis_quartile_table.csv'} ({len(quartiles_df)} rows)")
    print(f"- {paths.paper_outputs / 'dci_histogram_bins.csv'} ({len(dci_hist_df)} rows)")
    print(f"- {paths.paper_outputs / 'dis_histogram_bins.csv'} ({len(dis_hist_df)} rows)")
    print(f"- {paths.paper_outputs / 'table_yards_vs_dci_dis.csv'} ({len(yards_df)} rows)")
    print(f"- {paths.paper_outputs / 'source_ambiguity_report.txt'}")


if __name__ == "__main__":
    main()
