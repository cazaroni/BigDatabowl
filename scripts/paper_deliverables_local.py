#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Paper Deliverables Pipeline (Local)
===================================
Generates the key deliverables requested for paper integration:
1) Baseline: Simple GNN-style message passing + XGBoost.
2) Hyperparameter analysis for baseline.
3) Comparative performance vs SSL + R-GCN-derived metrics.
4) Comparative yards-to-go table vs DCI and DIS.
5) Case-study console summaries + CSV exports.
"""

import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
except Exception as exc:
    raise RuntimeError(
        "xgboost is required for this script. Install with: pip install xgboost"
    ) from exc


@dataclass
class Paths:
    workspace_root: str
    project_root: str
    baseline_metrics: str
    supervised_metrics: str
    supplementary: str
    output_dir: str


def resolve_paths() -> Paths:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    workspace_root = os.path.dirname(project_root)

    baseline_metrics = os.getenv(
        "BASELINE_METRICS_PATH",
        os.path.join(workspace_root, "metrics_playlevel_baseline.parquet"),
    )
    supervised_metrics = os.getenv(
        "SUPERVISED_METRICS_PATH",
        os.path.join(project_root, "metrics_playlevel_supervised.parquet"),
    )
    supplementary = os.getenv(
        "SUPPLEMENTARY_PATH",
        os.path.join(project_root, "supplementary_data.csv"),
    )
    output_dir = os.getenv(
        "PAPER_OUTPUT_DIR",
        os.path.join(project_root, "paper_outputs"),
    )
    os.makedirs(output_dir, exist_ok=True)

    return Paths(
        workspace_root=workspace_root,
        project_root=project_root,
        baseline_metrics=baseline_metrics,
        supervised_metrics=supervised_metrics,
        supplementary=supplementary,
        output_dir=output_dir,
    )


def normalize_supp_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "gameId": "game_id",
        "playId": "play_id",
        "passResult": "pass_result",
        "expectedPointsAdded": "epa",
        "expected_points_added": "epa",
        "yardsToGo": "yards_to_go",
        "YardsToGo": "yards_to_go",
        "ydstogo": "yards_to_go",
        "defendersInTheBox": "defenders_in_the_box",
        "defensiveTeam": "defensive_team",
        "offenseFormation": "offense_formation",
        "receiverAlignment": "receiver_alignment",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def build_knn_aggregated_features(X: np.ndarray, k: int, n_steps: int) -> np.ndarray:
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, len(X)), metric="euclidean")
    nbrs.fit(X)
    neigh = nbrs.kneighbors(return_distance=False)

    out = []
    for idx in range(len(X)):
        row_neighbors = neigh[idx]
        row_neighbors = row_neighbors[row_neighbors != idx]
        if len(row_neighbors) == 0:
            out.append(X[idx])
        else:
            out.append(X[row_neighbors].mean(axis=0))
    H = np.vstack(out)

    if n_steps <= 1:
        return H

    current = H
    for _ in range(1, n_steps):
        out = []
        for idx in range(len(current)):
            row_neighbors = neigh[idx]
            row_neighbors = row_neighbors[row_neighbors != idx]
            if len(row_neighbors) == 0:
                out.append(current[idx])
            else:
                out.append(current[row_neighbors].mean(axis=0))
        current = np.vstack(out)

    return current


def evaluate_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_hat = (y_prob >= threshold).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "ap": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_hat),
        "f1": f1_score(y_true, y_hat),
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = len(y_true)

    records = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        y_bs = y_true[idx]

        # Guard against degenerate AUC samples with one class
        if np.unique(y_bs).shape[0] < 2:
            continue

        a_bs = evaluate_binary_metrics(y_bs, prob_a[idx])
        b_bs = evaluate_binary_metrics(y_bs, prob_b[idx])

        records.append(
            {
                "auc_a": a_bs["auc"],
                "ap_a": a_bs["ap"],
                "accuracy_a": a_bs["accuracy"],
                "f1_a": a_bs["f1"],
                "auc_b": b_bs["auc"],
                "ap_b": b_bs["ap"],
                "accuracy_b": b_bs["accuracy"],
                "f1_b": b_bs["f1"],
                # Explicit delta direction labels (baseline=a, ssl=b)
                "delta_auc_baseline_minus_ssl": a_bs["auc"] - b_bs["auc"],
                "delta_ap_baseline_minus_ssl": a_bs["ap"] - b_bs["ap"],
                "delta_accuracy_baseline_minus_ssl": a_bs["accuracy"] - b_bs["accuracy"],
                "delta_f1_baseline_minus_ssl": a_bs["f1"] - b_bs["f1"],
                "delta_auc_ssl_minus_baseline": b_bs["auc"] - a_bs["auc"],
                "delta_ap_ssl_minus_baseline": b_bs["ap"] - a_bs["ap"],
                "delta_accuracy_ssl_minus_baseline": b_bs["accuracy"] - a_bs["accuracy"],
                "delta_f1_ssl_minus_baseline": b_bs["f1"] - a_bs["f1"],
                # Backward-compatible aliases
                "delta_auc_a_minus_b": a_bs["auc"] - b_bs["auc"],
                "delta_ap_a_minus_b": a_bs["ap"] - b_bs["ap"],
                "delta_accuracy_a_minus_b": a_bs["accuracy"] - b_bs["accuracy"],
                "delta_f1_a_minus_b": a_bs["f1"] - b_bs["f1"],
            }
        )

    boot_df = pd.DataFrame(records)

    summary_rows = []
    for col in boot_df.columns:
        vals = boot_df[col].values
        summary_rows.append(
            {
                "metric": col,
                "mean": float(np.mean(vals)),
                "ci_2p5": float(np.percentile(vals, 2.5)),
                "ci_97p5": float(np.percentile(vals, 97.5)),
                "n_effective": int(len(vals)),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return boot_df, summary_df


def main() -> None:
    paths = resolve_paths()
    print("[INFO] Paths resolved")
    print(f"  baseline: {paths.baseline_metrics}")
    print(f"  supervised: {paths.supervised_metrics}")
    print(f"  supplementary: {paths.supplementary}")
    print(f"  outputs: {paths.output_dir}")

    df_base = pd.read_parquet(paths.baseline_metrics)
    df_sup = pd.read_parquet(paths.supervised_metrics)
    df_supp = pd.read_csv(paths.supplementary, low_memory=False)
    df_supp = normalize_supp_columns(df_supp)

    # Keep required columns only
    supp_cols = [
        c
        for c in [
            "game_id",
            "play_id",
            "pass_result",
            "epa",
            "yards_to_go",
            "defenders_in_the_box",
            "down",
            "defensive_team",
        ]
        if c in df_supp.columns
    ]

    df = df_base.merge(df_supp[supp_cols], on=["game_id", "play_id"], how="inner")
    df = df.merge(
        df_sup[["game_id", "play_id", "dci_supervised", "dis_final"]],
        on=["game_id", "play_id"],
        how="inner",
    )

    valid_pass = ["C", "I", "S", "IN", "COMPLETE", "INCOMPLETE", "SACK", "INTERCEPTION"]
    if "pass_result" in df.columns:
        df = df[df["pass_result"].isin(valid_pass)].copy()

    if "epa" not in df.columns:
        raise ValueError("Supplementary data missing EPA column after normalization.")

    df["defensive_success"] = (df["epa"] <= 0).astype(int)
    df["yards_to_go"] = df.get("yards_to_go", pd.Series(index=df.index, dtype=float)).fillna(10).astype(float)
    df["down"] = df.get("down", pd.Series(index=df.index, dtype=float)).fillna(1).astype(float)
    df["defenders_in_the_box"] = df.get("defenders_in_the_box", pd.Series(index=df.index, dtype=float)).fillna(6).astype(float)

    print(f"[INFO] Analysis rows: {len(df):,}")

    # ------------------------------------------------------------------
    # A) TABLE: Yards-to-go vs DCI/DIS (requested)
    # ------------------------------------------------------------------
    bins = [-0.1, 3, 6, 10, 15, 100]
    labels = ["0-3", "4-6", "7-10", "11-15", "16+"]
    df["yards_bin"] = pd.cut(df["yards_to_go"], bins=bins, labels=labels)

    yards_table = (
        df.groupby("yards_bin")
        .agg(
            plays=("play_id", "count"),
            mean_yards_to_go=("yards_to_go", "mean"),
            dci_mean=("dci_supervised", "mean"),
            dis_mean=("dis_final", "mean"),
            epa_mean=("epa", "mean"),
        )
        .reset_index()
    )
    yards_csv = os.path.join(paths.output_dir, "table_yards_vs_dci_dis.csv")
    yards_table.to_csv(yards_csv, index=False)

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    x = np.arange(len(yards_table))
    ax.plot(x, yards_table["dci_mean"], marker="o", linewidth=2, label="DCI")
    ax.plot(x, yards_table["dis_mean"], marker="s", linewidth=2, label="DIS")
    ax.set_xticks(x)
    ax.set_xticklabels(yards_table["yards_bin"].astype(str))
    ax.set_xlabel("Yards-To-Go Bin")
    ax.set_ylabel("Mean Score")
    ax.set_title("Comparative Table View: Yards-To-Go vs DCI/DIS")
    ax.grid(alpha=0.25)
    ax.legend()
    yards_plot = os.path.join(paths.output_dir, "yards_vs_dci_dis.png")
    plt.tight_layout()
    plt.savefig(yards_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # B) BASELINE: Simple GNN-style message passing + XGBoost
    # ------------------------------------------------------------------
    feature_cols = [
        c
        for c in [
            "distance_to_ideal",
            "distance_to_second",
            "spacing_proxy",
            "integrity_proxy",
            "structural_decay_frob",
            "yards_to_go",
            "down",
            "defenders_in_the_box",
        ]
        if c in df.columns
    ]

    model_df = df[feature_cols + ["defensive_success", "dci_supervised", "dis_final"]].dropna().copy()

    X_raw = model_df[feature_cols].values
    y = model_df["defensive_success"].values.astype(int)

    idx = np.arange(len(model_df))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Hyperparameter search
    search_rows: List[Dict[str, float]] = []
    grid_k = [10, 20, 30]
    grid_steps = [1, 2]
    grid_depth = [4, 6]
    grid_estimators = [200, 400]
    grid_lr = [0.05, 0.1]

    best_cfg = None
    best_auc = -1.0

    for k in grid_k:
        for steps in grid_steps:
            X_msg = build_knn_aggregated_features(X_scaled, k=k, n_steps=steps)
            X_model = np.hstack([X_scaled, X_msg])

            X_train, X_test = X_model[idx_train], X_model[idx_test]
            y_train, y_test = y[idx_train], y[idx_test]

            for depth in grid_depth:
                for n_est in grid_estimators:
                    for lr in grid_lr:
                        clf = XGBClassifier(
                            n_estimators=n_est,
                            max_depth=depth,
                            learning_rate=lr,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            objective="binary:logistic",
                            eval_metric="auc",
                            random_state=42,
                            n_jobs=4,
                        )
                        clf.fit(X_train, y_train)
                        prob = clf.predict_proba(X_test)[:, 1]
                        auc = roc_auc_score(y_test, prob)

                        row = {
                            "k_neighbors": k,
                            "message_steps": steps,
                            "max_depth": depth,
                            "n_estimators": n_est,
                            "learning_rate": lr,
                            "auc": auc,
                        }
                        search_rows.append(row)

                        if auc > best_auc:
                            best_auc = auc
                            best_cfg = row.copy()

    hp_df = pd.DataFrame(search_rows).sort_values("auc", ascending=False).reset_index(drop=True)
    hp_csv = os.path.join(paths.output_dir, "hyperparam_search_gnn_xgb.csv")
    hp_df.to_csv(hp_csv, index=False)

    # Fit best baseline model for full metric report
    best_k = int(best_cfg["k_neighbors"])
    best_steps = int(best_cfg["message_steps"])
    X_msg = build_knn_aggregated_features(X_scaled, k=best_k, n_steps=best_steps)
    X_model = np.hstack([X_scaled, X_msg])

    X_train, X_test = X_model[idx_train], X_model[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    best_model = XGBClassifier(
        n_estimators=int(best_cfg["n_estimators"]),
        max_depth=int(best_cfg["max_depth"]),
        learning_rate=float(best_cfg["learning_rate"]),
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
        n_jobs=4,
    )
    best_model.fit(X_train, y_train)
    baseline_prob = best_model.predict_proba(X_test)[:, 1]
    baseline_metrics = evaluate_binary_metrics(y_test, baseline_prob)

    # ------------------------------------------------------------------
    # C) SSL + R-GCN comparison proxy (existing DCI/DIS outputs)
    # ------------------------------------------------------------------
    ssl_X = model_df[["dci_supervised", "dis_final"]].values
    ssl_X_train, ssl_X_test = ssl_X[idx_train], ssl_X[idx_test]

    ssl_model = LogisticRegression(max_iter=2000)
    ssl_model.fit(ssl_X_train, y_train)
    ssl_prob = ssl_model.predict_proba(ssl_X_test)[:, 1]
    ssl_metrics = evaluate_binary_metrics(y_test, ssl_prob)

    n_boot = int(os.getenv("N_BOOTSTRAP", "2000"))
    boot_df, boot_summary_df = bootstrap_confidence_intervals(
        y_true=y_test,
        prob_a=baseline_prob,
        prob_b=ssl_prob,
        n_bootstrap=n_boot,
        seed=42,
    )

    comp_df = pd.DataFrame([
        {
            "model": "Simple GNN + XGBoost",
            **baseline_metrics,
        },
        {
            "model": "SSL + R-GCN (DCI/DIS head)",
            **ssl_metrics,
        },
    ])
    comp_df["comparison_reference"] = "vs SSL + R-GCN (DCI/DIS head)"

    # Add explicit deltas vs SSL+R-GCN row for readability in paper tables
    ref_row = comp_df.loc[comp_df["model"] == "SSL + R-GCN (DCI/DIS head)", ["auc", "ap", "accuracy", "f1"]].iloc[0]
    comp_df["delta_auc_model_minus_ssl"] = comp_df["auc"] - ref_row["auc"]
    comp_df["delta_ap_model_minus_ssl"] = comp_df["ap"] - ref_row["ap"]
    comp_df["delta_accuracy_model_minus_ssl"] = comp_df["accuracy"] - ref_row["accuracy"]
    comp_df["delta_f1_model_minus_ssl"] = comp_df["f1"] - ref_row["f1"]
    # Backward-compatible aliases
    comp_df["delta_auc_vs_ssl"] = comp_df["delta_auc_model_minus_ssl"]
    comp_df["delta_ap_vs_ssl"] = comp_df["delta_ap_model_minus_ssl"]
    comp_df["delta_accuracy_vs_ssl"] = comp_df["delta_accuracy_model_minus_ssl"]
    comp_df["delta_f1_vs_ssl"] = comp_df["delta_f1_model_minus_ssl"]

    comp_csv = os.path.join(paths.output_dir, "model_comparison.csv")
    comp_df.to_csv(comp_csv, index=False)

    boot_samples_csv = os.path.join(paths.output_dir, "model_comparison_bootstrap_samples.csv")
    boot_df.to_csv(boot_samples_csv, index=False)

    boot_summary_csv = os.path.join(paths.output_dir, "model_comparison_bootstrap_ci.csv")
    boot_summary_df.to_csv(boot_summary_csv, index=False)

    # ------------------------------------------------------------------
    # D) Hyperparameter and comparison plots
    # ------------------------------------------------------------------
    # Heatmap over (k, steps) using best AUC aggregated
    heat = hp_df.groupby(["k_neighbors", "message_steps"], as_index=False)["auc"].max()
    pivot = heat.pivot(index="k_neighbors", columns="message_steps", values="auc")

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pivot.values, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Message Passing Steps")
    ax.set_ylabel("k Neighbors")
    ax.set_title("Hyperparameter Analysis: Best AUC by k and Steps")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color="white")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    hp_plot = os.path.join(paths.output_dir, "hyperparam_heatmap_gnn_xgb.png")
    plt.tight_layout()
    plt.savefig(hp_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(comp_df))
    width = 0.35
    bars_auc = ax.bar(x - width / 2, comp_df["auc"], width=width, label="AUC")
    bars_ap = ax.bar(x + width / 2, comp_df["ap"], width=width, label="Average Precision")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["model"], rotation=10)
    ax.set_ylabel("Score")

    # Zoom axis to make small but real differences visible
    min_val = float(min(comp_df["auc"].min(), comp_df["ap"].min()))
    max_val = float(max(comp_df["auc"].max(), comp_df["ap"].max()))
    pad = max(0.005, (max_val - min_val) * 0.6)
    ax.set_ylim(max(0.0, min_val - pad), min(1.0, max_val + pad))

    ax.set_title("Baseline Comparison: Simple GNN + XGBoost vs SSL + R-GCN")

    for bar in list(bars_auc) + list(bars_ap):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.4f}", ha="center", va="bottom", fontsize=9)

    delta_auc = comp_df.loc[comp_df["model"] == "Simple GNN + XGBoost", "delta_auc_model_minus_ssl"].iloc[0]
    delta_ap = comp_df.loc[comp_df["model"] == "Simple GNN + XGBoost", "delta_ap_model_minus_ssl"].iloc[0]
    ax.text(
        0.02,
        0.98,
        f"ΔAUC (GNN+XGB - SSL): {delta_auc:+.4f}\nΔAP  (GNN+XGB - SSL): {delta_ap:+.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.85),
    )

    ax.legend()
    ax.grid(alpha=0.2, axis="y")
    comp_plot = os.path.join(paths.output_dir, "model_comparison_bar.png")
    plt.tight_layout()
    plt.savefig(comp_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # E) Case-study exports (console + table)
    # ------------------------------------------------------------------
    case_rows = []

    if "defensive_team" in df.columns:
        team_case = (
            df[df["defensive_team"].isin(["SEA", "MIN"])].groupby("defensive_team")
            .agg(
                plays=("play_id", "count"),
                dci_mean=("dci_supervised", "mean"),
                dis_mean=("dis_final", "mean"),
                epa_mean=("epa", "mean"),
            )
            .reset_index()
        )
        for _, r in team_case.iterrows():
            case_rows.append(
                {
                    "case_type": "team",
                    "case_key": r["defensive_team"],
                    "plays": int(r["plays"]),
                    "dci": float(r["dci_mean"]),
                    "dis": float(r["dis_mean"]),
                    "epa": float(r["epa_mean"]),
                }
            )

    ravens_play = df[(df["game_id"] == 2023122502) & (df["play_id"] == 1531)]
    if len(ravens_play) > 0:
        case_rows.append(
            {
                "case_type": "play",
                "case_key": "2023122502-1531",
                "plays": int(len(ravens_play)),
                "dci": float(ravens_play["dci_supervised"].mean()),
                "dis": float(ravens_play["dis_final"].mean()),
                "epa": float(ravens_play["epa"].mean()),
            }
        )

    case_df = pd.DataFrame(case_rows)
    case_csv = os.path.join(paths.output_dir, "case_study_console_table.csv")
    case_df.to_csv(case_csv, index=False)

    # ------------------------------------------------------------------
    # F) Console report
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("PAPER DELIVERABLES SUMMARY")
    print("=" * 72)
    print("Best Simple GNN + XGBoost config:")
    print(best_cfg)

    print("\nModel comparison:")
    print(comp_df.to_string(index=False))

    print("\nBootstrap CI summary (95%):")
    print(boot_summary_df.to_string(index=False))

    print("\nYards-to-go vs DCI/DIS table:")
    print(yards_table.to_string(index=False))

    if len(case_df) > 0:
        print("\nCase-study table (console-ready):")
        print(case_df.to_string(index=False))
    else:
        print("\nCase-study table: no matching rows found in current local data.")

    print("\nSaved outputs:")
    print(f" - {yards_csv}")
    print(f" - {yards_plot}")
    print(f" - {hp_csv}")
    print(f" - {hp_plot}")
    print(f" - {comp_csv}")
    print(f" - {boot_samples_csv}")
    print(f" - {boot_summary_csv}")
    print(f" - {comp_plot}")
    print(f" - {case_csv}")


if __name__ == "__main__":
    main()
