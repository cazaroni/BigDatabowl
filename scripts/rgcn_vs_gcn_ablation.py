#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Strict R-GCN vs vanilla GCN ablation report.

This script compares two controlled conditions using identical downstream
classification and test splits:
- R-GCN condition
- GCN condition
"""

import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

METRIC_ORDER = ["auc", "ap", "accuracy", "f1"]
VALID_PASS_RESULTS = {"C", "I", "S", "IN", "COMPLETE", "INCOMPLETE", "INTERCEPTION", "SACK"}


def parse_args():
    parser = argparse.ArgumentParser(description="Run strict R-GCN vs GCN ablation.")
    parser.add_argument("--rgcn-supervised", required=True, help="Path to R-GCN metrics_playlevel_supervised.parquet")
    parser.add_argument("--gcn-supervised", required=True, help="Path to GCN metrics_playlevel_supervised.parquet")
    parser.add_argument("--out-dir", required=True, help="Directory where comparison outputs are written")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--match-tolerance", type=float, default=0.002)
    return parser.parse_args()


def evaluate_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_hat = (y_prob >= threshold).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "ap": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_hat),
        "f1": f1_score(y_true, y_hat),
    }


def direction_label(delta: float, positive_label: str, negative_label: str, tol: float = 1e-12) -> str:
    if delta > tol:
        return positive_label
    if delta < -tol:
        return negative_label
    return "tie"


def rank_biserial_correlation(diff: pd.Series) -> float:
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


def load_condition(path: str, suffix: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    required = ["game_id", "play_id", "dci_supervised", "dis_final", "epa", "pass_result"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{path} missing required columns: {missing}")

    return df[required].rename(
        columns={
            "dci_supervised": f"dci_supervised_{suffix}",
            "dis_final": f"dis_final_{suffix}",
            "epa": f"epa_{suffix}",
            "pass_result": f"pass_result_{suffix}",
        }
    )


def bootstrap_samples(
    y_true: np.ndarray,
    prob_rgcn: np.ndarray,
    prob_gcn: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(y_true)

    records: List[Dict[str, float]] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        y_bs = y_true[idx]
        if np.unique(y_bs).shape[0] < 2:
            continue

        rgcn_m = evaluate_binary_metrics(y_bs, prob_rgcn[idx])
        gcn_m = evaluate_binary_metrics(y_bs, prob_gcn[idx])

        row: Dict[str, float] = {}
        for metric in METRIC_ORDER:
            row[f"{metric}_rgcn"] = rgcn_m[metric]
            row[f"{metric}_gcn"] = gcn_m[metric]
            row[f"delta_{metric}_rgcn_minus_gcn"] = rgcn_m[metric] - gcn_m[metric]
            row[f"delta_{metric}_gcn_minus_rgcn"] = gcn_m[metric] - rgcn_m[metric]
        records.append(row)

    return pd.DataFrame(records)


def summarize_bootstrap(boot_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRIC_ORDER:
        for variant in ["rgcn", "gcn"]:
            col = f"{metric}_{variant}"
            vals = boot_df[col].values
            rows.append(
                {
                    "metric": metric,
                    "stat_type": variant,
                    "mean": float(np.mean(vals)),
                    "ci_2p5": float(np.percentile(vals, 2.5)),
                    "ci_97p5": float(np.percentile(vals, 97.5)),
                    "n_effective": int(len(vals)),
                }
            )

        delta_col = f"delta_{metric}_rgcn_minus_gcn"
        delta_vals = boot_df[delta_col].values
        rows.append(
            {
                "metric": metric,
                "stat_type": "delta_rgcn_minus_gcn",
                "mean": float(np.mean(delta_vals)),
                "ci_2p5": float(np.percentile(delta_vals, 2.5)),
                "ci_97p5": float(np.percentile(delta_vals, 97.5)),
                "n_effective": int(len(delta_vals)),
            }
        )

    return pd.DataFrame(rows)


def run_wilcoxon(boot_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRIC_ORDER:
        rgcn_col = f"{metric}_rgcn"
        gcn_col = f"{metric}_gcn"
        pair = boot_df[[rgcn_col, gcn_col]].dropna().copy()

        diffs = pair[rgcn_col] - pair[gcn_col]
        nonzero = diffs[diffs != 0]

        if nonzero.empty:
            w_stat = 0.0
            p_val = 1.0
            effect = 0.0
        else:
            test = stats.wilcoxon(
                pair[rgcn_col],
                pair[gcn_col],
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
                "comparison_a_label": "rgcn",
                "comparison_b_label": "gcn",
                "delta_direction": "rgcn_minus_gcn",
                "w_statistic": w_stat,
                "p_value": p_val,
                "effect_size": effect,
                "significant": bool(p_val < 0.05),
            }
        )

    return pd.DataFrame(rows)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df_rgcn = load_condition(args.rgcn_supervised, "rgcn")
    df_gcn = load_condition(args.gcn_supervised, "gcn")

    merged = df_rgcn.merge(df_gcn, on=["game_id", "play_id"], how="inner")
    merged = merged.sort_values(["game_id", "play_id"]).reset_index(drop=True)

    if "pass_result_rgcn" in merged.columns:
        merged = merged[merged["pass_result_rgcn"].isin(VALID_PASS_RESULTS)].copy()

    y = (merged["epa_rgcn"] <= 0).astype(int).to_numpy()

    X_rgcn = merged[["dci_supervised_rgcn", "dis_final_rgcn"]].to_numpy()
    X_gcn = merged[["dci_supervised_gcn", "dis_final_gcn"]].to_numpy()

    idx = np.arange(len(merged))
    idx_train, idx_test = train_test_split(
        idx,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    y_train = y[idx_train]
    y_test = y[idx_test]

    rgcn_model = LogisticRegression(max_iter=2000)
    rgcn_model.fit(X_rgcn[idx_train], y_train)
    prob_rgcn = rgcn_model.predict_proba(X_rgcn[idx_test])[:, 1]

    gcn_model = LogisticRegression(max_iter=2000)
    gcn_model.fit(X_gcn[idx_train], y_train)
    prob_gcn = gcn_model.predict_proba(X_gcn[idx_test])[:, 1]

    metrics_rgcn = evaluate_binary_metrics(y_test, prob_rgcn)
    metrics_gcn = evaluate_binary_metrics(y_test, prob_gcn)

    rows = []
    for metric in METRIC_ORDER:
        rgcn_val = metrics_rgcn[metric]
        gcn_val = metrics_gcn[metric]
        delta = rgcn_val - gcn_val
        rows.append(
            {
                "metric": metric,
                "rgcn": rgcn_val,
                "gcn": gcn_val,
                "delta_rgcn_minus_gcn": delta,
                "delta_gcn_minus_rgcn": -delta,
                "direction_rgcn_minus_gcn": direction_label(delta, "rgcn_better", "gcn_better"),
                "direction_gcn_minus_rgcn": direction_label(-delta, "gcn_better", "rgcn_better"),
            }
        )

    comparison_df = pd.DataFrame(rows)

    boot_df = bootstrap_samples(
        y_true=y_test,
        prob_rgcn=prob_rgcn,
        prob_gcn=prob_gcn,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    boot_summary_df = summarize_bootstrap(boot_df)
    wilcoxon_df = run_wilcoxon(boot_df)

    comparison_path = os.path.join(args.out_dir, "rgcn_vs_gcn_comparison.csv")
    bootstrap_samples_path = os.path.join(args.out_dir, "rgcn_vs_gcn_bootstrap_samples.csv")
    bootstrap_summary_path = os.path.join(args.out_dir, "rgcn_vs_gcn_bootstrap_ci.csv")
    wilcoxon_path = os.path.join(args.out_dir, "rgcn_vs_gcn_wilcoxon.csv")

    comparison_df.to_csv(comparison_path, index=False)
    boot_df.to_csv(bootstrap_samples_path, index=False)
    boot_summary_df.to_csv(bootstrap_summary_path, index=False)
    wilcoxon_df.to_csv(wilcoxon_path, index=False)

    auc_delta = float(comparison_df.loc[comparison_df["metric"] == "auc", "delta_rgcn_minus_gcn"].iloc[0])
    if abs(auc_delta) <= args.match_tolerance:
        verdict = "matches"
    elif auc_delta > 0:
        verdict = "outperforms"
    else:
        verdict = "underperforms"

    auc_sig = bool(wilcoxon_df.loc[wilcoxon_df["metric"] == "auc", "significant"].iloc[0])
    auc_p = float(wilcoxon_df.loc[wilcoxon_df["metric"] == "auc", "p_value"].iloc[0])

    interpretation_lines = [
        f"Vanilla GCN {verdict} R-GCN on AUC under this controlled setting (delta_rgcn_minus_gcn={auc_delta:+.4f}).",
        f"Wilcoxon paired test on bootstrap AUC distributions: p={auc_p:.4g}, significant={auc_sig}.",
    ]
    interpretation_path = os.path.join(args.out_dir, "rgcn_vs_gcn_interpretation.txt")
    with open(interpretation_path, "w", encoding="utf-8") as f:
        f.write("\n".join(interpretation_lines))

    print("[SUCCESS] Strict R-GCN vs GCN ablation outputs generated.")
    print(f"[INFO] Comparison table: {comparison_path}")
    print(f"[INFO] Bootstrap samples: {bootstrap_samples_path}")
    print(f"[INFO] Bootstrap CIs: {bootstrap_summary_path}")
    print(f"[INFO] Wilcoxon results: {wilcoxon_path}")
    print(f"[INFO] Interpretation: {interpretation_path}")


if __name__ == "__main__":
    main()
