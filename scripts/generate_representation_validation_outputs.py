#!/usr/bin/env python3
"""Generate representation-validation outputs for paper section 3.1."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

try:
    import umap
except Exception as exc:  # pragma: no cover
    raise RuntimeError("umap-learn is required. Install with: pip install umap-learn") from exc


@dataclass
class Paths:
    workspace_root: Path
    project_root: Path
    outputs: Path
    embeddings_parquet: Path
    umap_embeddings_npy: Path
    pca_embeddings_npy: Path
    supplementary_csv: Path
    train_py: Path
    train_notebook: Path
    aideal: Path


def resolve_paths() -> Paths:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    workspace_root = project_root.parent
    outputs = project_root / "paper_outputs" / "representation_validation"
    outputs.mkdir(parents=True, exist_ok=True)

    return Paths(
        workspace_root=workspace_root,
        project_root=project_root,
        outputs=outputs,
        embeddings_parquet=workspace_root / "embeddings_playlevel.parquet",
        umap_embeddings_npy=workspace_root / "UMAP_embeddings.npy",
        pca_embeddings_npy=workspace_root / "PCA_embeddings.npy",
        supplementary_csv=project_root / "supplementary_data.csv",
        train_py=project_root / "model" / "train_ssl.py",
        train_notebook=project_root / "model" / "02_DT_GraphSSL_Training.ipynb",
        aideal=workspace_root / "A_ideal_best.parquet",
    )


def _extract_loss_from_text_lines(lines: List[str]) -> List[Tuple[int, float]]:
    patterns = [
        re.compile(r"epoch\s*[:\-]?\s*(\d+)\D+loss\s*[:=]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE),
        re.compile(r"Epoch\s*(\d+)/(?:\d+).{0,50}?loss[:=\s]+([0-9]*\.?[0-9]+)", re.IGNORECASE),
    ]

    out: List[Tuple[int, float]] = []
    for line in lines:
        for pat in patterns:
            m = pat.search(line)
            if m:
                try:
                    out.append((int(m.group(1)), float(m.group(2))))
                except ValueError:
                    continue
                break
    return out


def build_reconstruction_loss_curve(paths: Paths) -> pd.DataFrame:
    records: List[Tuple[int, float]] = []

    if paths.train_notebook.exists():
        try:
            nb = json.loads(paths.train_notebook.read_text(encoding="utf-8"))
            for cell in nb.get("cells", []):
                for out in cell.get("outputs", []):
                    text = out.get("text", [])
                    if isinstance(text, str):
                        text = [text]
                    if isinstance(text, list):
                        records.extend(_extract_loss_from_text_lines([str(x) for x in text]))
        except Exception:
            pass

    if records:
        df = pd.DataFrame(records, columns=["epoch", "train_loss"]).drop_duplicates(subset=["epoch"]).sort_values("epoch")
        df["val_loss"] = np.nan
        df = df[["epoch", "train_loss", "val_loss"]]
    else:
        # No persisted logs found. Emit expected epoch grid with NaN losses and document this in notes.
        epochs = 400
        if paths.train_py.exists():
            text = paths.train_py.read_text(encoding="utf-8")
            m = re.search(r"EPOCHS\s*=\s*(\d+)", text)
            if m:
                epochs = int(m.group(1))
        df = pd.DataFrame({
            "epoch": np.arange(1, epochs + 1, dtype=int),
            "train_loss": np.nan,
            "val_loss": np.nan,
        })

    out_csv = paths.outputs / "reconstruction_loss_curve.csv"
    df.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    valid_train = df["train_loss"].notna().sum() > 0
    valid_val = df["val_loss"].notna().sum() > 0

    if valid_train:
        ax.plot(df["epoch"], df["train_loss"], linewidth=2, label="Train Loss")
    if valid_val:
        ax.plot(df["epoch"], df["val_loss"], linewidth=2, label="Val Loss")

    ax.set_title("SSL Reconstruction Loss Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)

    if not (valid_train or valid_val):
        ax.text(
            0.5,
            0.5,
            "No persisted training loss logs found in local repository",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "gray", "alpha": 0.9},
        )

    if valid_train or valid_val:
        ax.legend()

    fig.tight_layout()
    fig.savefig(paths.outputs / "reconstruction_loss_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return df


def _yards_bucket(y: float) -> str:
    if pd.isna(y):
        return "Unknown"
    if y <= 3:
        return "0-3"
    if y <= 6:
        return "4-6"
    if y <= 10:
        return "7-10"
    if y <= 15:
        return "11-15"
    return "16+"


def choose_color_variable(df: pd.DataFrame) -> Tuple[str, pd.Series, str]:
    # Priority order: coverage type -> down-and-distance -> yards-to-go bucket
    coverage_candidates = [
        "team_coverage_type",
        "coverage_type",
        "coverage",
        "pff_coverageType",
        "pff_coverage_type",
    ]

    for col in coverage_candidates:
        if col in df.columns:
            vals = df[col].astype(str).replace({"nan": np.nan, "None": np.nan, "": np.nan})
            non_null_ratio = vals.notna().mean()
            if non_null_ratio >= 0.3:
                return "coverage type", vals.fillna("Unknown"), "Coverage labels available; using coverage type."

    if "down" in df.columns and "yards_to_go" in df.columns:
        down = df["down"].astype("Int64").astype(str).replace({"<NA>": "?"})
        ytg_bucket = df["yards_to_go"].apply(_yards_bucket)
        vals = "D" + down + "_YTG_" + ytg_bucket
        return "down-and-distance", vals, "Coverage labels unavailable; falling back to down-and-distance."

    if "yards_to_go" in df.columns:
        vals = df["yards_to_go"].apply(_yards_bucket)
        return "yards to go bucket", vals, "Coverage and down labels unavailable; falling back to yards-to-go bucket."

    vals = pd.Series(["Unknown"] * len(df), index=df.index)
    return "unknown", vals, "No suitable color labels found; using Unknown."


def compute_umap_and_plot(paths: Paths) -> Tuple[pd.DataFrame, str]:
    meta = pd.read_parquet(paths.embeddings_parquet).reset_index(drop=True)
    supp = pd.read_csv(paths.supplementary_csv, low_memory=False)

    rename_map = {
        "gameId": "game_id",
        "playId": "play_id",
        "yardsToGo": "yards_to_go",
        "YardsToGo": "yards_to_go",
    }
    supp = supp.rename(columns={k: v for k, v in rename_map.items() if k in supp.columns})

    supp_cols = [c for c in ["game_id", "play_id", "down", "yards_to_go", "team_coverage_type", "team_coverage_man_zone"] if c in supp.columns]
    if supp_cols:
        supp = supp[supp_cols].drop_duplicates(subset=["game_id", "play_id"])
        merged = meta.merge(supp, on=["game_id", "play_id"], how="left")
    else:
        merged = meta.copy()

    if paths.umap_embeddings_npy.exists():
        X = np.load(paths.umap_embeddings_npy)
    elif paths.pca_embeddings_npy.exists():
        X = np.load(paths.pca_embeddings_npy)
    else:
        dim_cols = [c for c in merged.columns if c.startswith("dim_")]
        if not dim_cols:
            raise FileNotFoundError("No embedding source found (UMAP/PCA npy or dim_* columns).")
        X = merged[dim_cols].to_numpy(dtype=float)

    if len(merged) != len(X):
        n = min(len(merged), len(X))
        merged = merged.iloc[:n].copy()
        X = X[:n]

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
    )
    emb2 = reducer.fit_transform(X)

    color_variable, color_values, note = choose_color_variable(merged)

    out = pd.DataFrame(
        {
            "umap_x": emb2[:, 0],
            "umap_y": emb2[:, 1],
            "play_id": merged["play_id"].astype(int),
            "game_id": merged["game_id"].astype(int),
            "color_variable": color_variable,
            "color_value": color_values.astype(str),
        }
    )
    out.to_csv(paths.outputs / "umap_embeddings.csv", index=False)

    # Plot with top categories plus 'Other' for readability.
    counts = out["color_value"].value_counts()
    top_vals = set(counts.head(10).index)
    plot_df = out.copy()
    plot_df["plot_label"] = plot_df["color_value"].where(plot_df["color_value"].isin(top_vals), "Other")

    fig, ax = plt.subplots(figsize=(11, 8))
    labels = plot_df["plot_label"].unique().tolist()
    cmap = plt.get_cmap("tab20", max(1, len(labels)))

    for i, label in enumerate(labels):
        d = plot_df[plot_df["plot_label"] == label]
        ax.scatter(d["umap_x"], d["umap_y"], s=8, alpha=0.65, color=cmap(i), label=label, linewidths=0)

    ax.set_title(f"UMAP of Latent Space (colored by {color_variable})")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=8, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(paths.outputs / "umap_plot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return out, note


def compute_cluster_stability(paths: Paths, X: np.ndarray) -> Tuple[pd.DataFrame, float, float, int]:
    if paths.aideal.exists():
        adf = pd.read_parquet(paths.aideal)
        if "K" in adf.columns and adf["K"].notna().any():
            n_clusters = int(adf["K"].dropna().iloc[0])
        elif "cluster_id" in adf.columns:
            n_clusters = int(adf["cluster_id"].nunique())
        else:
            n_clusters = 8
    else:
        n_clusters = 8

    seeds = list(range(10))
    assignments: Dict[int, np.ndarray] = {}

    for seed in seeds:
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
        labels = km.fit_predict(X)
        assignments[seed] = labels

    rows = []
    for i, seed_a in enumerate(seeds):
        for seed_b in seeds[i + 1 :]:
            ari = adjusted_rand_score(assignments[seed_a], assignments[seed_b])
            rows.append({"seed_a": seed_a, "seed_b": seed_b, "ari": float(ari)})

    ari_df = pd.DataFrame(rows)
    ari_df.to_csv(paths.outputs / "cluster_stability.csv", index=False)

    mean_ari = float(ari_df["ari"].mean()) if not ari_df.empty else float("nan")
    std_ari = float(ari_df["ari"].std(ddof=0)) if not ari_df.empty else float("nan")

    summary_lines = [
        "Archetype Cluster Stability Summary",
        "===================================",
        f"n_clusters: {n_clusters}",
        f"n_seeds: {len(seeds)}",
        f"pairwise_comparisons: {len(ari_df)}",
        f"mean_ARI: {mean_ari:.6f}",
        f"std_ARI: {std_ari:.6f}",
        f"target_threshold: 0.85",
        f"stability_claim_supported: {mean_ari > 0.85}",
    ]

    (paths.outputs / "cluster_stability_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    return ari_df, mean_ari, std_ari, n_clusters


def main() -> None:
    paths = resolve_paths()

    loss_df = build_reconstruction_loss_curve(paths)
    umap_df, color_note = compute_umap_and_plot(paths)

    if paths.umap_embeddings_npy.exists():
        X_for_cluster = np.load(paths.umap_embeddings_npy)
    elif paths.pca_embeddings_npy.exists():
        X_for_cluster = np.load(paths.pca_embeddings_npy)
    else:
        meta = pd.read_parquet(paths.embeddings_parquet)
        dim_cols = [c for c in meta.columns if c.startswith("dim_")]
        X_for_cluster = meta[dim_cols].to_numpy(dtype=float)

    ari_df, mean_ari, std_ari, n_clusters = compute_cluster_stability(paths, X_for_cluster)

    notes = [
        "Representation Validation Notes",
        "===============================",
        color_note,
    ]

    if loss_df["train_loss"].notna().sum() == 0:
        notes.append(
            "No persisted epoch-level training logs were found in local notebook/script artifacts; reconstruction loss CSV uses epoch grid with NaN loss values."
        )

    notes.append(f"Cluster stability computed with n_clusters={n_clusters}, seeds=10.")
    notes.append(f"Mean ARI={mean_ari:.6f}, Std={std_ari:.6f}.")

    (paths.outputs / "representation_validation_notes.txt").write_text("\n".join(notes), encoding="utf-8")

    print("Generated representation-validation outputs:")
    print(f"- {paths.outputs / 'reconstruction_loss_curve.csv'} ({len(loss_df)} rows)")
    print(f"- {paths.outputs / 'reconstruction_loss_curve.png'}")
    print(f"- {paths.outputs / 'umap_embeddings.csv'} ({len(umap_df)} rows)")
    print(f"- {paths.outputs / 'umap_plot.png'}")
    print(f"- {paths.outputs / 'cluster_stability.csv'} ({len(ari_df)} rows)")
    print(f"- {paths.outputs / 'cluster_stability_summary.txt'}")
    print(f"- {paths.outputs / 'representation_validation_notes.txt'}")


if __name__ == "__main__":
    main()
