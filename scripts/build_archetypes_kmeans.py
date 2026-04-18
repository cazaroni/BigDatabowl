#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Build deterministic archetypes from play-level embeddings.

This utility is ablation-focused: it keeps dimensionality reduction and clustering
fixed so only the encoder backbone changes between conditions.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def parse_args():
    parser = argparse.ArgumentParser(description="Build PCA/UMAP embeddings and K-means archetypes.")
    parser.add_argument("--input-embeddings", required=True, help="Path to embeddings parquet with dim_* columns.")
    parser.add_argument("--out-dir", required=True, help="Directory where PCA/UMAP/archetype artifacts are written.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pca-dim", type=int, default=32)
    parser.add_argument("--umap-dim", type=int, default=16)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--kmeans-n-init", type=int, default=20)
    parser.add_argument("--umap-n-neighbors", type=int, default=50)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    return parser.parse_args()


def main():
    args = parse_args()

    input_path = Path(args.input_embeddings)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading embeddings from: {input_path}")
    df = pd.read_parquet(input_path)
    embed_cols = [c for c in df.columns if c.startswith("dim_")]
    if not embed_cols:
        raise ValueError("No dim_* columns found in embeddings parquet.")

    X = df[embed_cols].to_numpy(dtype=np.float32)

    print("[INFO] Standardizing embeddings...")
    scaler = StandardScaler()
    Xn = scaler.fit_transform(X)

    print(f"[INFO] Running PCA to {args.pca_dim} dimensions...")
    pca = PCA(n_components=args.pca_dim, random_state=args.seed)
    X_pca = pca.fit_transform(Xn)
    pca_path = out_dir / "PCA_embeddings.npy"
    np.save(pca_path, X_pca)

    used_umap = False
    cluster_space = X_pca
    umap_path = out_dir / "UMAP_embeddings.npy"

    try:
        import umap

        print(f"[INFO] Running UMAP to {args.umap_dim} dimensions...")
        reducer = umap.UMAP(
            n_components=args.umap_dim,
            n_neighbors=args.umap_n_neighbors,
            min_dist=args.umap_min_dist,
            random_state=args.seed,
        )
        cluster_space = reducer.fit_transform(X_pca)
        np.save(umap_path, cluster_space)
        used_umap = True
    except Exception as exc:
        print(f"[WARN] UMAP unavailable or failed ({exc}); using PCA space for clustering.")

    print(f"[INFO] Running KMeans with K={args.k}...")
    km = KMeans(n_clusters=args.k, n_init=args.kmeans_n_init, random_state=args.seed)
    labels = km.fit_predict(cluster_space)
    centroids = km.cluster_centers_

    np.save(out_dir / "kmeans_labels.npy", labels)
    np.save(out_dir / "kmeans_centroids.npy", centroids)

    aideal_df = pd.DataFrame(centroids, columns=[f"dim_{i}" for i in range(centroids.shape[1])])
    aideal_df["cluster_id"] = np.arange(len(aideal_df), dtype=int)
    aideal_df["method"] = "kmeans"
    aideal_df["K"] = int(args.k)

    aideal_path = out_dir / "A_ideal_best.parquet"
    aideal_df.to_parquet(aideal_path, index=False)

    metadata = {
        "input_embeddings": str(input_path),
        "seed": args.seed,
        "pca_dim": args.pca_dim,
        "umap_dim": args.umap_dim,
        "used_umap": used_umap,
        "k": args.k,
        "kmeans_n_init": args.kmeans_n_init,
        "output_files": {
            "pca": str(pca_path),
            "umap": str(umap_path) if used_umap else None,
            "aideal": str(aideal_path),
            "labels": str(out_dir / "kmeans_labels.npy"),
            "centroids": str(out_dir / "kmeans_centroids.npy"),
        },
    }

    with open(out_dir / "archetype_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("[SUCCESS] Archetype artifacts generated.")


if __name__ == "__main__":
    main()
