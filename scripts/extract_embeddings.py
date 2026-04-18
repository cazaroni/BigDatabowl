#!/usr/bin/env python3
# coding: utf-8

"""
Phase 2 — Embedding Extraction
==============================

Extracts one play-level embedding per play from the first available frame.
This script is robust to local/HPC paths and preserves game/play/frame keys.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_DIR = PROJECT_ROOT / "model"

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

try:
    from train_ssl import DynamicEncoder, HIDDEN_DIM, IN_DIM, device, unpack_checkpoint_state
    from dataset_dynamic import DynamicPlayDataset, build_graph_from_frame, PROCESSED_PATH
except ImportError as e:
    raise ImportError("Could not import train/data modules from BigDatabowl/model.") from e


def _first_existing_path(candidates):
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


DATA_PATH = os.getenv("DATA_PATH", PROCESSED_PATH)
_model_candidates = [
    os.getenv("BACKBONE_PATH", "").strip(),
    str(PROJECT_ROOT / "models" / "backbone_ssl.pth"),
    str(PROJECT_ROOT / "models" / "backbone_ssl_final.pth"),
    "/lustre/home/dante/compartido/models/backbone_ssl.pth",
    "/lustre/home/dante/compartido/models/backbone_ssl_final.pth",
]
BACKBONE_PATH = _first_existing_path(_model_candidates)
OUTPUT_PATH = os.getenv("OUTPUT_PATH", str(PROJECT_ROOT / "embeddings_playlevel.parquet"))
ENCODER_TYPE = os.getenv("ENCODER_TYPE", "rgcn").strip().lower()


def main() -> None:
    if BACKBONE_PATH is None:
        print("[CRITICAL] Could not locate a backbone checkpoint. Checked:")
        for c in _model_candidates:
            if c:
                print(f"  - {c}")
        return

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    print(f"[INFO] Loading dataset from: {DATA_PATH}")
    dataset = DynamicPlayDataset(DATA_PATH, seq_len=1)
    print(f"[INFO] Loaded plays: {len(dataset.plays)}")

    print(f"[INFO] Loading backbone model from: {BACKBONE_PATH}")
    encoder = DynamicEncoder(in_dim=IN_DIM, hidden_dim=HIDDEN_DIM, encoder_type=ENCODER_TYPE).to(device)

    state = torch.load(BACKBONE_PATH, map_location=device)
    remapped, metadata = unpack_checkpoint_state(state)
    ckpt_encoder_type = str(metadata.get("encoder_type", "")).lower()
    if ckpt_encoder_type and ckpt_encoder_type != ENCODER_TYPE:
        print(
            f"[WARN] Requested encoder_type={ENCODER_TYPE} but checkpoint metadata says {ckpt_encoder_type}. "
            "Loading may fail if architectures differ."
        )

    encoder.load_state_dict(remapped, strict=False)

    encoder.eval()
    print(f"[INFO] Backbone loaded in EVAL mode with encoder_type={ENCODER_TYPE}.")

    rows = []
    empty_graph_count = 0
    inference_fail_count = 0
    nan_rescue_count = 0

    print("[INFO] Starting embedding extraction...")
    with torch.no_grad():
        for play_data in tqdm(dataset.plays, desc="Extracting", ncols=100):
            game_id = int(play_data["game_id"])
            play_id = int(play_data["play_id"])
            df = play_data["df"]

            first_frame = int(df["frame_id"].min())
            df_frame = df[df["frame_id"] == first_frame]

            emb_np = np.zeros(HIDDEN_DIM, dtype=np.float32)
            graph = build_graph_from_frame(df_frame)

            if graph.num_nodes >= 2 and graph.edge_index.shape[1] > 0:
                try:
                    graph = graph.to(device)
                    node_embs = encoder(graph.x, graph.edge_index, getattr(graph, "edge_type", None), None)
                    if torch.isnan(node_embs).any():
                        nan_rescue_count += 1
                    else:
                        emb_np = node_embs.mean(dim=0).cpu().numpy()
                        if np.isnan(emb_np).any():
                            nan_rescue_count += 1
                            emb_np = np.zeros(HIDDEN_DIM, dtype=np.float32)
                except Exception:
                    inference_fail_count += 1
            else:
                empty_graph_count += 1

            row = {
                "game_id": game_id,
                "play_id": play_id,
                "frame_id": first_frame,
            }
            for dim_idx, val in enumerate(emb_np):
                row[f"dim_{dim_idx}"] = float(val)
            rows.append(row)

    if not rows:
        print("[WARN] No embeddings were extracted. Check data/model paths.")
        return

    df_out = pd.DataFrame(rows)
    df_out.to_parquet(OUTPUT_PATH, index=False)

    zeros = int((df_out["dim_0"] == 0).sum())
    print("\n[SUCCESS] Extraction complete.")
    print(f"[INFO] Total processed plays: {len(df_out)}")
    print(f"[INFO] Embeddings saved to: {OUTPUT_PATH}")
    print(f"[INFO] Zero-rescued embeddings: {zeros}")
    print(f"[INFO] Empty/edgeless graphs: {empty_graph_count}")
    print(f"[INFO] Inference exceptions rescued: {inference_fail_count}")
    print(f"[INFO] NaN outputs rescued: {nan_rescue_count}")


if __name__ == "__main__":
    main()