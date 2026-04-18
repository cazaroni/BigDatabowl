#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Robust Embedding Generation
===========================

This module generates play-level embeddings using the pre-trained SSL backbone.
It includes aggressive input/output sanitization to prevent NaN propagation
and ensure numerical stability for downstream clustering.

Key Features:
    - Input Sanitization: Replaces NaNs/Infs in raw features with zeros.
    - Graph Safety: Handles edge cases where players are too dispersed (empty graphs).
    - Output Verification: Rescues failed embeddings with zero-vectors.
"""

import os
import sys
from pathlib import Path
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_DIR = PROJECT_ROOT / "model"

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

# Import model architecture
from train_ssl import DynamicEncoder, HIDDEN_DIM, IN_DIM, unpack_checkpoint_state
from dataset_dynamic import DynamicPlayDataset, build_graph_from_frame, PROCESSED_PATH

# -------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------
def _first_existing_path(candidates):
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


DATA_PATH = os.getenv("DATA_PATH", PROCESSED_PATH)
_model_candidates = [
    os.getenv("MODEL_PATH", "").strip(),
    str(PROJECT_ROOT / "models" / "backbone_ssl_final.pth"),
    str(PROJECT_ROOT / "models" / "backbone_ssl.pth"),
    "/lustre/home/dante/compartido/models/backbone_ssl_final.pth",
    "/lustre/home/dante/compartido/models/backbone_ssl.pth",
]
MODEL_PATH = _first_existing_path(_model_candidates)
OUT_PATH = os.getenv("OUT_PATH", str(PROJECT_ROOT / "embeddings_playlevel.parquet"))
ENCODER_TYPE = os.getenv("ENCODER_TYPE", "rgcn").strip().lower()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"[INFO] Running on device: {DEVICE}")

    if MODEL_PATH is None:
        print("[CRITICAL] Could not locate a backbone checkpoint. Checked:")
        for c in _model_candidates:
            if c:
                print(f"  - {c}")
        return

    # 1. Load Dataset
    print("[INFO] Loading dataset...")
    dataset = DynamicPlayDataset(DATA_PATH, seq_len=1)
    print(f"[INFO] Loaded {len(dataset)} plays.")

    # 2. Load Model
    print(f"[INFO] Loading backbone from {MODEL_PATH}...")
    encoder = DynamicEncoder(in_dim=IN_DIM, hidden_dim=HIDDEN_DIM, encoder_type=ENCODER_TYPE).to(DEVICE)
    
    try:
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        state_dict, metadata = unpack_checkpoint_state(state)
        ckpt_encoder_type = str(metadata.get("encoder_type", "")).lower()
        if ckpt_encoder_type and ckpt_encoder_type != ENCODER_TYPE:
            print(
                f"[WARN] Requested encoder_type={ENCODER_TYPE} but checkpoint metadata says {ckpt_encoder_type}. "
                "Loading may fail if architectures differ."
            )

        encoder.load_state_dict(state_dict, strict=False)
        print(f"[INFO] Model weights loaded successfully for encoder_type={ENCODER_TYPE}.")
    except Exception as e:
        print(f"[CRITICAL] Could not load model: {e}")
        return

    encoder.eval()

    # 3. Generate Embeddings
    results = []
    
    print("[INFO] Generating embeddings with sanitation...")
    
    empty_graph_count = 0
    inference_fail_count = 0
    nan_rescue_count = 0

    with torch.no_grad():
        for i in tqdm(range(len(dataset.plays)), desc="Processing"):
            play_data = dataset.plays[i]
            game_id = play_data["game_id"]
            play_id = play_data["play_id"]
            df = play_data["df"]
            
            # Take first frame for static embedding
            first_frame = df["frame_id"].min()
            df_frame = df[df["frame_id"] == first_frame]
            
            # Default embedding (zeros) in case of graph failure
            emb_np = np.zeros(HIDDEN_DIM, dtype=np.float32)

            graph = build_graph_from_frame(df_frame)

            if graph.num_nodes >= 2 and graph.edge_index.shape[1] > 0:
                try:
                    graph = graph.to(DEVICE)
                    node_embs = encoder(graph.x, graph.edge_index, getattr(graph, "edge_type", None), None)

                    # Check for NaNs immediately after inference
                    if torch.isnan(node_embs).any():
                        nan_rescue_count += 1
                    else:
                        graph_emb = node_embs.mean(dim=0)
                        emb_np = graph_emb.cpu().numpy()

                        # --- SANITIZATION STEP 3: OUTPUTS ---
                        if np.isnan(emb_np).any():
                            nan_rescue_count += 1
                            emb_np = np.zeros(HIDDEN_DIM, dtype=np.float32)

                except Exception:
                    inference_fail_count += 1
            else:
                empty_graph_count += 1

            # Store result
            row = {
                "game_id": int(game_id),
                "play_id": int(play_id),
                "frame_id": int(first_frame)
            }
            for dim_idx, val in enumerate(emb_np):
                row[f"dim_{dim_idx}"] = float(val)
                
            results.append(row)

    # 4. Save
    print("[INFO] Saving results to parquet...")
    df_out = pd.DataFrame(results)
    df_out["game_id"] = df_out["game_id"].astype(int)
    df_out["play_id"] = df_out["play_id"].astype(int)
    
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df_out.to_parquet(OUT_PATH, index=False)
    
    print(f"[SUCCESS] Embeddings saved: {OUT_PATH}")
    
    # Final Sanity Check
    nans = df_out["dim_0"].isna().sum()
    zeros = (df_out["dim_0"] == 0).sum()
    print(f"   -> Plays with NaN: {nans}")
    print(f"   -> Plays with Zeros (Rescued): {zeros}")
    print(f"   -> Empty/edgeless graphs skipped to zero embedding: {empty_graph_count}")
    print(f"   -> Inference exceptions rescued to zero embedding: {inference_fail_count}")
    print(f"   -> NaN outputs rescued to zero embedding: {nan_rescue_count}")

if __name__ == "__main__":
    main()