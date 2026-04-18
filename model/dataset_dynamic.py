#!/usr/bin/env python
# coding: utf-8

"""
Shared Module — Dynamic Dataset & Graph Builder
===============================================

This module provides the core infrastructure for loading NFL tracking data and 
converting it into graph structures suitable for Geometric Deep Learning.

Key Components:
1.  DynamicPlayDataset: Loads play data and serves frame pairs (t, t+1).
2.  dynamic_collate: Handles batching of variable-size graphs.
3.  build_graphs_from_batch: Converts raw tensors into PyG Data objects with 
    spatial edges defined by a distance threshold.
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch_geometric.data import Data

# -----------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------

_LOCAL_PROCESSED_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "plays_processed.parquet"))
PROCESSED_PATH = _LOCAL_PROCESSED_PATH if os.path.exists(_LOCAL_PROCESSED_PATH) else "/lustre/proyectos/p037/datasets/processed/plays_processed.parquet"

BATCH_SIZE = 8
NUM_WORKERS = 4
FEATURE_COLS = ["x", "y", "s", "a", "o", "dir"]
KEY_COLS = ["game_id", "play_id", "frame_id", "nfl_id"]
SIDE_TO_CODE = {"defense": 0, "offense": 1}
UNKNOWN_SIDE_CODE = -1

# Fixed Seeds
torch.manual_seed(42)
np.random.seed(42)


# -----------------------------------------------------------
# HELPERS
# -----------------------------------------------------------

def deduplicate_tracking_rows(df):
    """Keep the most complete row for each (game, play, frame, player) key."""
    if not df.duplicated(KEY_COLS).any():
        return df.copy()

    quality_cols = [col for col in ["player_position", "player_side", *FEATURE_COLS] if col in df.columns]
    if quality_cols:
        row_quality = df[quality_cols].notna().sum(axis=1)
    else:
        row_quality = pd.Series(0, index=df.index)

    cleaned = (
        df.assign(_row_quality=row_quality)
        .sort_values(KEY_COLS + ["_row_quality"], ascending=[True, True, True, True, False], kind="mergesort")
        .drop_duplicates(subset=KEY_COLS, keep="first")
        .drop(columns="_row_quality")
        .reset_index(drop=True)
    )
    return cleaned


def encode_player_side(value):
    if pd.isna(value):
        return UNKNOWN_SIDE_CODE
    key = str(value).strip().lower()
    return SIDE_TO_CODE.get(key, UNKNOWN_SIDE_CODE)


def build_edge_types(node_side, edge_index):
    """Encode directed relations using offense/defense membership."""
    if node_side is None or edge_index.numel() == 0:
        return torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)

    src_side = node_side[edge_index[0]]
    dst_side = node_side[edge_index[1]]
    edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)

    valid = (src_side >= 0) & (dst_side >= 0)
    edge_type[valid & (src_side == 0) & (dst_side == 0)] = 0  # defense -> defense
    edge_type[valid & (src_side == 1) & (dst_side == 1)] = 1  # offense -> offense
    edge_type[valid & (src_side == 0) & (dst_side == 1)] = 2  # defense -> offense
    edge_type[valid & (src_side == 1) & (dst_side == 0)] = 3  # offense -> defense

    return edge_type


def build_graph_from_frame(df_frame, max_distance=10.0):
    """Convert a single frame DataFrame into a PyG graph with relation-aware edges."""
    df_frame = deduplicate_tracking_rows(df_frame)
    df_frame = df_frame.dropna(subset=["nfl_id"])

    if df_frame.empty:
        return Data(x=torch.empty((0, len(FEATURE_COLS))), edge_index=torch.empty((2, 0), dtype=torch.long), edge_type=torch.empty((0,), dtype=torch.long), num_nodes=0)

    nfl_ids = sorted(int(nid) for nid in df_frame["nfl_id"].dropna().unique())
    id_map = {nid: i for i, nid in enumerate(nfl_ids)}

    x_valid = np.zeros((len(nfl_ids), len(FEATURE_COLS)), dtype=np.float32)
    node_side = np.full((len(nfl_ids),), UNKNOWN_SIDE_CODE, dtype=np.int64)

    rows = df_frame.drop_duplicates(subset=["nfl_id"], keep="first")
    for _, row in rows.iterrows():
        nid = row["nfl_id"]
        if pd.isna(nid):
            continue
        idx = id_map[int(nid)]
        values = row[FEATURE_COLS].to_numpy(dtype=np.float32, copy=True)
        x_valid[idx] = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        node_side[idx] = encode_player_side(row.get("player_side"))

    x_tensor = torch.tensor(x_valid, dtype=torch.float32)
    side_tensor = torch.tensor(node_side, dtype=torch.long)
    if x_tensor.size(0) <= 1:
        data = Data(x=x_tensor, edge_index=torch.empty((2, 0), dtype=torch.long), edge_type=torch.empty((0,), dtype=torch.long), num_nodes=x_tensor.size(0))
        data.node_side = side_tensor
        return data

    pos = x_tensor[:, :2]
    dist = torch.cdist(pos, pos, p=2)
    edge_index = (dist < max_distance).nonzero(as_tuple=False).T
    mask = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, mask]
    edge_type = build_edge_types(side_tensor, edge_index)

    data = Data(
        x=x_tensor,
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=x_tensor.size(0),
    )
    data.node_side = side_tensor
    return data


# -----------------------------------------------------------
# DATASET CLASS
# -----------------------------------------------------------

class DynamicPlayDataset(Dataset):
    """
    PyTorch Dataset that dynamically serves frame pairs (X_t, X_t+1) for SSL.
    """
    def __init__(self, parquet_path, seq_len=2):
        super().__init__()
        self.seq_len = seq_len
        print(f"[INFO] Loading processed dataset from {parquet_path}...", flush=True)
        self.data = deduplicate_tracking_rows(pd.read_parquet(parquet_path))

        # Validation
        required_cols = ["game_id", "play_id", "frame_id", "nfl_id", "x", "y", "s", "a", "o", "dir"]
        missing = [c for c in required_cols if c not in self.data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Group by Play
        self.plays = []
        for (gid, pid), df in tqdm(self.data.groupby(["game_id", "play_id"]), desc="Grouping plays"):
            frames = sorted(df["frame_id"].unique())
            self.plays.append({
                "game_id": gid,
                "play_id": pid,
                "frames": frames,
                "df": df
            })

        print(f"Total plays loaded: {len(self.plays)}")

    def __len__(self):
        return len(self.plays)

    def __getitem__(self, idx):
        play = self.plays[idx]
        df = play["df"]
        frames = play["frames"]

        if len(frames) < self.seq_len:
            return None, None, None, None

        # Random frame selection
        t = np.random.randint(0, len(frames) - 1)
        f_t, f_tp1 = frames[t], frames[t + 1]

        # ID Mapping
        nfl_ids = sorted(int(nid) for nid in df["nfl_id"].dropna().unique())
        id_map = {nid: i for i, nid in enumerate(nfl_ids)}

        # Filter Frames
        df_t = df[df["frame_id"] == f_t].copy()
        df_tp1 = df[df["frame_id"] == f_tp1].copy()

        # Padding / Matrix construction
        def fill_players(df_frame):
            mat = np.zeros((len(nfl_ids), len(FEATURE_COLS)), dtype=np.float32)
            side = np.full((len(nfl_ids),), UNKNOWN_SIDE_CODE, dtype=np.int64)
            frame_rows = df_frame.dropna(subset=["nfl_id"]).drop_duplicates(subset=["nfl_id"], keep="first")
            for _, row in frame_rows.iterrows():
                nid = row["nfl_id"]
                i = id_map[int(nid)]
                values = row[FEATURE_COLS].to_numpy(dtype=np.float32, copy=True)
                mat[i] = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
                side[i] = encode_player_side(row.get("player_side"))
            return mat, side

        X_t, side_t = fill_players(df_t)
        X_tp1, side_tp1 = fill_players(df_tp1)

        return (
            torch.tensor(X_t),
            torch.tensor(X_tp1),
            torch.tensor(side_t, dtype=torch.long),
            torch.tensor(side_tp1, dtype=torch.long),
        )


# -----------------------------------------------------------
# COLLATE FUNCTION
# -----------------------------------------------------------

def dynamic_collate(batch):
    """Batches plays with different numbers of players."""
    valid_batch = [item for item in batch if item[0] is not None and item[1] is not None]
    if not valid_batch:
        return None, None, None, None

    has_side = len(valid_batch[0]) >= 4
    if has_side:
        X_t_batch, X_tp1_batch, side_t_batch, side_tp1_batch = zip(*valid_batch)
    else:
        X_t_batch, X_tp1_batch = zip(*valid_batch)
        side_t_batch = side_tp1_batch = None
    max_players = max(x.shape[0] for x in X_t_batch)

    def pad_tensor(t, target_n, pad_value=0):
        pad_n = target_n - t.shape[0]
        if pad_n > 0:
            pad_shape = (pad_n,) + tuple(t.shape[1:])
            pad = torch.full(pad_shape, pad_value, dtype=t.dtype)
            return torch.cat([t, pad], dim=0)
        return t

    X_t_padded = torch.stack([pad_tensor(t, max_players) for t in X_t_batch])
    X_tp1_padded = torch.stack([pad_tensor(t, max_players) for t in X_tp1_batch])

    if not has_side:
        return X_t_padded, X_tp1_padded

    side_t_padded = torch.stack([pad_tensor(t, max_players, pad_value=UNKNOWN_SIDE_CODE) for t in side_t_batch])
    side_tp1_padded = torch.stack([pad_tensor(t, max_players, pad_value=UNKNOWN_SIDE_CODE) for t in side_tp1_batch])

    return X_t_padded, X_tp1_padded, side_t_padded, side_tp1_padded


# -----------------------------------------------------------
# DATALOADER FACTORY
# -----------------------------------------------------------

def get_dataloader(parquet_path=PROCESSED_PATH, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=True):
    dataset = DynamicPlayDataset(parquet_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        collate_fn=dynamic_collate,
    )


# Legacy globals (opt-in) to avoid heavy side effects on import.
dataset = None
dataloader = None
if os.getenv("DATASET_DYNAMIC_EAGER", "0") == "1":
    dataset = DynamicPlayDataset(PROCESSED_PATH)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle=True,
        collate_fn=dynamic_collate,
    )


# -----------------------------------------------------------
# GRAPH BUILDER
# -----------------------------------------------------------

def build_graphs_from_batch(X_batch, side_batch=None, max_distance=10.0):
    """
    Converts batch tensor [B, N, F] -> List of PyG Data objects.
    Edges are created based on Euclidean distance < max_distance.
    """
    graphs = []
    if X_batch is None:
        return graphs

    B, N, F = X_batch.shape

    for b in range(B):
        x = X_batch[b]
        node_side = side_batch[b] if side_batch is not None else None
        
        # Remove padding (zero rows)
        valid_mask = (x.abs().sum(dim=1) > 0)
        x_valid = x[valid_mask]
        if node_side is not None:
            node_side = node_side[valid_mask]
        num_nodes = x_valid.size(0)

        if num_nodes <= 1:
            continue

        # Distance Matrix
        pos = x_valid[:, :2]
        dist = torch.cdist(pos, pos, p=2)

        # Edge Creation
        edge_index = (dist < max_distance).nonzero(as_tuple=False).T
        mask = edge_index[0] != edge_index[1] # Remove self-loops
        edge_index = edge_index[:, mask]

        edge_type = build_edge_types(node_side, edge_index)

        data = Data(
            x=x_valid,
            edge_index=edge_index,
            edge_type=edge_type,
            num_nodes=num_nodes
        )
        if node_side is not None:
            data.node_side = node_side
        graphs.append(data)

    return graphs