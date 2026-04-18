#!/usr/bin/env python3
"""Export frame-by-frame DCI/DIS series for selected case-study plays.

Per-frame DCI and DIS are computed using the same geometric spatial proxies
as animation3.py:
  DCI (Coverage Tightness): inverse of mean nearest-neighbor spacing among defenders
      dci = clip(1 - (avg_nn_spacing - 3.0) / 12.0, 0, 1)
  DIS (Structural Integrity): inverse of coefficient of variation of pairwise distances
      dis = clip(1 - (std_pairwise / mean_pairwise), 0, 1)
These use only defender x,y positions from plays_processed.parquet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


@dataclass
class Paths:
    project_root: Path
    workspace_root: Path
    paper_outputs: Path
    selection_log: Path
    tracking_path: Path


def resolve_paths() -> Paths:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    workspace_root = project_root.parent
    paper_outputs = project_root / "paper_outputs"
    return Paths(
        project_root=project_root,
        workspace_root=workspace_root,
        paper_outputs=paper_outputs,
        selection_log=paper_outputs / "case_study_selection_log.txt",
        tracking_path=workspace_root / "plays_processed.parquet",
    )


def parse_selected_plays(selection_log: Path) -> List[Tuple[int, int]]:
    if not selection_log.exists():
        raise FileNotFoundError(f"Selection log not found: {selection_log}")

    pattern = re.compile(r"case_study_(\d+):\s+game_id=(\d+),\s+play_id=(\d+)")
    indexed: List[Tuple[int, int, int]] = []
    for line in selection_log.read_text(encoding="utf-8").splitlines():
        m = pattern.search(line)
        if not m:
            continue
        idx = int(m.group(1))
        gid = int(m.group(2))
        pid = int(m.group(3))
        indexed.append((idx, gid, pid))

    indexed = sorted(indexed, key=lambda t: t[0])
    plays = [(gid, pid) for _, gid, pid in indexed]
    if len(plays) < 3:
        raise ValueError(f"Expected at least 3 selected plays in {selection_log}, found {len(plays)}")
    return plays[:3]


def _calc_dci(defense_xy: np.ndarray) -> float:
    """Geometric DCI: inverse of mean nearest-neighbor spacing (animation3.py formula).
    dci = clip(1 - (avg_nn_spacing - 3.0) / 12.0, 0, 1)
    """
    if len(defense_xy) < 2:
        return 0.5
    nn_dists = []
    for i, pos in enumerate(defense_xy):
        others = np.delete(defense_xy, i, axis=0)
        nn_dists.append(float(np.min(np.linalg.norm(others - pos, axis=1))))
    avg_spacing = float(np.mean(nn_dists))
    return float(np.clip(1.0 - (avg_spacing - 3.0) / 12.0, 0.0, 1.0))


def _calc_dis(defense_xy: np.ndarray) -> float:
    """Geometric DIS: inverse of CV of pairwise distances (animation3.py formula).
    dis = clip(1 - std_pairwise / mean_pairwise, 0, 1)
    """
    if len(defense_xy) < 3:
        return 0.5
    pw = []
    for i in range(len(defense_xy)):
        for j in range(i + 1, len(defense_xy)):
            pw.append(float(np.linalg.norm(defense_xy[i] - defense_xy[j])))
    mean_pw = float(np.mean(pw))
    if mean_pw <= 0:
        return 0.5
    cv = float(np.std(pw)) / mean_pw
    return float(np.clip(1.0 - cv, 0.0, 1.0))


def compute_frame_metrics(paths: Paths, game_id: int, play_id: int) -> pd.DataFrame:
    """Compute per-frame DCI/DIS for one play using defender x,y positions.

    Uses the same geometric proxies as animation3.py:
      DCI = clip(1 - (avg_nn_spacing - 3.0) / 12.0, 0, 1)
      DIS = clip(1 - cv_pairwise, 0, 1)
    """
    if not paths.tracking_path.exists():
        raise FileNotFoundError(f"Tracking source not found: {paths.tracking_path}")

    tracking = pd.read_parquet(
        paths.tracking_path,
        filters=[("game_id", "==", int(game_id)), ("play_id", "==", int(play_id))],
    )
    if tracking.empty:
        raise ValueError(f"No tracking rows for game_id={game_id}, play_id={play_id}")

    if "player_side" in tracking.columns:
        defense = tracking[tracking["player_side"].astype(str).str.lower() == "defense"].copy()
    else:
        defense = tracking.copy()

    for col in ("x", "y"):
        defense[col] = pd.to_numeric(defense[col], errors="coerce").fillna(0.0)

    out_rows = []
    for frame_id, frame_df in defense.groupby("frame_id"):
        xy = frame_df[["x", "y"]].to_numpy(dtype=float)
        dci = _calc_dci(xy)
        dis = _calc_dis(xy)
        out_rows.append({
            "frameId": int(frame_id),
            "dci": round(dci, 6),
            "dis": round(dis, 6),
            "play_id": int(play_id),
            "game_id": int(game_id),
        })

    return pd.DataFrame(out_rows).sort_values("frameId").reset_index(drop=True)


def main() -> None:
    paths = resolve_paths()
    plays = parse_selected_plays(paths.selection_log)
    print(f"Using tracking source: {paths.tracking_path}")
    print(f"Using geometric DCI/DIS formulas from animation3.py")

    for idx, (gid, pid) in enumerate(plays, start=1):
        series = compute_frame_metrics(paths, gid, pid)
        out_file = paths.paper_outputs / f"case_study_{idx}_dci_dis.csv"
        series.to_csv(out_file, index=False)
        print(f"Wrote {out_file} ({len(series)} frames) for game_id={gid}, play_id={pid}")


if __name__ == "__main__":
    main()
