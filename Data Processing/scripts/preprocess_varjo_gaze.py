#!/usr/bin/env python3
"""Preprocess Varjo gaze logs and align them with interaction page timeline.

For each session:
1. Load raw Varjo gaze CSV (raw_data/session_*/<id>.csv, e.g. 001.csv).
2. Load processed interaction timeline (pre_processed_data/session_*/interactions_preprocessed.csv).
3. Use started and end_game timestamps as hard trimming bounds.
4. Label each gaze row with page, charging_tag, ai_assitant.
5. Exclude started/end_game as page labels.
6. Fill unlabeled in-range gaps as driving.
7. Write output to pre_processed_data/session_*/varjo_gaze_preprocessed.csv.

raw_data is never modified.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


NS_PER_MS = 1_000_000
RESTING_PRE_ROLL_MS = 120_000


@dataclass
class RoiBoundaries:
    left: float
    right: float
    bottom: float
    top: float
    x1: float
    x2: float
    x3: float
    y_split_last: float
    last_top_label: str
    last_bottom_label: str


def find_session_dirs(raw_data_dir: Path) -> Iterable[Path]:
    for p in sorted(raw_data_dir.iterdir()):
        if p.is_dir() and p.name.startswith("session_"):
            yield p


def _find_varjo_csv(session_dir: Path) -> Path | None:
    """Locate the Varjo gaze CSV for one session.

    Preferred naming is <session_id>.csv (e.g. 001.csv). Older
    varjo_gaze_output_*.csv files are still accepted as fallback.
    """
    session_suffix = session_dir.name.rsplit("_", 1)[-1]
    if session_suffix.isdigit():
        preferred = session_dir / f"{session_suffix}.csv"
        if preferred.exists():
            return preferred

    legacy_files = sorted(session_dir.glob("varjo_gaze_output_*.csv"))
    if legacy_files:
        return legacy_files[0]

    return None


def _load_interaction_timeline(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing interactions preprocessed file: {path}")

    df = pd.read_csv(path)
    required = {
        "page",
        "start_timestamp_unix_ms",
        "end_timestamp_unix_ms",
        "charging_tag",
        "ai_assitant",
    }
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")

    df = df.copy()
    df["page"] = df["page"].fillna("").astype(str).str.strip().str.lower()
    df["start_timestamp_unix_ms"] = pd.to_numeric(df["start_timestamp_unix_ms"], errors="coerce")
    df["end_timestamp_unix_ms"] = pd.to_numeric(df["end_timestamp_unix_ms"], errors="coerce")
    df["charging_tag"] = df["charging_tag"].fillna("").astype(str)
    df["ai_assitant"] = (
        df["ai_assitant"].fillna(False).astype(str).str.lower().map({"true": True, "false": False})
    )
    df["ai_assitant"] = df["ai_assitant"].fillna(False)

    return df.sort_values("start_timestamp_unix_ms", kind="mergesort").reset_index(drop=True)


def _resolve_bounds(interactions: pd.DataFrame) -> tuple[int, int]:
    started = interactions.loc[
        interactions["page"] == "started", "start_timestamp_unix_ms"
    ].dropna()
    end_game = interactions.loc[
        interactions["page"] == "end_game", "start_timestamp_unix_ms"
    ].dropna()

    if started.empty:
        start_ms = int(interactions["start_timestamp_unix_ms"].dropna().min())
    else:
        start_ms = int(started.iloc[0])

    if end_game.empty:
        end_ms = int(interactions["start_timestamp_unix_ms"].dropna().max())
    else:
        end_ms = int(end_game.iloc[-1])

    if end_ms < start_ms:
        raise ValueError("Invalid bounds: end before start")

    return start_ms, end_ms


def _estimate_rect_from_points(
    x: np.ndarray,
    y: np.ndarray,
    aspect: float,
    spread_quantile: float,
) -> tuple[float, float, float, float]:
    finite_mask = np.isfinite(x) & np.isfinite(y)
    x = x[finite_mask]
    y = y[finite_mask]
    if x.size == 0 or y.size == 0:
        # Fallback rectangle when no valid projected points are available.
        return 0.0, 0.0, 0.05, 0.05

    cx = float(np.nanmedian(x))
    cy = float(np.nanmedian(y))

    dx = np.abs(x - cx)
    dy = np.abs(y - cy)
    half_w_data = float(np.nanquantile(dx, spread_quantile))
    half_h_data = float(np.nanquantile(dy, spread_quantile))

    if not np.isfinite(half_w_data) or half_w_data <= 0:
        half_w_data = 0.05
    if not np.isfinite(half_h_data) or half_h_data <= 0:
        half_h_data = 0.05

    area_data = half_w_data * half_h_data
    half_h = np.sqrt(area_data / max(aspect, 1e-6))
    half_w = aspect * half_h
    return cx, cy, float(half_w), float(half_h)


def _build_roi_boundaries(
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    ai_used: bool,
    roi_margin: float,
) -> RoiBoundaries:
    scale = 1.0 + max(0.0, roi_margin)
    hw = half_w * scale
    hh = half_h * scale

    left = cx - hw
    right = cx + hw
    bottom = cy - hh
    top = cy + hh

    full_w = right - left
    full_h = top - bottom

    x1 = left + full_w * (3.0 / 13.0)
    x2 = left + full_w * (6.0 / 13.0)
    x3 = left + full_w * (9.0 / 13.0)

    y_split_last = top - full_h * (1.0 / 4.0)
    last_top_label = "Battery/Enter Points"
    last_bottom_label = "AI" if ai_used else "Enter Points"

    return RoiBoundaries(
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        x1=x1,
        x2=x2,
        x3=x3,
        y_split_last=y_split_last,
        last_top_label=last_top_label,
        last_bottom_label=last_bottom_label,
    )


def _classify_aoi(x: float, y: float, roi: RoiBoundaries) -> str:
    if x < roi.left or x > roi.right or y < roi.bottom or y > roi.top:
        return ""
    if x < roi.x1:
        return "Kiosk 1"
    if x < roi.x2:
        return "Kiosk 2"
    if x < roi.x3:
        return "Kiosk 3"
    if y >= roi.y_split_last:
        return roi.last_top_label
    return roi.last_bottom_label


def _projected_series(df: pd.DataFrame, col_name: str) -> pd.Series:
    """Return one numeric series even if duplicate columns resolve to a DataFrame."""
    values = df.get(col_name)
    if values is None:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    # pandas returns a DataFrame when duplicate column names exist.
    if isinstance(values, pd.DataFrame):
        if values.shape[1] == 0:
            return pd.Series(np.nan, index=df.index, dtype="float64")
        numeric_cols = [pd.to_numeric(values.iloc[:, i], errors="coerce") for i in range(values.shape[1])]
        stacked = pd.concat(numeric_cols, axis=1)
        # Use first non-null value across duplicate columns on each row.
        return stacked.bfill(axis=1).iloc[:, 0]

    return pd.to_numeric(values, errors="coerce")


def _annotate_station_aoi(
    gaze: pd.DataFrame,
    interactions: pd.DataFrame,
    aspect: float = 2.15,
    spread_quantile: float = 0.90,
    roi_margin: float = 0.30,
) -> pd.DataFrame:
    out = gaze.copy()
    out["aoi"] = ""

    station_rows = interactions[
        interactions["page"].isin(["station", "station_ai_assitant"])
    ].copy()
    if station_rows.empty:
        return out

    # Build projected point columns from binocular average if available.
    lx = _projected_series(out, "left_projected_x")
    ly = _projected_series(out, "left_projected_y")
    rx = _projected_series(out, "right_projected_x")
    ry = _projected_series(out, "right_projected_y")
    out["_proj_x"] = np.where(lx.notna() & rx.notna(), (lx + rx) / 2.0, lx.fillna(rx))
    out["_proj_y"] = np.where(ly.notna() & ry.notna(), (ly + ry) / 2.0, ly.fillna(ry))

    ts = pd.to_numeric(out["_ts_ms"], errors="coerce")
    out_valid = out[ts.notna()].copy()

    for _, row in station_rows.iterrows():
        s = row.get("start_timestamp_unix_ms")
        e = row.get("end_timestamp_unix_ms")
        if pd.isna(s) or pd.isna(e):
            continue
        s = int(s)
        e = int(e)
        if e < s:
            s, e = e, s

        window_mask = (out_valid["_ts_ms"] >= s) & (out_valid["_ts_ms"] < e)
        window = out_valid.loc[window_mask].copy()
        window = window[window["_proj_x"].notna() & window["_proj_y"].notna()].copy()
        finite_window = np.isfinite(window["_proj_x"].to_numpy(dtype=float)) & np.isfinite(
            window["_proj_y"].to_numpy(dtype=float)
        )
        window = window.loc[finite_window].copy()
        if window.empty:
            continue

        x = window["_proj_x"].to_numpy(dtype=float)
        y = window["_proj_y"].to_numpy(dtype=float)
        cx, cy, half_w, half_h = _estimate_rect_from_points(x, y, aspect, spread_quantile)

        is_station_ai = str(row.get("page", "")).strip().lower() == "station_ai_assitant"
        roi = _build_roi_boundaries(
            cx=cx,
            cy=cy,
            half_w=half_w,
            half_h=half_h,
            ai_used=is_station_ai,
            roi_margin=roi_margin,
        )

        # In station page, bottom-right region must stay Enter Points (never AI).
        if not is_station_ai:
            roi.last_bottom_label = "Enter Points"

        labels = [
            _classify_aoi(px, py, roi)
            for px, py in zip(window["_proj_x"].to_numpy(dtype=float), window["_proj_y"].to_numpy(dtype=float))
        ]
        out.loc[window.index, "aoi"] = labels

    out = out.drop(columns=[c for c in ["_proj_x", "_proj_y"] if c in out.columns])
    return out


def preprocess_varjo_session(varjo_csv: Path, interactions_csv: Path, output_csv: Path) -> None:
    gaze = pd.read_csv(varjo_csv, low_memory=False)
    if "relative_to_unix_epoch_timestamp" not in gaze.columns:
        raise ValueError(
            f"Column relative_to_unix_epoch_timestamp not found in {varjo_csv}"
        )

    interactions = _load_interaction_timeline(interactions_csv)
    start_ms, end_ms = _resolve_bounds(interactions)

    gaze = gaze.copy()
    gaze["_ts_ns"] = pd.to_numeric(
        gaze["relative_to_unix_epoch_timestamp"], errors="coerce"
    )
    gaze = gaze[gaze["_ts_ns"].notna()].copy()
    gaze["_ts_ms"] = (gaze["_ts_ns"] // NS_PER_MS).astype("int64")

    pre_roll_start_ms = start_ms - RESTING_PRE_ROLL_MS

    # Keep two minutes before gameplay start and mark it as resting later.
    gaze = gaze[(gaze["_ts_ms"] >= pre_roll_start_ms) & (gaze["_ts_ms"] <= end_ms)].copy()
    gaze = gaze.sort_values("_ts_ms", kind="mergesort").reset_index(drop=True)

    # Build page intervals excluding boundary pages (started/end_game).
    pages = interactions[~interactions["page"].isin(["started", "end_game"])].copy()
    pages = pages[["start_timestamp_unix_ms", "end_timestamp_unix_ms", "page", "charging_tag", "ai_assitant"]]
    pages = pages.rename(
        columns={
            "start_timestamp_unix_ms": "_start_ms",
            "end_timestamp_unix_ms": "_end_ms",
            "ai_assitant": "_page_ai_assitant",
        }
    )
    pages = pages.sort_values("_start_ms", kind="mergesort").reset_index(drop=True)

    if pages.empty:
        # No page timeline available: everything in bounds is driving.
        gaze["page"] = "driving"
        gaze["charging_tag"] = ""
        gaze["ai_assitant"] = ""
    else:
        # Candidate label from latest page start before gaze timestamp.
        labeled = pd.merge_asof(
            gaze,
            pages,
            left_on="_ts_ms",
            right_on="_start_ms",
            direction="backward",
            allow_exact_matches=True,
        )

        # Valid if inside interval [start, end). If end is NaN, treat as open-ended.
        valid = labeled["_start_ms"].notna() & (
            labeled["_end_ms"].isna() | (labeled["_ts_ms"] < labeled["_end_ms"])
        )

        # Separate state timeline to preserve ai_assitant status in gap regions.
        state = interactions[["start_timestamp_unix_ms", "ai_assitant"]].copy()
        state = state.rename(columns={"start_timestamp_unix_ms": "_state_start_ms"})
        state = state.sort_values("_state_start_ms", kind="mergesort").reset_index(drop=True)

        state_asof = pd.merge_asof(
            labeled[["_ts_ms"]],
            state,
            left_on="_ts_ms",
            right_on="_state_start_ms",
            direction="backward",
            allow_exact_matches=True,
        )
        state_ai = state_asof["ai_assitant"].fillna(False).astype(bool)

        labeled["page"] = labeled["page"].where(valid, "driving")
        labeled["charging_tag"] = labeled["charging_tag"].where(valid, "")
        labeled["ai_assitant"] = labeled["_page_ai_assitant"].where(valid, state_ai)
        labeled["ai_assitant"] = labeled["ai_assitant"].fillna(False).astype(bool)
        labeled["ai_assitant"] = labeled["ai_assitant"].where(labeled["page"] != "driving", "")

        in_resting = labeled["_ts_ms"] < start_ms
        labeled.loc[in_resting, "page"] = "resting"
        labeled.loc[in_resting, "charging_tag"] = ""
        labeled.loc[in_resting, "ai_assitant"] = ""

        gaze = labeled

    gaze = _annotate_station_aoi(
        gaze,
        interactions,
        aspect=2.15,
        spread_quantile=0.90,
        roi_margin=0.30,
    )

    # Keep original columns plus requested 3 columns.
    gaze = gaze.drop(
        columns=[
            c
            for c in [
                "_ts_ns",
                "_ts_ms",
                "_start_ms",
                "_end_ms",
                "_page_ai_assitant",
                "_state_start_ms",
            ]
            if c in gaze.columns
        ]
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    gaze.to_csv(output_csv, index=False)


def process_all_sessions(raw_data_dir: Path, preprocessed_dir: Path) -> None:
    sessions = list(find_session_dirs(raw_data_dir))
    if not sessions:
        raise FileNotFoundError(f"No session_* folders found in {raw_data_dir}")

    for session_dir in sessions:
        varjo_csv = _find_varjo_csv(session_dir)
        if varjo_csv is None:
            print(f"[SKIP] No varjo gaze CSV in {session_dir.name}")
            continue

        interactions_csv = preprocessed_dir / session_dir.name / "interactions_preprocessed.csv"
        output_csv = preprocessed_dir / session_dir.name / "varjo_gaze_preprocessed.csv"

        try:
            preprocess_varjo_session(varjo_csv, interactions_csv, output_csv)
            print(f"[OK] {session_dir.name} -> {output_csv}")
        except PermissionError:
            print(f"[SKIP] Permission denied (file open?): {output_csv}")
        except Exception as exc:
            print(f"[SKIP] {session_dir.name}: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess Varjo gaze logs by session")
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=Path("raw_data"),
        help="Path to raw_data directory (default: raw_data)",
    )
    parser.add_argument(
        "--preprocessed-dir",
        type=Path,
        default=Path("pre_processed_data"),
        help="Path to pre_processed_data directory (default: pre_processed_data)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_all_sessions(args.raw_data_dir, args.preprocessed_dir)


if __name__ == "__main__":
    main()
