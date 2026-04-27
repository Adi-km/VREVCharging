
"""Plot station-visit gaze points with an estimated UI boundary overlay.

The script uses station windows from interactions_preprocessed.csv and gaze points
from varjo_gaze_preprocessed.csv. It opens one figure per station visit so each
visit can be inspected clearly.

UI boundary estimation strategy:
1. Compute a robust gaze center (median projected x/y) for the visit.
2. Estimate projected spread from robust quantiles of gaze points.
3. Enforce an aspect ratio inferred from user-provided Width setting.

This is a practical approximation for Anchor=room sessions with small head
motion while seated.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NS_PER_MS = 1_000_000.0


@dataclass
class UiSizeEstimate:
    short_side_m: float
    long_side_m: float

    @property
    def aspect(self) -> float:
        if self.short_side_m <= 0:
            return 1.0
        return self.long_side_m / self.short_side_m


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot station-visit gaze with estimated UI boundary"
    )
    parser.add_argument(
        "--session-dir",
        type=Path,
        default=None,
        help="Path to one pre_processed_data/session_* folder",
    )
    parser.add_argument(
        "--preprocessed-dir",
        type=Path,
        default=Path("pre_processed_data"),
        help="Root pre_processed_data directory for processing all sessions",
    )
    parser.add_argument(
        "--width-setting",
        type=float,
        default=4.0,
        help="BeamNG VR UI Width setting (default: 4.0)",
    )
    parser.add_argument(
        "--depth-setting",
        type=float,
        default=2.0,
        help="BeamNG VR UI Depth setting in meters (default: 2.0)",
    )
    parser.add_argument(
        "--page-name",
        type=str,
        default="station",
        help="Interaction page name to treat as station visit (default: station)",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.90,
        help="Quantile for robust projected spread (default: 0.90)",
    )
    parser.add_argument(
        "--roi-margin",
        type=float,
        default=0.30,
        help="ROI boundary expansion ratio outside estimated UI boundary (default: 0.30)",
    )
    return parser.parse_args()


def infer_ui_size_m(width_setting: float) -> UiSizeEstimate:
    # Linear approximation inferred from user measurements:
    # width=3 -> ~1.1 x 2.0 m, width=5 -> ~1.9 x 3.3 m.
    short_side_m = max(0.05, 0.4 * width_setting - 0.1)
    long_side_m = max(0.05, 0.65 * width_setting + 0.05)
    if long_side_m < short_side_m:
        short_side_m, long_side_m = long_side_m, short_side_m
    return UiSizeEstimate(short_side_m=short_side_m, long_side_m=long_side_m)


def load_session_data(session_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    gaze_path = session_dir / "varjo_gaze_preprocessed.csv"
    interactions_path = session_dir / "interactions_preprocessed.csv"
    if not gaze_path.exists():
        raise FileNotFoundError(f"Missing file: {gaze_path}")
    if not interactions_path.exists():
        raise FileNotFoundError(f"Missing file: {interactions_path}")

    gaze = pd.read_csv(gaze_path, low_memory=False)
    interactions = pd.read_csv(interactions_path)
    return gaze, interactions


def list_session_dirs(preprocessed_dir: Path) -> list[Path]:
    if not preprocessed_dir.exists():
        return []
    return sorted(
        [
            p
            for p in preprocessed_dir.iterdir()
            if p.is_dir() and p.name.startswith("session_")
        ]
    )


def prepare_gaze(gaze: pd.DataFrame) -> pd.DataFrame:
    g = gaze.copy()
    g["_ts_ms"] = (
        pd.to_numeric(g["relative_to_unix_epoch_timestamp"], errors="coerce") / NS_PER_MS
    )
    lx = pd.to_numeric(g.get("left_projected_x"), errors="coerce")
    ly = pd.to_numeric(g.get("left_projected_y"), errors="coerce")
    rx = pd.to_numeric(g.get("right_projected_x"), errors="coerce")
    ry = pd.to_numeric(g.get("right_projected_y"), errors="coerce")

    g["proj_x"] = np.where(lx.notna() & rx.notna(), (lx + rx) / 2.0, lx.fillna(rx))
    g["proj_y"] = np.where(ly.notna() & ry.notna(), (ly + ry) / 2.0, ly.fillna(ry))

    status = pd.to_numeric(g.get("status"), errors="coerce")
    left_status = pd.to_numeric(g.get("left_status"), errors="coerce")
    right_status = pd.to_numeric(g.get("right_status"), errors="coerce")
    g["is_valid"] = status.eq(2) & (left_status >= 2) & (right_status >= 2)

    return g


def station_windows(interactions: pd.DataFrame, page_name: str) -> pd.DataFrame:
    it = interactions.copy()
    it["page"] = it["page"].fillna("").astype(str)
    it["start_timestamp_unix_ms"] = pd.to_numeric(
        it["start_timestamp_unix_ms"], errors="coerce"
    )
    it["end_timestamp_unix_ms"] = pd.to_numeric(it["end_timestamp_unix_ms"], errors="coerce")
    out = it[it["page"].str.lower() == page_name.lower()].copy()
    out = out[out["start_timestamp_unix_ms"].notna()].copy()
    out["end_timestamp_unix_ms"] = out["end_timestamp_unix_ms"].fillna(
        out["start_timestamp_unix_ms"]
    )
    return out.reset_index(drop=True)


def prepare_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    it = interactions.copy()
    it["page"] = it["page"].fillna("").astype(str).str.lower()
    it["start_timestamp_unix_ms"] = pd.to_numeric(
        it["start_timestamp_unix_ms"], errors="coerce"
    )
    it["end_timestamp_unix_ms"] = pd.to_numeric(it["end_timestamp_unix_ms"], errors="coerce")
    it["end_timestamp_unix_ms"] = it["end_timestamp_unix_ms"].fillna(
        it["start_timestamp_unix_ms"]
    )
    it = it[it["start_timestamp_unix_ms"].notna()].copy()
    it = it.sort_values("start_timestamp_unix_ms", kind="mergesort").reset_index(drop=True)
    return it


def _to_bool(v: object) -> bool:
    if isinstance(v, bool):
        return v
    if pd.isna(v):
        return False
    s = str(v).strip().lower()
    return s in {"true", "1", "yes", "y"}


def _station_label(row: pd.Series) -> str:
    payload = row.get("page_parsed_json", "")
    if isinstance(payload, str) and payload.strip():
        try:
            obj = json.loads(payload)
            station_num = obj.get("Station")
            if station_num is not None:
                return f"station={station_num}"
        except Exception:
            pass
    trial = row.get("trial", np.nan)
    return f"trial={trial}"


def _collect_intervals(df: pd.DataFrame) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for _, r in df.iterrows():
        s = float(r["start_timestamp_unix_ms"])
        e = float(r["end_timestamp_unix_ms"])
        if np.isfinite(s) and np.isfinite(e):
            if e < s:
                s, e = e, s
            intervals.append((s, e))
    return intervals


def _gaze_from_intervals(gaze: pd.DataFrame, intervals: list[tuple[float, float]]) -> pd.DataFrame:
    if not intervals:
        return gaze.iloc[0:0].copy()
    mask = np.zeros(len(gaze), dtype=bool)
    ts = gaze["_ts_ms"].to_numpy(dtype=float)
    for s, e in intervals:
        mask |= (ts >= s) & (ts <= e)
    out = gaze.loc[mask].copy()
    out = out[out["is_valid"] & out["proj_x"].notna() & out["proj_y"].notna()].copy()
    return out


def _draw_subplot(
    ax: plt.Axes,
    points: pd.DataFrame,
    aspect: float,
    quantile: float,
    title: str,
    ui_size: UiSizeEstimate,
    ai_used: bool,
    roi_margin: float,
) -> OrderedDict[str, float]:
    ax.set_title(title)
    ax.set_xlabel("Projected X")
    ax.set_ylabel("Projected Y")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)

    if points.empty:
        ax.text(
            0.5,
            0.5,
            "No valid gaze samples",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
        )
        return OrderedDict()

    x = points["proj_x"].to_numpy(dtype=float)
    y = points["proj_y"].to_numpy(dtype=float)

    cx, cy, half_w, half_h = estimate_rect_from_points(
        x, y, aspect, spread_quantile=quantile
    )

    ax.scatter(x, y, s=8, alpha=0.35, label="Projected gaze samples")
    rect_x = [cx - half_w, cx + half_w, cx + half_w, cx - half_w, cx - half_w]
    rect_y = [cy - half_h, cy - half_h, cy + half_h, cy + half_h, cy - half_h]
    ax.plot(rect_x, rect_y, linewidth=2.0, label="Estimated UI boundary")

    roi = _build_roi_boundaries(
        cx=cx,
        cy=cy,
        half_w=half_w,
        half_h=half_h,
        ai_used=ai_used,
        roi_margin=roi_margin,
    )
    ext_x = [roi.left, roi.right, roi.right, roi.left, roi.left]
    ext_y = [roi.bottom, roi.bottom, roi.top, roi.top, roi.bottom]
    ax.plot(
        ext_x,
        ext_y,
        linestyle="--",
        linewidth=1.8,
        label=f"ROI boundary (+{roi_margin * 100:.0f}% margin)",
    )

    for xv in (roi.x1, roi.x2, roi.x3):
        ax.plot([xv, xv], [roi.bottom, roi.top], linestyle=":", linewidth=1.5, color="black")
    ax.plot(
        [roi.x3, roi.right],
        [roi.y_split_last, roi.y_split_last],
        linestyle=":",
        linewidth=1.5,
        color="black",
        label="ROI subdivision",
    )

    dwell_seconds = _compute_roi_dwell_seconds(points, roi)
    ax.scatter([cx], [cy], s=35, marker="x", label="Estimated UI center")

    dwell_lines = "\n".join(
        [f"{name}: {sec:.2f}s" for name, sec in dwell_seconds.items() if name != "Outside ROI"]
    )
    info = (
        f"UI size estimate: {ui_size.short_side_m:.2f}m x {ui_size.long_side_m:.2f}m\n"
        f"Half-size in projected space: ({half_w:.3f}, {half_h:.3f})\n"
        f"ROI dwell time:\n{dwell_lines}"
    )
    ax.text(
        0.02,
        0.02,
        info,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
    )
    ax.legend(loc="best")
    return dwell_seconds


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


def _compute_roi_dwell_seconds(points: pd.DataFrame, roi: RoiBoundaries) -> OrderedDict[str, float]:
    out: OrderedDict[str, float] = OrderedDict(
        [
            ("Kiosk 1", 0.0),
            ("Kiosk 2", 0.0),
            ("Kiosk 3", 0.0),
            (roi.last_top_label, 0.0),
            (roi.last_bottom_label, 0.0),
            ("Outside ROI", 0.0),
        ]
    )

    if points.empty:
        return out

    p = points.sort_values("_ts_ms", kind="mergesort")
    ts = p["_ts_ms"].to_numpy(dtype=float)
    x = p["proj_x"].to_numpy(dtype=float)
    y = p["proj_y"].to_numpy(dtype=float)
    if len(ts) == 0:
        return out

    diffs = np.diff(ts)
    positive_diffs = diffs[diffs > 0]
    fallback_ms = float(np.nanmedian(positive_diffs)) if len(positive_diffs) else 16.7
    if not np.isfinite(fallback_ms) or fallback_ms <= 0:
        fallback_ms = 16.7
    dt_ms = np.concatenate([np.clip(diffs, 0, 100.0), [min(fallback_ms, 100.0)]])

    inside = (
        (x >= roi.left)
        & (x <= roi.right)
        & (y >= roi.bottom)
        & (y <= roi.top)
    )

    mask_k1 = inside & (x < roi.x1)
    mask_k2 = inside & (x >= roi.x1) & (x < roi.x2)
    mask_k3 = inside & (x >= roi.x2) & (x < roi.x3)
    mask_last = inside & (x >= roi.x3)

    mask_last_top = mask_last & (y >= roi.y_split_last)
    mask_last_bottom = mask_last & (y < roi.y_split_last)

    out["Kiosk 1"] = float(np.sum(dt_ms[mask_k1]) / 1000.0)
    out["Kiosk 2"] = float(np.sum(dt_ms[mask_k2]) / 1000.0)
    out["Kiosk 3"] = float(np.sum(dt_ms[mask_k3]) / 1000.0)
    out[roi.last_top_label] = float(np.sum(dt_ms[mask_last_top]) / 1000.0)
    out[roi.last_bottom_label] = float(np.sum(dt_ms[mask_last_bottom]) / 1000.0)
    out["Outside ROI"] = float(np.sum(dt_ms[~inside]) / 1000.0)
    return out


def estimate_rect_from_points(
    x: np.ndarray,
    y: np.ndarray,
    aspect: float,
    spread_quantile: float,
) -> tuple[float, float, float, float]:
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


def process_session(
    session_dir: Path,
    width_setting: float,
    depth_setting: float,
    page_name: str,
    quantile: float,
    roi_margin: float,
) -> tuple[int, int]:
    try:
        gaze_raw, interactions = load_session_data(session_dir)
    except FileNotFoundError as exc:
        print(f"[SKIP] {session_dir.name}: {exc}")
        return 0, 1

    gaze = prepare_gaze(gaze_raw)
    it = prepare_interactions(interactions)
    stations = it[it["page"] == page_name.lower()].copy().reset_index(drop=True)
    if stations.empty:
        print(f"[SKIP] {session_dir.name}: no '{page_name}' windows found")
        return 0, 1

    ui_size = infer_ui_size_m(width_setting)
    aspect = ui_size.aspect

    print(
        f"\n[SESSION] {session_dir.name}"
        f" | UI short={ui_size.short_side_m:.3f}m"
        f" long={ui_size.long_side_m:.3f}m"
        f" aspect={aspect:.3f} depth={depth_setting:.3f}"
    )

    plotted = 0
    skipped = 0

    for i, row in stations.iterrows():
        start_ms = float(row["start_timestamp_unix_ms"])
        end_ms = float(row["end_timestamp_unix_ms"])
        next_start = (
            float(stations.iloc[i + 1]["start_timestamp_unix_ms"])
            if i + 1 < len(stations)
            else np.inf
        )

        station_slice = _gaze_from_intervals(gaze, [(start_ms, end_ms)])

        segment_rows = it[
            (it["start_timestamp_unix_ms"] >= start_ms)
            & (it["start_timestamp_unix_ms"] < next_start)
        ].copy()
        charge_rows = segment_rows[
            segment_rows["page"].isin(["charging", "disabled_charging"])
        ].copy()
        charge_intervals = _collect_intervals(charge_rows)
        charge_slice = _gaze_from_intervals(gaze, charge_intervals)

        station_ai_used = _to_bool(row.get("ai_assitant", False))
        charge_ai_used = any(_to_bool(v) for v in charge_rows.get("ai_assitant", pd.Series(dtype=object)).tolist())
        charge_tags = sorted(
            {
                str(v).strip().lower()
                for v in charge_rows.get("charging_tag", pd.Series(dtype=object)).tolist()
                if str(v).strip()
            }
        )
        charge_tag_label = ",".join(charge_tags) if charge_tags else "n/a"

        station_label = _station_label(row)
        trial = row.get("trial", np.nan)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"{session_dir.name} | visit {i+1} | {station_label} | trial={trial} | W={width_setting}, D={depth_setting}"
        )

        station_title = (
            f"Station window\n"
            f"AI used: {'yes' if station_ai_used else 'no'} | samples: {len(station_slice)}"
        )
        station_dwell = _draw_subplot(
            ax=axes[0],
            points=station_slice,
            aspect=aspect,
            quantile=quantile,
            title=station_title,
            ui_size=ui_size,
            ai_used=station_ai_used,
            roi_margin=roi_margin,
        )

        charge_title = (
            f"Charging/Discharging window\n"
            f"AI used: {'yes' if charge_ai_used else 'no'} | tag: {charge_tag_label} | samples: {len(charge_slice)}"
        )
        charge_dwell = _draw_subplot(
            ax=axes[1],
            points=charge_slice,
            aspect=aspect,
            quantile=quantile,
            title=charge_title,
            ui_size=ui_size,
            ai_used=charge_ai_used,
            roi_margin=roi_margin,
        )

        if station_dwell:
            station_roi_text = ", ".join(
                [f"{k}={v:.2f}s" for k, v in station_dwell.items() if k != "Outside ROI"]
            )
            print(f"[ROI] {session_dir.name} visit {i+1} station: {station_roi_text}")
        if charge_dwell:
            charge_roi_text = ", ".join(
                [f"{k}={v:.2f}s" for k, v in charge_dwell.items() if k != "Outside ROI"]
            )
            print(f"[ROI] {session_dir.name} visit {i+1} charging: {charge_roi_text}")

        if station_slice.empty and charge_slice.empty:
            print(
                f"[SKIP] {session_dir.name} visit {i+1}: no valid projected gaze samples "
                f"for station or charging windows"
            )
            skipped += 1
            plt.close(fig)
            continue

        print(
            f"[PLOT] {session_dir.name} visit {i+1}: station_samples={len(station_slice)}, "
            f"charging_samples={len(charge_slice)}, station_ai={station_ai_used}, "
            f"charging_ai={charge_ai_used}, tag={charge_tag_label}"
        )
        plotted += 1
        plt.tight_layout()
        plt.show()

    return plotted, skipped


def main() -> None:
    args = parse_args()
    if args.session_dir is not None:
        session_dirs = [args.session_dir]
    else:
        session_dirs = list_session_dirs(args.preprocessed_dir)

    if not session_dirs:
        raise FileNotFoundError(
            f"No session_* directories found. Checked: {args.preprocessed_dir}"
        )

    total_plotted = 0
    total_skipped = 0
    for session_dir in session_dirs:
        plotted, skipped = process_session(
            session_dir=session_dir,
            width_setting=args.width_setting,
            depth_setting=args.depth_setting,
            page_name=args.page_name,
            quantile=args.quantile,
            roi_margin=args.roi_margin,
        )
        total_plotted += plotted
        total_skipped += skipped

    print(
        f"\n[DONE] plotted={total_plotted} figure(s), skipped={total_skipped} window(s)"
    )


if __name__ == "__main__":
    main()
