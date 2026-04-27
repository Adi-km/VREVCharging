
"""Run full preprocessing pipeline for EV data.

Pipeline steps:
1. Preprocess interactions for all sessions.
2. Preprocess Varjo gaze for all sessions (uses interactions output).
3. Copy session metadata JSON files into pre_processed_data/session_*/.
4. Build pre_processed_data/sessions_reference_preprocessed.csv.

raw_data is never modified.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

import preprocess_interactions
import preprocess_muse_data
import preprocess_varjo_gaze


METADATA_FILES = [
    "consent.json",
    "demographics.json",
    "final_points.json",
    "system_config.json",
]


def find_session_dirs(raw_data_dir: Path) -> Iterable[Path]:
    for p in sorted(raw_data_dir.iterdir()):
        if p.is_dir() and p.name.startswith("session_"):
            yield p


def read_json_file(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def json_to_csv_cell(data: dict | None) -> str:
    if data is None:
        return ""
    return json.dumps(data, ensure_ascii=True)


def parse_created_at_iso(session_name: str) -> str:
    # Expected format: session_YYYYMMDD_HHMMSS_anonymous
    parts = session_name.split("_")
    if len(parts) < 3:
        return ""
    dt_raw = f"{parts[1]}{parts[2]}"
    try:
        dt = datetime.strptime(dt_raw, "%Y%m%d%H%M%S")
        return dt.isoformat()
    except ValueError:
        return ""


def copy_session_metadata(raw_session_dir: Path, preprocessed_session_dir: Path) -> None:
    preprocessed_session_dir.mkdir(parents=True, exist_ok=True)
    for name in METADATA_FILES:
        src = raw_session_dir / name
        if src.exists():
            shutil.copy2(src, preprocessed_session_dir / name)


def build_preprocessed_reference(raw_data_dir: Path, preprocessed_dir: Path) -> None:
    rows: list[dict] = []

    for session_dir in find_session_dirs(raw_data_dir):
        session_name = session_dir.name
        out_session_dir = preprocessed_dir / session_name

        consent = read_json_file(session_dir / "consent.json")
        demographics = read_json_file(session_dir / "demographics.json")
        system_config = read_json_file(session_dir / "system_config.json")
        final_points = read_json_file(session_dir / "final_points.json")

        row = {
            "session_folder": session_name,
            "created_at_iso": parse_created_at_iso(session_name),
            "participant_id": (demographics or {}).get("participant_id", ""),
            "age": (demographics or {}).get("age", ""),
            "gender": (demographics or {}).get("gender", ""),
            "consent_given": (consent or {}).get("accepted", ""),
            "demographics_json": json_to_csv_cell(demographics),
            "system_config_json": json_to_csv_cell(system_config),
            "final_points_json": json_to_csv_cell(final_points),
            "interactions_preprocessed_csv": (
                str((out_session_dir / "interactions_preprocessed.csv").as_posix())
                if (out_session_dir / "interactions_preprocessed.csv").exists()
                else ""
            ),
            "varjo_gaze_preprocessed_csv": (
                str((out_session_dir / "varjo_gaze_preprocessed.csv").as_posix())
                if (out_session_dir / "varjo_gaze_preprocessed.csv").exists()
                else ""
            ),
            "muse_preprocessed_csv": (
                str((out_session_dir / "muse_preprocessed.csv").as_posix())
                if (out_session_dir / "muse_preprocessed.csv").exists()
                else ""
            ),
        }
        rows.append(row)

    ref_df = pd.DataFrame(rows).sort_values("session_folder", kind="mergesort")
    out_csv = preprocessed_dir / "sessions_reference_preprocessed.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ref_df.to_csv(out_csv, index=False)


def run_pipeline(raw_data_dir: Path, preprocessed_dir: Path) -> None:
    preprocess_interactions.process_all_sessions(raw_data_dir, preprocessed_dir)
    preprocess_varjo_gaze.process_all_sessions(raw_data_dir, preprocessed_dir)
    preprocess_muse_data.process_all_sessions(raw_data_dir, preprocessed_dir)

    for session_dir in find_session_dirs(raw_data_dir):
        copy_session_metadata(session_dir, preprocessed_dir / session_dir.name)

    build_preprocessed_reference(raw_data_dir, preprocessed_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full EV preprocessing pipeline")
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=Path("raw_data"),
        help="Path to raw_data directory (default: raw_data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("pre_processed_data"),
        help="Path to pre_processed_data directory (default: pre_processed_data)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.raw_data_dir, args.output_dir)


if __name__ == "__main__":
    main()
