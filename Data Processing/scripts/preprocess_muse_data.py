from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import OpenMuse
import OpenMuse.decode as openmuse_decode
import pandas as pd

RESTING_PRE_ROLL_MS = 120_000


def find_session_dirs(raw_data_dir: Path) -> Iterable[Path]:
    for p in sorted(raw_data_dir.iterdir()):
        if p.is_dir() and p.name.startswith("session_"):
            yield p


def get_raw_start_unix(file_path: Path) -> float:
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_ts = line.split("\t", 1)[0]
            ts = pd.to_datetime(raw_ts, utc=True, errors="coerce")
            if pd.isna(ts):
                break
            return ts.value / 1_000_000_000

    raise ValueError(f"Could not read valid UTC timestamp from {file_path}")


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
    df["ai_assitant"] = df["ai_assitant"].fillna(False).astype(bool)
    return df.sort_values("start_timestamp_unix_ms", kind="mergesort").reset_index(drop=True)


def _resolve_gameplay_bounds(interactions: pd.DataFrame) -> tuple[int, int]:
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


def _align_with_timeline(df: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    start_ms, end_ms = _resolve_gameplay_bounds(interactions)

    pages = interactions[~interactions["page"].isin(["started", "end_game"])].copy()
    pages = pages[["start_timestamp_unix_ms", "end_timestamp_unix_ms", "page", "charging_tag", "ai_assitant"]]
    pages = pages.rename(
        columns={
            "start_timestamp_unix_ms": "_start_ms",
            "end_timestamp_unix_ms": "_end_ms",
            "ai_assitant": "_page_ai_assitant",
        }
    )
    pages["_start_ms"] = pd.to_numeric(pages["_start_ms"], errors="coerce")
    pages["_end_ms"] = pd.to_numeric(pages["_end_ms"], errors="coerce")
    pages = pages[pages["_start_ms"].notna()].copy()
    pages["_start_ms"] = pages["_start_ms"].astype("int64")
    pages = pages.sort_values("_start_ms", kind="mergesort").reset_index(drop=True)

    label_start_ms = start_ms - RESTING_PRE_ROLL_MS
    labeled = df[(df["unix_timestamp_ms"] >= label_start_ms) & (df["unix_timestamp_ms"] <= end_ms)].copy()
    if labeled.empty:
        labeled["page"] = ""
        labeled["charging_tag"] = ""
        labeled["ai_assitant"] = ""
        return labeled

    labeled["unix_timestamp_ms"] = pd.to_numeric(labeled["unix_timestamp_ms"], errors="coerce")
    labeled = labeled[labeled["unix_timestamp_ms"].notna()].copy()
    if labeled.empty:
        labeled["page"] = ""
        labeled["charging_tag"] = ""
        labeled["ai_assitant"] = ""
        return labeled
    labeled["unix_timestamp_ms"] = labeled["unix_timestamp_ms"].astype("int64")

    labeled["_is_resting"] = labeled["unix_timestamp_ms"] < start_ms

    if pages.empty:
        labeled["page"] = "resting"
        labeled["charging_tag"] = ""
        labeled["ai_assitant"] = ""
        return labeled

    labeled = pd.merge_asof(
        labeled.sort_values("unix_timestamp_ms", kind="mergesort"),
        pages,
        left_on="unix_timestamp_ms",
        right_on="_start_ms",
        direction="backward",
        allow_exact_matches=True,
    )

    valid = labeled["_start_ms"].notna() & (
        labeled["_end_ms"].isna() | (labeled["unix_timestamp_ms"] < labeled["_end_ms"])
    )

    state = interactions[["start_timestamp_unix_ms", "ai_assitant"]].copy()
    state = state.rename(columns={"start_timestamp_unix_ms": "_state_start_ms"})
    state["_state_start_ms"] = pd.to_numeric(state["_state_start_ms"], errors="coerce")
    state = state[state["_state_start_ms"].notna()].copy()
    state["_state_start_ms"] = state["_state_start_ms"].astype("int64")
    state = state.sort_values("_state_start_ms", kind="mergesort").reset_index(drop=True)
    state_asof = pd.merge_asof(
        labeled[["unix_timestamp_ms"]],
        state,
        left_on="unix_timestamp_ms",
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

    resting_mask = labeled["_is_resting"].fillna(False).to_numpy(dtype=bool)
    labeled.loc[resting_mask, "page"] = "resting"
    labeled.loc[resting_mask, "charging_tag"] = ""
    labeled.loc[resting_mask, "ai_assitant"] = ""

    drop_cols = ["_start_ms", "_end_ms", "_page_ai_assitant", "_state_start_ms", "_is_resting"]
    labeled = labeled.drop(columns=[c for c in drop_cols if c in labeled.columns])
    return labeled


def _decode_eeg_only(messages: list[str]) -> pd.DataFrame:
    """Decode only EEG subpackets to avoid unrelated sensor decode failures.

    Some sessions can mix EEG packet formats (e.g., 4ch tag 0x11 and 8ch tag 0x12).
    OpenMuse timestamping expects one consistent channel width per call, so decode each
    EEG tag stream separately and merge by time.
    """
    eeg_subpackets = []
    for message in messages:
        parsed = openmuse_decode.parse_message(message)
        eeg_subpackets.extend(parsed.get("EEG", []))

    if not eeg_subpackets:
        return pd.DataFrame()

    eeg_frames: list[pd.DataFrame] = []
    by_tag: dict[int, list[dict]] = {}
    for subpkt in eeg_subpackets:
        tag = int(subpkt.get("tag_byte", -1))
        by_tag.setdefault(tag, []).append(subpkt)

    for _, subpkts in sorted(by_tag.items(), key=lambda kv: kv[0]):
        eeg_array, _, _, _, _ = openmuse_decode.make_timestamps(subpkts)
        if eeg_array.size == 0:
            continue

        n_channels = int(eeg_array.shape[1] - 1)
        channel_names = openmuse_decode.select_eeg_channels(n_channels)
        columns = ["time", *channel_names]
        eeg_frames.append(pd.DataFrame(eeg_array, columns=columns))

    if not eeg_frames:
        return pd.DataFrame()

    merged = pd.concat(eeg_frames, ignore_index=True, sort=False)
    merged = merged.sort_values("time", kind="mergesort").reset_index(drop=True)
    return merged


def preprocess_file(file_path: Path, interactions_csv: Path, output_file: Path) -> None:
    with file_path.open("r", encoding="utf-8") as f:
        messages = f.readlines()

    eeg = _decode_eeg_only(messages)

    if eeg is None or eeg.empty:
        print(f"Skipped {file_path.name}: no EEG data found")
        return

    eeg = eeg.copy()

    time_numeric = pd.to_numeric(eeg["time"], errors="coerce")
    numeric_ratio = time_numeric.notna().mean()

    if numeric_ratio > 0.95:
        # OpenMuse EEG time is typically relative seconds from stream start.
        start_unix = get_raw_start_unix(file_path)
        first_rel_time = time_numeric.dropna().iloc[0]
        eeg["unix_timestamp"] = start_unix + (time_numeric - first_rel_time)
    else:
        # Fallback for datasets where EEG time is already absolute UTC text.
        timestamp_utc = pd.to_datetime(eeg["time"], utc=True, errors="coerce")
        eeg["unix_timestamp"] = timestamp_utc.astype("int64") / 1_000_000_000

    eeg = eeg.dropna(subset=["unix_timestamp"])

    channel_columns = [col for col in eeg.columns if col.startswith("EEG_")]
    if not channel_columns:
        print(f"Skipped {file_path.name}: EEG channel columns not found")
        return

    output_df = eeg[["unix_timestamp", *channel_columns]].copy()
    output_df["unix_timestamp_ms"] = pd.to_numeric(output_df["unix_timestamp"], errors="coerce") * 1000.0
    output_df["unix_timestamp_ms"] = output_df["unix_timestamp_ms"].round().astype("Int64")
    output_df = output_df[output_df["unix_timestamp_ms"].notna()].copy()

    interactions = _load_interaction_timeline(interactions_csv)
    output_df = _align_with_timeline(output_df, interactions)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_file, index=False)
    print(f"Saved: {output_file}")


def process_all_sessions(raw_data_dir: Path, preprocessed_dir: Path) -> None:
    sessions = list(find_session_dirs(raw_data_dir))
    if not sessions:
        raise FileNotFoundError(f"No session_* folders found in {raw_data_dir}")

    for session_dir in sessions:
        muse_files = sorted(session_dir.glob("*_muse.txt"))
        if not muse_files:
            print(f"[SKIP] No muse txt in {session_dir.name}")
            continue

        muse_txt = muse_files[0]
        interactions_csv = preprocessed_dir / session_dir.name / "interactions_preprocessed.csv"
        output_csv = preprocessed_dir / session_dir.name / "muse_preprocessed.csv"

        try:
            preprocess_file(muse_txt, interactions_csv, output_csv)
            print(f"[OK] {session_dir.name} -> {output_csv}")
        except PermissionError:
            print(f"[SKIP] Permission denied (file open?): {output_csv}")
        except Exception as exc:
            print(f"[SKIP] {session_dir.name}: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess Muse logs by session")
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
