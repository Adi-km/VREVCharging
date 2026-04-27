
"""Preprocess EV game interaction logs for inference-ready page windows.

What this script does for each session inside raw_data:
1. Loads the interactions CSV.
2. Drops rows where message == "AudioTrigger".
3. Builds page-level start/end windows per trial.
4. Keeps Flowgraph Started as a page event and ignores request_resend pages.
5. Renames assistant_chat page to station_ai_assitant.
6. Uses one ai_assitant flag (assistant page and subsequent rows in that trial).
7. Includes charging_tag (safe/cyberattack) for charging/disabled_charging pages.
8. Includes page parsed payload_json for richer inference context.
9. Writes one processed CSV per session under pre_processed_data.

The raw_data folder is never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp_iso",
    "timestamp_unix_ms",
    "direction",
    "channel",
    "route",
    "message",
    "page",
    "trial",
    "seq",
]

ASSISTANT_REPLY_ERROR_KEYWORDS = (
    "gemini",
    "request failed",
    "api error",
    "quota",
    "rate limit",
    "timeout",
    "timed out",
    "internal server error",
    "bad gateway",
    "gateway timeout",
    "dns",
    "getaddrinfo",
    "failed",
    "error",
    "exception",
)


def _normalize_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _extract_assistant_reply_text(row: pd.Series) -> str:
    """Get reply text from payload_json/raw_message for AssistantReply rows."""
    payload_raw = str(row.get("payload_json", "") or "").strip()
    if payload_raw:
        try:
            payload = json.loads(payload_raw)
            reply = payload.get("reply")
            if reply is not None:
                return str(reply)
        except (json.JSONDecodeError, TypeError, ValueError):
            # Fall back to raw text fields when payload cannot be parsed.
            pass

    raw_message = str(row.get("raw_message", "") or "").strip()
    if raw_message:
        return raw_message

    return ""


def _is_failed_assistant_reply(reply_text: str) -> bool:
    text = (reply_text or "").strip().lower()
    if not text:
        return True
    return any(keyword in text for keyword in ASSISTANT_REPLY_ERROR_KEYWORDS)


def _build_page_events(df: pd.DataFrame) -> pd.DataFrame:
    page_base = df[df["page_norm"] != ""].copy()
    started_rows = df[df["message_norm"].str.lower() == "started"].copy()

    if not started_rows.empty:
        started_rows["page_norm"] = "started"

    page_events = pd.concat([page_base, started_rows], ignore_index=True)

    # Ignore UI resend helper page.
    page_events = page_events[page_events["page_norm"].str.lower() != "request_resend"].copy()

    # Normalize assistant page naming as requested.
    page_events.loc[
        page_events["page_norm"].str.lower() == "assistant_chat", "page_norm"
    ] = "station_ai_assitant"

    page_events = page_events[
        [
            "timestamp_iso",
            "timestamp_unix_ms",
            "trial_num",
            "seq_num",
            "page_norm",
            "channel",
            "payload_json",
        ]
    ].rename(columns={"page_norm": "page", "payload_json": "page_parsed_json"})

    page_events = page_events.sort_values(
        ["trial_num", "timestamp_unix_ms", "seq_num"],
        kind="mergesort",
    )

    # Remove consecutive duplicates of the same page in a trial.
    prev_page = page_events.groupby("trial_num")["page"].shift(1)
    page_events = page_events[(prev_page.isna()) | (page_events["page"] != prev_page)].copy()

    # Prefer parsed_json channel records where both channels emit the same page event.
    page_events["parsed_priority"] = (page_events["channel"].str.lower() == "parsed_json").astype(int)
    page_events = (
        page_events.sort_values(
            ["trial_num", "timestamp_unix_ms", "seq_num", "parsed_priority"],
            ascending=[True, True, True, False],
            kind="mergesort",
        )
        .drop_duplicates(subset=["trial_num", "timestamp_unix_ms", "page"], keep="first")
        .drop(columns=["parsed_priority"])
    )

    return page_events


def _ai_reply_by_trial(df: pd.DataFrame) -> pd.DataFrame:
    ai_rows = df[
        (df["route_norm"].str.lower() == "ai")
        & (df["message_norm"].str.lower() == "assistantreply")
    ].copy()

    if ai_rows.empty:
        return pd.DataFrame(columns=["trial_num", "ai_reply_ts_ms"])

    ai_rows = ai_rows.copy()
    ai_rows["assistant_reply_text"] = ai_rows.apply(_extract_assistant_reply_text, axis=1)
    ai_rows["assistant_reply_failed"] = ai_rows["assistant_reply_text"].apply(_is_failed_assistant_reply)
    ai_rows = ai_rows[~ai_rows["assistant_reply_failed"]].copy()

    if ai_rows.empty:
        return pd.DataFrame(columns=["trial_num", "ai_reply_ts_ms"])

    ai_rows = ai_rows[["trial_num", "timestamp_unix_ms"]].rename(
        columns={"timestamp_unix_ms": "ai_reply_ts_ms"}
    )

    # If multiple assistant replies happen in one trial, first reply marks AI used onward.
    return ai_rows.groupby("trial_num", as_index=False)["ai_reply_ts_ms"].min()


def _charging_tag(page: str, page_parsed_json: str) -> str:
    page_name = (page or "").strip().lower()
    if page_name not in {"charging", "disabled_charging"}:
        return ""

    payload_raw = (page_parsed_json or "").strip()
    if not payload_raw:
        return ""

    try:
        payload = json.loads(payload_raw)
    except (json.JSONDecodeError, TypeError):
        return ""

    attack = str(payload.get("kiosk_attack", "")).strip().lower()
    if attack == "safe":
        return "safe"
    if attack == "cyber attack":
        return "cyberattack"
    return ""


def preprocess_interactions(input_csv: Path, output_csv: Path) -> None:
    df = pd.read_csv(input_csv)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in {input_csv}: {missing_cols}")

    df = df.copy()
    df["timestamp_unix_ms"] = _to_numeric(df["timestamp_unix_ms"])
    df["trial_num"] = _to_numeric(df["trial"])
    df["seq_num"] = _to_numeric(df["seq"])

    # Some system/generated rows (e.g., AssistantReply) can miss trial values.
    # Infer trial from neighboring chronological rows so downstream logic is consistent.
    df = df.sort_values(["timestamp_unix_ms"], kind="mergesort").reset_index(drop=True)
    df["trial_num"] = df["trial_num"].ffill().bfill()

    df["message_norm"] = _normalize_text(df["message"])
    df["route_norm"] = _normalize_text(df["route"])
    df["page_norm"] = _normalize_text(df["page"])

    # 1) Ignore AudioTrigger rows.
    df = df[df["message_norm"].str.lower() != "audiotrigger"].copy()

    page_events = _build_page_events(df)
    ai_reply = _ai_reply_by_trial(df)

    page_windows = page_events.merge(ai_reply, on="trial_num", how="left")
    page_windows["has_valid_ai_reply"] = page_windows["ai_reply_ts_ms"].notna()

    # 2) Create per-page start and end timestamps within each trial.
    page_windows["start_timestamp_iso"] = page_windows["timestamp_iso"]
    page_windows["start_timestamp_unix_ms"] = page_windows["timestamp_unix_ms"]
    page_windows["end_timestamp_unix_ms"] = page_windows.groupby("trial_num")[
        "timestamp_unix_ms"
    ].shift(-1)

    end_iso_map = page_windows[["start_timestamp_unix_ms", "start_timestamp_iso"]].drop_duplicates()
    end_iso_map = end_iso_map.rename(
        columns={
            "start_timestamp_unix_ms": "end_timestamp_unix_ms",
            "start_timestamp_iso": "end_timestamp_iso",
        }
    )

    page_windows = page_windows.merge(end_iso_map, on="end_timestamp_unix_ms", how="left")

    # If assistant reply failed, do not treat assistant_chat pages as AI usage.
    failed_ai_mask = (
        (page_windows["page"].str.lower() == "station_ai_assitant")
        & (~page_windows["has_valid_ai_reply"])
    )
    page_windows.loc[failed_ai_mask, "page"] = "station"

    # Single AI marker: assistant page itself and all later rows after valid AssistantReply.
    ai_from_reply = (
        page_windows["ai_reply_ts_ms"].notna()
        & (page_windows["start_timestamp_unix_ms"] >= page_windows["ai_reply_ts_ms"])
    )
    ai_page = (
        (page_windows["page"].str.lower() == "station_ai_assitant")
        & page_windows["has_valid_ai_reply"]
    )
    page_windows["ai_assitant"] = ai_page | ai_from_reply

    page_windows["charging_tag"] = page_windows.apply(
        lambda r: _charging_tag(r["page"], r["page_parsed_json"]), axis=1
    )

    page_windows["trial"] = page_windows["trial_num"].astype("Int64")

    output = page_windows[
        [
            "trial",
            "page",
            "start_timestamp_iso",
            "start_timestamp_unix_ms",
            "end_timestamp_iso",
            "end_timestamp_unix_ms",
            "page_parsed_json",
            "charging_tag",
            "ai_assitant",
        ]
    ].sort_values(["trial", "start_timestamp_unix_ms"], kind="mergesort")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_csv, index=False)


def find_session_dirs(raw_data_dir: Path) -> Iterable[Path]:
    for p in sorted(raw_data_dir.iterdir()):
        if p.is_dir() and p.name.startswith("session_"):
            yield p


def process_all_sessions(raw_data_dir: Path, preprocessed_dir: Path) -> None:
    sessions = list(find_session_dirs(raw_data_dir))
    if not sessions:
        raise FileNotFoundError(f"No session_* folders found in {raw_data_dir}")

    for session_dir in sessions:
        interaction_files = sorted(session_dir.glob("interactions_*.csv"))
        if not interaction_files:
            print(f"[SKIP] No interactions CSV in {session_dir.name}")
            continue

        input_csv = interaction_files[0]
        output_csv = preprocessed_dir / session_dir.name / "interactions_preprocessed.csv"
        try:
            preprocess_interactions(input_csv, output_csv)
            print(f"[OK] {session_dir.name} -> {output_csv}")
        except PermissionError:
            print(f"[SKIP] Permission denied (file open?): {output_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess interaction logs by session")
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
    process_all_sessions(args.raw_data_dir, args.output_dir)


if __name__ == "__main__":
    main()
