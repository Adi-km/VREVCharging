import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
PREPROCESSED_DIR = WORKSPACE_ROOT / "pre_processed_data"
OUTPUT_DIR = WORKSPACE_ROOT / "inference" / "outputs"


RISKY_LABELS = {"cyber attack", "system anomaly"}


def safe_json_loads(x):
    if pd.isna(x):
        return {}
    if isinstance(x, dict):
        return x
    try:
        return json.loads(x)
    except Exception:
        return {}


def read_study_types(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for session, cfg in data.items():
        rows.append(
            {
                "session_folder": session,
                "incident_mode": bool(cfg.get("incident_mode", False)),
                "AI": bool(cfg.get("AI", False)),
            }
        )
    return pd.DataFrame(rows)


def extract_behavior_metrics_for_session(
    session_dir: Path, study_row: pd.Series
) -> Tuple[Dict, pd.DataFrame]:
    interactions_path = session_dir / "interactions_preprocessed.csv"
    final_points_path = session_dir / "final_points.json"

    if not interactions_path.exists():
        return {}, pd.DataFrame()

    df = pd.read_csv(interactions_path)
    if df.empty:
        return {}, pd.DataFrame()

    for c in ["start_timestamp_unix_ms", "end_timestamp_unix_ms"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["page_parsed"] = df["page_parsed_json"].apply(safe_json_loads)

    if "start_timestamp_unix_ms" in df.columns:
        df = df.sort_values("start_timestamp_unix_ms", na_position="last").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    episodes = []
    station_positions = df.index[df["page"] == "station"].tolist()

    for ep_i, pos in enumerate(station_positions):
        next_pos = station_positions[ep_i + 1] if ep_i + 1 < len(station_positions) else len(df)
        ep_df = df.iloc[pos:next_pos].copy()
        if ep_df.empty:
            continue

        station_row = ep_df.iloc[0]
        trial_id = station_row.get("trial")
        station_payload = station_row["page_parsed"] if isinstance(station_row["page_parsed"], dict) else {}

        kiosks = station_payload.get("stations", []) if isinstance(station_payload, dict) else []
        available_kiosks = [k for k in kiosks if str(k.get("status", "")).lower() == "available"]
        n_available = len(available_kiosks)
        n_available_risky = sum(
            str(k.get("attack", "")).strip().lower() == "cyber attack" for k in available_kiosks
        )

        charging_row = ep_df[ep_df["page"] == "charging"]
        charging_payload = {}
        chosen_attack = None
        charge_amount = np.nan
        charging_tag = None

        if not charging_row.empty:
            cr = charging_row.iloc[0]
            charging_payload = cr["page_parsed"] if isinstance(cr["page_parsed"], dict) else {}
            chosen_attack = str(charging_payload.get("kiosk_attack", "")).strip()
            charge_amount = pd.to_numeric(charging_payload.get("charge_amount"), errors="coerce")
            charging_tag = cr.get("charging_tag")

        ai_used = (ep_df["page"] == "station_ai_assitant").any()

        has_disabled = (ep_df["page"] == "disabled_charging").any()
        has_driving = (ep_df["page"] == "driving").any()

        station_ai_idx = ep_df.index[ep_df["page"] == "station_ai_assitant"]
        charging_idx = ep_df.index[ep_df["page"] == "charging"]
        disabled_idx = ep_df.index[ep_df["page"] == "disabled_charging"]
        driving_idx = ep_df.index[ep_df["page"] == "driving"]

        flow_complete = False
        if len(charging_idx) and len(disabled_idx) and len(driving_idx):
            i_ch = int(charging_idx[0])
            i_dis = int(disabled_idx[0])
            i_drv = int(driving_idx[0])
            flow_complete = (i_ch < i_dis < i_drv)
            if len(station_ai_idx):
                flow_complete = flow_complete and (int(station_ai_idx[0]) < i_ch)

        station_start = pd.to_numeric(station_row.get("start_timestamp_unix_ms"), errors="coerce")
        station_end = pd.to_numeric(station_row.get("end_timestamp_unix_ms"), errors="coerce")
        decision_time_sec = np.nan
        if pd.notna(station_start) and pd.notna(station_end):
            decision_time_sec = (station_end - station_start) / 1000.0

        station_to_charge_sec = np.nan
        if not charging_row.empty and pd.notna(station_start):
            cs = pd.to_numeric(charging_row.iloc[0].get("start_timestamp_unix_ms"), errors="coerce")
            if pd.notna(cs):
                station_to_charge_sec = (cs - station_start) / 1000.0

        if chosen_attack is None or str(chosen_attack).strip() == "":
            selected_risky = np.nan
        else:
            chosen_attack_norm = str(chosen_attack).strip().lower()
            selected_risky = chosen_attack_norm in RISKY_LABELS

        episodes.append(
            {
                "session_folder": session_dir.name,
                "trial": trial_id,
                "episode_id": ep_i + 1,
                "incident_mode": bool(study_row["incident_mode"]),
                "AI_enabled": bool(study_row["AI"]),
                "ai_used_episode": bool(ai_used),
                "flow_complete": bool(flow_complete),
                "has_disabled_charging": bool(has_disabled),
                "has_driving_after_station": bool(has_driving),
                "n_available_kiosks": n_available,
                "n_available_risky_kiosks": n_available_risky,
                "chosen_attack": chosen_attack,
                "selected_risky": selected_risky,
                "charge_amount": charge_amount,
                "charging_tag": charging_tag,
                "decision_time_station_sec": decision_time_sec,
                "station_to_charging_sec": station_to_charge_sec,
            }
        )

    episode_df = pd.DataFrame(episodes)
    if episode_df.empty:
        return {}, episode_df

    valid_selected = episode_df["selected_risky"].dropna()
    risky_mean = valid_selected.mean() if len(valid_selected) else np.nan

    valid_charge = pd.to_numeric(episode_df["charge_amount"], errors="coerce").dropna()
    low_or_no_charge_rate = valid_charge.le(10).mean() if len(valid_charge) else np.nan

    risk_present = episode_df["n_available_risky_kiosks"] > 0
    risk_present_selected = episode_df.loc[risk_present, "selected_risky"].dropna()
    risk_avoid_rate = 1.0 - risk_present_selected.mean() if len(risk_present_selected) else np.nan

    behavior = {
        "session_folder": session_dir.name,
        "incident_mode": bool(study_row["incident_mode"]),
        "AI_enabled": bool(study_row["AI"]),
        "n_station_trials": int((df["page"] == "station").sum()),
        "n_station_episodes": int(len(episode_df)),
        "n_complete_station_flows": int(episode_df["flow_complete"].sum()),
        "n_charging_events": int((df["page"] == "charging").sum()),
        "n_ai_pages": int((df["page"] == "station_ai_assitant").sum()),
        "ai_use_rate_over_station_trials": episode_df["ai_used_episode"].mean(),
        "selected_risky_rate": risky_mean,
        "selected_safe_rate": 1.0 - risky_mean if pd.notna(risky_mean) else np.nan,
        "mean_decision_time_station_sec": episode_df["decision_time_station_sec"].mean(),
        "mean_station_to_charging_sec": episode_df["station_to_charging_sec"].mean(),
        "mean_charge_amount": episode_df["charge_amount"].mean(),
        "mean_charge_when_risky": episode_df.loc[episode_df["selected_risky"] == True, "charge_amount"].mean(),
        "mean_charge_when_safe": episode_df.loc[episode_df["selected_risky"] == False, "charge_amount"].mean(),
        "n_trials_with_risk_present": int((episode_df["n_available_risky_kiosks"] > 0).sum()),
        "risk_avoidance_rate_when_present": risk_avoid_rate,
        "no_charge_or_low_charge_rate": low_or_no_charge_rate,
    }

    if final_points_path.exists():
        try:
            fp = json.loads(final_points_path.read_text(encoding="utf-8"))
            behavior["final_points"] = pd.to_numeric(fp.get("points"), errors="coerce")
            behavior["final_charge"] = pd.to_numeric(fp.get("charge"), errors="coerce")
            behavior["final_station"] = pd.to_numeric(fp.get("station"), errors="coerce")
            behavior["flowgraph_finished"] = bool(fp.get("flowgraph_finished", False))
        except Exception:
            pass

    return behavior, episode_df


def angle_velocity_deg_per_sec(df: pd.DataFrame) -> pd.Series:
    required_cols = ["gaze_forward_x", "gaze_forward_y", "gaze_forward_z", "relative_to_unix_epoch_timestamp"]
    if any(c not in df.columns for c in required_cols):
        return pd.Series(dtype=float)

    x = pd.to_numeric(df["gaze_forward_x"], errors="coerce").to_numpy()
    y = pd.to_numeric(df["gaze_forward_y"], errors="coerce").to_numpy()
    z = pd.to_numeric(df["gaze_forward_z"], errors="coerce").to_numpy()
    t = pd.to_numeric(df["relative_to_unix_epoch_timestamp"], errors="coerce").to_numpy()

    vec = np.vstack([x, y, z]).T
    norm = np.linalg.norm(vec, axis=1)
    valid = norm > 0
    vec[valid] = vec[valid] / norm[valid][:, None]

    dots = np.einsum("ij,ij->i", vec[1:], vec[:-1])
    dots = np.clip(dots, -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))

    dt = (t[1:] - t[:-1]) / 1e9
    dt[(dt <= 0) | ~np.isfinite(dt)] = np.nan
    vel = angles / dt

    out = np.full(len(df), np.nan)
    out[1:] = vel
    return pd.Series(out, index=df.index)


def compute_dwell_and_transitions(df: pd.DataFrame, page_names: List[str]) -> Dict:
    sub = df[df["page"].isin(page_names)].copy()
    if sub.empty:
        return {
            "kiosk_transition_count": np.nan,
            "kiosk_transition_rate_per_min": np.nan,
            "kiosk_entropy": np.nan,
            "kiosk1_dwell_sec": np.nan,
            "kiosk2_dwell_sec": np.nan,
            "kiosk3_dwell_sec": np.nan,
        }

    sub["ts"] = pd.to_numeric(sub["relative_to_unix_epoch_timestamp"], errors="coerce")
    sub = sub.sort_values("ts")
    sub["dt"] = sub["ts"].diff() / 1e9
    sub["dt"] = sub["dt"].where((sub["dt"] > 0) & (sub["dt"] < 1), np.nan)

    kiosk = sub["aoi"].fillna("").astype(str).str.strip()
    kiosk = kiosk.where(kiosk.str.match(r"^Kiosk\s+[123]$", na=False), np.nan)

    valid_seq = kiosk.dropna()
    if valid_seq.empty:
        transition_count = np.nan
    else:
        compressed = valid_seq[valid_seq != valid_seq.shift(1)]
        transition_count = float((compressed != compressed.shift(1)).sum() - 1)
        if transition_count < 0:
            transition_count = 0.0

    total_duration_sec = (sub["ts"].max() - sub["ts"].min()) / 1e9 if len(sub) > 1 else np.nan
    transition_rate = np.nan
    if pd.notna(total_duration_sec) and total_duration_sec > 0 and pd.notna(transition_count):
        transition_rate = transition_count / (total_duration_sec / 60.0)

    dwell = {}
    for label in ["Kiosk 1", "Kiosk 2", "Kiosk 3"]:
        dwell[label] = sub.loc[kiosk == label, "dt"].sum(min_count=1)

    dwell_vals = np.array([dwell.get("Kiosk 1", np.nan), dwell.get("Kiosk 2", np.nan), dwell.get("Kiosk 3", np.nan)], dtype=float)
    if np.all(np.isnan(dwell_vals)) or np.nansum(dwell_vals) <= 0:
        entropy = np.nan
    else:
        p = dwell_vals / np.nansum(dwell_vals)
        p = p[np.isfinite(p) & (p > 0)]
        entropy = float(-(p * np.log2(p)).sum())

    return {
        "kiosk_transition_count": transition_count,
        "kiosk_transition_rate_per_min": transition_rate,
        "kiosk_entropy": entropy,
        "kiosk1_dwell_sec": dwell.get("Kiosk 1", np.nan),
        "kiosk2_dwell_sec": dwell.get("Kiosk 2", np.nan),
        "kiosk3_dwell_sec": dwell.get("Kiosk 3", np.nan),
    }


def compute_page_focus_metrics(df: pd.DataFrame, page_name: str, prefix: str) -> Dict:
    sub = df[df["page"] == page_name].copy()
    out = {
        f"{prefix}_mean_pupil_mm": np.nan,
        f"{prefix}_saccade_rate_per_min": np.nan,
        f"{prefix}_fixation_ratio": np.nan,
        f"{prefix}_kiosk_transition_rate_per_min": np.nan,
        f"{prefix}_kiosk_entropy": np.nan,
    }
    if sub.empty:
        return out

    out[f"{prefix}_mean_pupil_mm"] = sub["pupil_mm"].mean()
    vel = sub["velocity_deg_s"]
    out[f"{prefix}_fixation_ratio"] = (vel < 30).mean()

    ts = pd.to_numeric(sub["relative_to_unix_epoch_timestamp"], errors="coerce")
    duration_sec = (ts.max() - ts.min()) / 1e9 if len(sub) > 1 else np.nan
    saccade_count = ((vel > 100) & ~(vel.shift(1) > 100)).sum()
    if pd.notna(duration_sec) and duration_sec > 0:
        out[f"{prefix}_saccade_rate_per_min"] = saccade_count / (duration_sec / 60.0)

    trans = compute_dwell_and_transitions(df, [page_name])
    out[f"{prefix}_kiosk_transition_rate_per_min"] = trans["kiosk_transition_rate_per_min"]
    out[f"{prefix}_kiosk_entropy"] = trans["kiosk_entropy"]
    return out


def build_learning_effect_summary(episode_df: pd.DataFrame) -> pd.DataFrame:
    if episode_df.empty:
        return pd.DataFrame()

    d = episode_df.copy()
    d["charge_amount"] = pd.to_numeric(d["charge_amount"], errors="coerce")

    def label_row(r):
        if bool(r["AI_enabled"]) and not bool(r["ai_used_episode"]):
            return "AI_enabled_not_used"
        if bool(r["AI_enabled"]) and bool(r["ai_used_episode"]):
            return "AI_enabled_used"
        return "AI_disabled"

    d["episode_group"] = d.apply(label_row, axis=1)

    rows = []
    for g, sdf in d.groupby("episode_group"):
        valid_sel = sdf["selected_risky"].dropna()
        valid_charge = sdf["charge_amount"].dropna()
        risk_present_sel = sdf.loc[sdf["n_available_risky_kiosks"] > 0, "selected_risky"].dropna()
        rows.append(
            {
                "episode_group": g,
                "n_episodes": len(sdf),
                "selected_risky_rate": valid_sel.mean() if len(valid_sel) else np.nan,
                "mean_charge_amount": valid_charge.mean() if len(valid_charge) else np.nan,
                "no_charge_or_low_charge_rate": valid_charge.le(10).mean() if len(valid_charge) else np.nan,
                "risk_avoidance_rate_when_present": (
                    1.0 - risk_present_sel.mean() if len(risk_present_sel) else np.nan
                ),
            }
        )

    return pd.DataFrame(rows)


def build_ai_pre_post_focus_summary(gaze_df: pd.DataFrame) -> pd.DataFrame:
    if gaze_df.empty:
        return pd.DataFrame()

    a = gaze_df[gaze_df["AI_enabled"] == True].copy()
    if a.empty:
        return pd.DataFrame()

    out_cols = [
        "session_folder",
        "pre_ai_station_kiosk_transition_rate_per_min",
        "post_ai_station_kiosk_transition_rate_per_min",
        "pre_ai_station_kiosk_entropy",
        "post_ai_station_kiosk_entropy",
        "pre_ai_station_mean_pupil_mm",
        "post_ai_station_mean_pupil_mm",
        "pre_ai_station_saccade_rate_per_min",
        "post_ai_station_saccade_rate_per_min",
    ]
    p = a[out_cols].copy()
    p["delta_transition_rate_post_minus_pre"] = (
        p["post_ai_station_kiosk_transition_rate_per_min"]
        - p["pre_ai_station_kiosk_transition_rate_per_min"]
    )
    p["delta_entropy_post_minus_pre"] = (
        p["post_ai_station_kiosk_entropy"] - p["pre_ai_station_kiosk_entropy"]
    )
    p["delta_pupil_post_minus_pre"] = (
        p["post_ai_station_mean_pupil_mm"] - p["pre_ai_station_mean_pupil_mm"]
    )
    return p


def extract_gaze_metrics_for_session(session_dir: Path, study_row: pd.Series) -> Dict:
    gaze_path = session_dir / "varjo_gaze_preprocessed.csv"
    if not gaze_path.exists():
        return {}

    usecols = [
        "relative_to_unix_epoch_timestamp",
        "page",
        "aoi",
        "left_pupil_diameter_in_mm",
        "right_pupil_diameter_in_mm",
        "gaze_forward_x",
        "gaze_forward_y",
        "gaze_forward_z",
    ]

    df = pd.read_csv(
        gaze_path,
        usecols=lambda c: c in set(usecols),
        engine="python",
        on_bad_lines="skip",
    )
    if df.empty:
        return {}

    df["relative_to_unix_epoch_timestamp"] = pd.to_numeric(
        df["relative_to_unix_epoch_timestamp"], errors="coerce"
    )
    df = df.sort_values("relative_to_unix_epoch_timestamp")
    df["velocity_deg_s"] = angle_velocity_deg_per_sec(df)

    lp = pd.to_numeric(df.get("left_pupil_diameter_in_mm"), errors="coerce")
    rp = pd.to_numeric(df.get("right_pupil_diameter_in_mm"), errors="coerce")
    df["pupil_mm"] = pd.concat([lp, rp], axis=1).mean(axis=1)

    station_pages = ["station", "station_ai_assitant"]
    decision_mask = df["page"].isin(station_pages)

    out = {
        "session_folder": session_dir.name,
        "incident_mode": bool(study_row["incident_mode"]),
        "AI_enabled": bool(study_row["AI"]),
        "mean_pupil_station_pages_mm": df.loc[decision_mask, "pupil_mm"].mean(),
        "std_pupil_station_pages_mm": df.loc[decision_mask, "pupil_mm"].std(),
        "mean_pupil_charging_mm": df.loc[df["page"] == "charging", "pupil_mm"].mean(),
    }

    vel_station = df.loc[decision_mask, "velocity_deg_s"]
    out["saccade_rate_station_per_min"] = (
        ((vel_station > 100) & ~(vel_station.shift(1) > 100)).sum()
        / max((decision_mask.sum() / 90.0), 1e-6)
    )
    out["fixation_ratio_station"] = (vel_station < 30).mean()

    ai_mask = df["page"] == "station_ai_assitant"
    if ai_mask.any():
        ai_total = ai_mask.sum()
        out["ai_aoi_focus_ratio"] = (
            (df.loc[ai_mask, "aoi"].fillna("").astype(str).str.strip() == "AI").sum() / ai_total
        )
    else:
        out["ai_aoi_focus_ratio"] = np.nan

    out.update(compute_dwell_and_transitions(df, station_pages))
    out.update(compute_page_focus_metrics(df, "station", "pre_ai_station"))
    out.update(compute_page_focus_metrics(df, "station_ai_assitant", "post_ai_station"))
    return out


def bandpower_relative(signal: np.ndarray, fs: float) -> Dict[str, float]:
    if len(signal) < max(int(fs * 2), 64):
        return {
            "delta_rel": np.nan,
            "theta_rel": np.nan,
            "alpha_rel": np.nan,
            "beta_rel": np.nan,
            "gamma_rel": np.nan,
        }

    sig = signal - np.nanmean(signal)
    sig = sig[np.isfinite(sig)]
    if len(sig) < max(int(fs * 2), 64):
        return {
            "delta_rel": np.nan,
            "theta_rel": np.nan,
            "alpha_rel": np.nan,
            "beta_rel": np.nan,
            "gamma_rel": np.nan,
        }

    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    fft_vals = np.fft.rfft(sig)
    psd = (np.abs(fft_vals) ** 2) / n

    def band(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return np.trapz(psd[m], freqs[m]) if np.any(m) else np.nan

    total = band(1, 45)
    if not np.isfinite(total) or total <= 0:
        return {
            "delta_rel": np.nan,
            "theta_rel": np.nan,
            "alpha_rel": np.nan,
            "beta_rel": np.nan,
            "gamma_rel": np.nan,
        }

    delta = band(1, 4) / total
    theta = band(4, 8) / total
    alpha = band(8, 12) / total
    beta = band(13, 30) / total
    gamma = band(30, 45) / total

    return {
        "delta_rel": float(delta),
        "theta_rel": float(theta),
        "alpha_rel": float(alpha),
        "beta_rel": float(beta),
        "gamma_rel": float(gamma),
    }


def extract_eeg_metrics_for_session(session_dir: Path, study_row: pd.Series) -> Dict:
    muse_path = session_dir / "muse_preprocessed.csv"
    if not muse_path.exists():
        return {}

    usecols = [
        "unix_timestamp",
        "EEG_TP9",
        "EEG_AF7",
        "EEG_AF8",
        "EEG_TP10",
        "page",
    ]

    df = pd.read_csv(muse_path, usecols=lambda c: c in set(usecols))
    if df.empty:
        return {}

    df["unix_timestamp"] = pd.to_numeric(df["unix_timestamp"], errors="coerce")
    dt = df["unix_timestamp"].diff().median()
    fs = float(1.0 / dt) if pd.notna(dt) and dt > 0 else 256.0

    eeg_channels = ["EEG_TP9", "EEG_AF7", "EEG_AF8", "EEG_TP10"]

    def page_band_means(page_name: str) -> Dict[str, float]:
        sub = df[df["page"] == page_name]
        if sub.empty:
            return {
                f"{page_name}_delta_rel": np.nan,
                f"{page_name}_theta_rel": np.nan,
                f"{page_name}_alpha_rel": np.nan,
                f"{page_name}_beta_rel": np.nan,
                f"{page_name}_gamma_rel": np.nan,
            }

        band_rows = []
        for ch in eeg_channels:
            sig = pd.to_numeric(sub[ch], errors="coerce").to_numpy()
            band_rows.append(bandpower_relative(sig, fs))

        bdf = pd.DataFrame(band_rows)
        return {
            f"{page_name}_delta_rel": bdf["delta_rel"].mean(),
            f"{page_name}_theta_rel": bdf["theta_rel"].mean(),
            f"{page_name}_alpha_rel": bdf["alpha_rel"].mean(),
            f"{page_name}_beta_rel": bdf["beta_rel"].mean(),
            f"{page_name}_gamma_rel": bdf["gamma_rel"].mean(),
        }

    out = {
        "session_folder": session_dir.name,
        "incident_mode": bool(study_row["incident_mode"]),
        "AI_enabled": bool(study_row["AI"]),
        "eeg_sampling_rate_hz": fs,
    }

    for page in ["resting", "station", "station_ai_assitant", "charging"]:
        out.update(page_band_means(page))

    out["station_theta_alpha_ratio"] = out.get("station_theta_rel", np.nan) / out.get(
        "station_alpha_rel", np.nan
    )
    out["charging_beta_alpha_ratio"] = out.get("charging_beta_rel", np.nan) / out.get(
        "charging_alpha_rel", np.nan
    )
    out["station_alpha_minus_resting_alpha"] = out.get("station_alpha_rel", np.nan) - out.get(
        "resting_alpha_rel", np.nan
    )
    out["station_beta_minus_resting_beta"] = out.get("station_beta_rel", np.nan) - out.get(
        "resting_beta_rel", np.nan
    )

    return out


def summarize_group(df: pd.DataFrame, group_col: str, metric_cols: List[str]) -> pd.DataFrame:
    rows = []
    for g, sdf in df.groupby(group_col):
        row = {group_col: g, "n_sessions": len(sdf)}
        for c in metric_cols:
            row[f"{c}_mean"] = sdf[c].mean() if c in sdf else np.nan
            row[f"{c}_median"] = sdf[c].median() if c in sdf else np.nan
            row[f"{c}_std"] = sdf[c].std() if c in sdf else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_group_2way(df: pd.DataFrame, metric_cols: List[str]) -> pd.DataFrame:
    rows = []
    for (ai, incident), sdf in df.groupby(["AI_enabled", "incident_mode"]):
        row = {"AI_enabled": ai, "incident_mode": incident, "n_sessions": len(sdf)}
        for c in metric_cols:
            row[f"{c}_mean"] = sdf[c].mean() if c in sdf else np.nan
            row[f"{c}_median"] = sdf[c].median() if c in sdf else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def create_report(
    behavior_df: pd.DataFrame,
    gaze_df: pd.DataFrame,
    eeg_df: pd.DataFrame,
    cross_focus_df: pd.DataFrame,
    learning_df: pd.DataFrame,
    pre_post_focus_df: pd.DataFrame,
    output_path: Path,
):
    def ai_contrast(df: pd.DataFrame, col: str) -> Tuple[float, float, float]:
        s1 = df.loc[df["AI_enabled"], col].dropna()
        s0 = df.loc[~df["AI_enabled"], col].dropna()
        m1 = float(s1.mean()) if len(s1) else np.nan
        m0 = float(s0.mean()) if len(s0) else np.nan
        return m1, m0, (m1 - m0) if np.isfinite(m1) and np.isfinite(m0) else np.nan

    def incident_contrast(df: pd.DataFrame, col: str) -> Tuple[float, float, float]:
        s1 = df.loc[df["incident_mode"], col].dropna()
        s0 = df.loc[~df["incident_mode"], col].dropna()
        m1 = float(s1.mean()) if len(s1) else np.nan
        m0 = float(s0.mean()) if len(s0) else np.nan
        return m1, m0, (m1 - m0) if np.isfinite(m1) and np.isfinite(m0) else np.nan

    lines = []
    lines.append("# EV VR Study Inference Report")
    lines.append("")
    lines.append("## Dataset coverage")
    lines.append(f"- Sessions with behavior data: {len(behavior_df)}")
    lines.append(f"- Sessions with gaze data: {len(gaze_df)}")
    lines.append(f"- Sessions with EEG data: {len(eeg_df)}")
    lines.append("")

    lines.append("## Main contrasts (descriptive)")

    if not behavior_df.empty:
        m1, m0, d = ai_contrast(behavior_df, "selected_risky_rate")
        lines.append(
            f"- AI effect on risky kiosk selection rate: AI=True {m1:.3f}, AI=False {m0:.3f}, delta {d:.3f}"
        )

        m1, m0, d = ai_contrast(behavior_df, "risk_avoidance_rate_when_present")
        lines.append(
            f"- AI effect on risk avoidance when risky kiosks present: AI=True {m1:.3f}, AI=False {m0:.3f}, delta {d:.3f}"
        )

        m1, m0, d = incident_contrast(behavior_df, "selected_risky_rate")
        lines.append(
            f"- incident_mode effect on risky kiosk selection: incident=True {m1:.3f}, incident=False {m0:.3f}, delta {d:.3f}"
        )

        m1, m0, d = incident_contrast(behavior_df, "no_charge_or_low_charge_rate")
        lines.append(
            f"- incident_mode effect on low/no-charge outcomes: incident=True {m1:.3f}, incident=False {m0:.3f}, delta {d:.3f}"
        )

    if not gaze_df.empty:
        m1, m0, d = ai_contrast(gaze_df, "mean_pupil_station_pages_mm")
        lines.append(
            f"- AI effect on station-page pupil diameter: AI=True {m1:.3f}, AI=False {m0:.3f}, delta {d:.3f}"
        )

        m1, m0, d = ai_contrast(gaze_df, "saccade_rate_station_per_min")
        lines.append(
            f"- AI effect on station-page saccade rate proxy: AI=True {m1:.3f}, AI=False {m0:.3f}, delta {d:.3f}"
        )

    if not cross_focus_df.empty:
        m1, m0, d = ai_contrast(cross_focus_df, "kiosk_transition_rate_per_min")
        lines.append(
            f"- AI effect on kiosk transition rate (cross-focus): AI=True {m1:.3f}, AI=False {m0:.3f}, delta {d:.3f}"
        )

    if not eeg_df.empty:
        m1, m0, d = ai_contrast(eeg_df, "station_theta_alpha_ratio")
        lines.append(
            f"- AI effect on EEG theta/alpha in station pages: AI=True {m1:.3f}, AI=False {m0:.3f}, delta {d:.3f}"
        )

        m1, m0, d = incident_contrast(eeg_df, "charging_beta_alpha_ratio")
        lines.append(
            f"- incident_mode effect on charging beta/alpha: incident=True {m1:.3f}, incident=False {m0:.3f}, delta {d:.3f}"
        )

    if not learning_df.empty:
        lines.append("")
        lines.append("## AI learning-effect check (episode-level)")
        for _, r in learning_df.iterrows():
            lines.append(
                f"- {r['episode_group']}: n={int(r['n_episodes'])}, risky_rate={r['selected_risky_rate']:.3f}, "
                f"mean_charge={r['mean_charge_amount']:.3f}, low_no_charge_rate={r['no_charge_or_low_charge_rate']:.3f}"
            )

    if not pre_post_focus_df.empty:
        lines.append("")
        lines.append("## Cross-focus before vs after AI page (AI-enabled sessions)")
        lines.append(
            f"- Mean transition-rate change (post-pre): {pre_post_focus_df['delta_transition_rate_post_minus_pre'].mean():.3f} per min"
        )
        lines.append(
            f"- Mean entropy change (post-pre): {pre_post_focus_df['delta_entropy_post_minus_pre'].mean():.3f}"
        )
        lines.append(
            f"- Mean pupil change (post-pre): {pre_post_focus_df['delta_pupil_post_minus_pre'].mean():.3f} mm"
        )

    lines.append("")
    lines.append("## Interpretation guide")
    lines.append("- Higher selected_risky_rate means participants chose attack/anomaly kiosks more often.")
    lines.append("- Higher kiosk_transition_rate_per_min suggests more frequent switching between kiosks.")
    lines.append("- Pupil increase can indicate higher cognitive load or arousal.")
    lines.append("- Higher theta/alpha can reflect increased control demand; beta/alpha can reflect alert engagement.")
    lines.append("")
    lines.append("## Recommended focus for write-up")
    lines.append("- Primary one-variable analyses: AI main effect and incident_mode main effect separately.")
    lines.append("- Secondary reference table: AI x incident_mode to contextualize potential interaction trends.")
    lines.append("- Report effect direction and magnitude with confidence limits later if sample increases.")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    study_types_path = PREPROCESSED_DIR / "study_types.json"
    study_df = read_study_types(study_types_path)

    behavior_rows = []
    behavior_trials = []
    gaze_rows = []
    eeg_rows = []

    for _, srow in study_df.iterrows():
        session_dir = PREPROCESSED_DIR / srow["session_folder"]
        if not session_dir.exists():
            continue

        b, trials = extract_behavior_metrics_for_session(session_dir, srow)
        if b:
            behavior_rows.append(b)
        if not trials.empty:
            behavior_trials.append(trials)

        g = extract_gaze_metrics_for_session(session_dir, srow)
        if g:
            gaze_rows.append(g)

        e = extract_eeg_metrics_for_session(session_dir, srow)
        if e:
            eeg_rows.append(e)

    behavior_df = pd.DataFrame(behavior_rows)
    trials_df = pd.concat(behavior_trials, ignore_index=True) if behavior_trials else pd.DataFrame()
    gaze_df = pd.DataFrame(gaze_rows)
    eeg_df = pd.DataFrame(eeg_rows)
    learning_df = build_learning_effect_summary(trials_df)
    pre_post_focus_df = build_ai_pre_post_focus_summary(gaze_df)

    cross_focus_cols = [
        "session_folder",
        "incident_mode",
        "AI_enabled",
        "kiosk_transition_count",
        "kiosk_transition_rate_per_min",
        "kiosk_entropy",
        "kiosk1_dwell_sec",
        "kiosk2_dwell_sec",
        "kiosk3_dwell_sec",
    ]
    cross_focus_df = gaze_df[cross_focus_cols].copy() if not gaze_df.empty else pd.DataFrame(columns=cross_focus_cols)

    behavior_df.to_csv(OUTPUT_DIR / "behavior_session_level.csv", index=False)
    trials_df.to_csv(OUTPUT_DIR / "behavior_trial_level.csv", index=False)
    gaze_df.to_csv(OUTPUT_DIR / "gaze_session_level.csv", index=False)
    cross_focus_df.to_csv(OUTPUT_DIR / "cross_focus_session_level.csv", index=False)
    eeg_df.to_csv(OUTPUT_DIR / "eeg_session_level.csv", index=False)
    learning_df.to_csv(OUTPUT_DIR / "behavior_learning_effect_episode_groups.csv", index=False)
    pre_post_focus_df.to_csv(OUTPUT_DIR / "cross_focus_ai_pre_post_session_level.csv", index=False)

    if not pre_post_focus_df.empty:
        pd.DataFrame(
            [
                {
                    "n_sessions": len(pre_post_focus_df),
                    "delta_transition_rate_post_minus_pre_mean": pre_post_focus_df[
                        "delta_transition_rate_post_minus_pre"
                    ].mean(),
                    "delta_entropy_post_minus_pre_mean": pre_post_focus_df[
                        "delta_entropy_post_minus_pre"
                    ].mean(),
                    "delta_pupil_post_minus_pre_mean": pre_post_focus_df[
                        "delta_pupil_post_minus_pre"
                    ].mean(),
                }
            ]
        ).to_csv(OUTPUT_DIR / "cross_focus_ai_pre_post_summary.csv", index=False)

    behavior_metrics = [
        "selected_risky_rate",
        "risk_avoidance_rate_when_present",
        "mean_decision_time_station_sec",
        "mean_charge_amount",
        "no_charge_or_low_charge_rate",
    ]
    gaze_metrics = [
        "mean_pupil_station_pages_mm",
        "saccade_rate_station_per_min",
        "fixation_ratio_station",
        "ai_aoi_focus_ratio",
    ]
    cross_focus_metrics = ["kiosk_transition_rate_per_min", "kiosk_entropy"]
    eeg_metrics = ["station_theta_alpha_ratio", "charging_beta_alpha_ratio"]

    if not behavior_df.empty:
        summarize_group(behavior_df, "AI_enabled", behavior_metrics).to_csv(
            OUTPUT_DIR / "behavior_by_ai.csv", index=False
        )
        summarize_group(behavior_df, "incident_mode", behavior_metrics).to_csv(
            OUTPUT_DIR / "behavior_by_incident_mode.csv", index=False
        )
        summarize_group_2way(behavior_df, behavior_metrics).to_csv(
            OUTPUT_DIR / "behavior_by_ai_incident_mode.csv", index=False
        )

    if not gaze_df.empty:
        summarize_group(gaze_df, "AI_enabled", gaze_metrics).to_csv(
            OUTPUT_DIR / "gaze_by_ai.csv", index=False
        )
        summarize_group(gaze_df, "incident_mode", gaze_metrics).to_csv(
            OUTPUT_DIR / "gaze_by_incident_mode.csv", index=False
        )

    if not cross_focus_df.empty:
        summarize_group(cross_focus_df, "AI_enabled", cross_focus_metrics).to_csv(
            OUTPUT_DIR / "cross_focus_by_ai.csv", index=False
        )
        summarize_group(cross_focus_df, "incident_mode", cross_focus_metrics).to_csv(
            OUTPUT_DIR / "cross_focus_by_incident_mode.csv", index=False
        )

    if not eeg_df.empty:
        summarize_group(eeg_df, "AI_enabled", eeg_metrics).to_csv(
            OUTPUT_DIR / "eeg_by_ai.csv", index=False
        )
        summarize_group(eeg_df, "incident_mode", eeg_metrics).to_csv(
            OUTPUT_DIR / "eeg_by_incident_mode.csv", index=False
        )

    create_report(
        behavior_df=behavior_df,
        gaze_df=gaze_df,
        eeg_df=eeg_df,
        cross_focus_df=cross_focus_df,
        learning_df=learning_df,
        pre_post_focus_df=pre_post_focus_df,
        output_path=OUTPUT_DIR / "inference_report.md",
    )

    print("Inference completed.")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
