from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "inference" / "outputs"


def cliffs_delta(x, y):
    x = pd.Series(x).dropna().to_numpy(dtype=float)
    y = pd.Series(y).dropna().to_numpy(dtype=float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    gt = 0
    lt = 0
    for xi in x:
        gt += np.sum(xi > y)
        lt += np.sum(xi < y)
    return (gt - lt) / (len(x) * len(y))


def median_iqr(s):
    s = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
    if len(s) == 0:
        return np.nan, np.nan, np.nan
    return float(s.median()), float(s.quantile(0.25)), float(s.quantile(0.75))


def robust_group_compare(df, group_col, metrics, label_true="True", label_false="False"):
    rows = []
    for m in metrics:
        a = pd.to_numeric(df.loc[df[group_col] == True, m], errors="coerce")
        b = pd.to_numeric(df.loc[df[group_col] == False, m], errors="coerce")
        ma, q1a, q3a = median_iqr(a)
        mb, q1b, q3b = median_iqr(b)
        rows.append(
            {
                "metric": m,
                f"{label_true}_median": ma,
                f"{label_true}_q1": q1a,
                f"{label_true}_q3": q3a,
                f"{label_false}_median": mb,
                f"{label_false}_q1": q1b,
                f"{label_false}_q3": q3b,
                "median_diff_true_minus_false": ma - mb if np.isfinite(ma) and np.isfinite(mb) else np.nan,
                "cliffs_delta_true_vs_false": cliffs_delta(a, b),
                f"n_{label_true}": int(a.dropna().shape[0]),
                f"n_{label_false}": int(b.dropna().shape[0]),
            }
        )
    return pd.DataFrame(rows)


def spearman_pairs(df, x_cols, y_cols):
    rows = []
    for x in x_cols:
        for y in y_cols:
            if x not in df.columns or y not in df.columns:
                continue
            d = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(d) < 5:
                r = np.nan
            else:
                r = d[x].corr(d[y], method="spearman")
            rows.append({"x_metric": x, "y_metric": y, "spearman_r": r, "n": len(d)})
    return pd.DataFrame(rows)


def modified_z_outliers(s):
    s = pd.to_numeric(pd.Series(s), errors="coerce")
    med = s.median(skipna=True)
    mad = np.median(np.abs(s.dropna() - med)) if s.notna().any() else np.nan
    if not np.isfinite(mad) or mad == 0:
        return pd.Series([False] * len(s), index=s.index)
    mz = 0.6745 * (s - med) / mad
    return mz.abs() > 3.5


def main():
    behavior = pd.read_csv(OUT / "behavior_session_level.csv")
    gaze = pd.read_csv(OUT / "gaze_session_level.csv")
    eeg = pd.read_csv(OUT / "eeg_session_level.csv")
    pre_post = pd.read_csv(OUT / "cross_focus_ai_pre_post_session_level.csv")

    merged = behavior.merge(gaze, on=["session_folder", "incident_mode", "AI_enabled"], how="inner")
    merged_eeg = behavior.merge(eeg, on=["session_folder", "incident_mode", "AI_enabled"], how="inner")

    gaze_key = [
        "mean_pupil_station_pages_mm",
        "saccade_rate_station_per_min",
        "fixation_ratio_station",
        "kiosk_transition_rate_per_min",
        "kiosk_entropy",
    ]

    behavior_key = [
        "selected_risky_rate",
        "risk_avoidance_rate_when_present",
        "no_charge_or_low_charge_rate",
        "mean_charge_amount",
        "mean_decision_time_station_sec",
    ]

    eeg_key = [
        "station_theta_alpha_ratio",
        "charging_beta_alpha_ratio",
        "station_alpha_minus_resting_alpha",
        "station_beta_minus_resting_beta",
    ]

    gaze_ai_robust = robust_group_compare(merged, "AI_enabled", gaze_key, "ai_true", "ai_false")
    gaze_incident_robust = robust_group_compare(merged, "incident_mode", gaze_key, "incident_true", "incident_false")
    eeg_ai_robust = robust_group_compare(merged_eeg, "AI_enabled", eeg_key, "ai_true", "ai_false")
    eeg_incident_robust = robust_group_compare(merged_eeg, "incident_mode", eeg_key, "incident_true", "incident_false")

    gaze_behavior_corr = spearman_pairs(merged, gaze_key, behavior_key)
    eeg_behavior_corr = spearman_pairs(merged_eeg, eeg_key, behavior_key)

    ai_prepost = pre_post.copy()
    for c in [
        "delta_transition_rate_post_minus_pre",
        "delta_entropy_post_minus_pre",
        "delta_pupil_post_minus_pre",
    ]:
        ai_prepost[c] = pd.to_numeric(ai_prepost[c], errors="coerce")

    prepost_rows = []
    for c in [
        "delta_transition_rate_post_minus_pre",
        "delta_entropy_post_minus_pre",
        "delta_pupil_post_minus_pre",
    ]:
        s = ai_prepost[c].dropna()
        prepost_rows.append(
            {
                "delta_metric": c,
                "n": len(s),
                "mean": s.mean() if len(s) else np.nan,
                "median": s.median() if len(s) else np.nan,
                "q1": s.quantile(0.25) if len(s) else np.nan,
                "q3": s.quantile(0.75) if len(s) else np.nan,
                "n_positive": int((s > 0).sum()) if len(s) else 0,
                "n_negative": int((s < 0).sum()) if len(s) else 0,
            }
        )
    prepost_summary = pd.DataFrame(prepost_rows)

    outlier_df = merged[["session_folder", "kiosk_transition_rate_per_min", "saccade_rate_station_per_min"]].copy()
    outlier_df["outlier_transition_rate"] = modified_z_outliers(outlier_df["kiosk_transition_rate_per_min"])
    outlier_df["outlier_saccade_rate"] = modified_z_outliers(outlier_df["saccade_rate_station_per_min"])

    gaze_ai_robust.to_csv(OUT / "deep_gaze_ai_robust.csv", index=False)
    gaze_incident_robust.to_csv(OUT / "deep_gaze_incident_robust.csv", index=False)
    eeg_ai_robust.to_csv(OUT / "deep_eeg_ai_robust.csv", index=False)
    eeg_incident_robust.to_csv(OUT / "deep_eeg_incident_robust.csv", index=False)
    gaze_behavior_corr.to_csv(OUT / "deep_gaze_behavior_spearman.csv", index=False)
    eeg_behavior_corr.to_csv(OUT / "deep_eeg_behavior_spearman.csv", index=False)
    prepost_summary.to_csv(OUT / "deep_ai_prepost_robust.csv", index=False)
    outlier_df.to_csv(OUT / "deep_gaze_outlier_flags.csv", index=False)

    def top_abs_corr(df, n=6):
        d = df.copy()
        d["abs_r"] = d["spearman_r"].abs()
        return d.sort_values("abs_r", ascending=False).head(n)

    top_gaze = top_abs_corr(gaze_behavior_corr)
    top_eeg = top_abs_corr(eeg_behavior_corr)

    lines = []
    lines.append("# Deep Gaze and EEG Inference")
    lines.append("")
    lines.append("## Coverage")
    lines.append(f"- Session-level merged behavior+gaze: {len(merged)}")
    lines.append(f"- Session-level merged behavior+eeg: {len(merged_eeg)}")
    lines.append("")

    lines.append("## Robust Gaze Inference (AI main effect)")
    for _, r in gaze_ai_robust.iterrows():
        lines.append(
            f"- {r['metric']}: median_diff={r['median_diff_true_minus_false']:.3f}, CliffDelta={r['cliffs_delta_true_vs_false']:.3f}"
        )
    lines.append("")

    lines.append("## Strongest Gaze-Behavior Links (Spearman)")
    for _, r in top_gaze.iterrows():
        rv = r["spearman_r"]
        rv_txt = f"{rv:.3f}" if pd.notna(rv) else "nan"
        lines.append(f"- {r['x_metric']} vs {r['y_metric']}: r={rv_txt}, n={int(r['n'])}")
    lines.append("")

    lines.append("## AI Pre/Post Page Shifts (Robust)")
    for _, r in prepost_summary.iterrows():
        lines.append(
            f"- {r['delta_metric']}: mean={r['mean']:.3f}, median={r['median']:.3f}, "
            f"IQR=[{r['q1']:.3f},{r['q3']:.3f}], pos={int(r['n_positive'])}, neg={int(r['n_negative'])}, n={int(r['n'])}"
        )
    lines.append("")

    lines.append("## Strongest EEG-Behavior Links (Spearman)")
    for _, r in top_eeg.iterrows():
        rv = r["spearman_r"]
        rv_txt = f"{rv:.3f}" if pd.notna(rv) else "nan"
        lines.append(f"- {r['x_metric']} vs {r['y_metric']}: r={rv_txt}, n={int(r['n'])}")
    lines.append("")

    outliers = outlier_df[(outlier_df["outlier_transition_rate"]) | (outlier_df["outlier_saccade_rate"])][
        "session_folder"
    ].tolist()
    lines.append("## Data Quality Flags")
    if outliers:
        lines.append("- Potential high-leverage gaze sessions: " + ", ".join(outliers))
    else:
        lines.append("- No strong modified-z outliers detected in transition/saccade rates.")

    lines.append("")
    lines.append("## Recommended Next Analyses")
    lines.append("- Trial-window gaze modeling aligned to exact station episode start/end rather than session aggregation.")
    lines.append("- AOI transition Markov matrices (K1/K2/K3/AI/EnterPoints) by condition with stationary distributions.")
    lines.append("- Survival-style time-to-safe-choice analysis using gaze features as predictors.")
    lines.append("- Joint multimodal model: behavior outcome ~ gaze strategy + EEG engagement + condition.")

    (OUT / "deep_gaze_eeg_inference.md").write_text("\n".join(lines), encoding="utf-8")

    print("Deep gaze/EEG inference generated.")
    print(f"Outputs in: {OUT}")


if __name__ == "__main__":
    main()
