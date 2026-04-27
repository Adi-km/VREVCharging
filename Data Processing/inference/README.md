# EV VR Study Inference

This folder contains a standalone inference pipeline for your EV-VR study.

## What this produces

- Session-level behavioral metrics from interaction logs
- Eye-tracking attention metrics (pupil, saccade/fixation proxies)
- Cross-focus metrics (kiosk-to-kiosk transitions)
- EEG feature summaries with resting-baseline reference
- Group summaries by:
  - AI only
  - incident_mode only
  - AI x incident_mode (reference)
- A compact interpretation report

## Inputs (read-only)

- `pre_processed_data/study_types.json`
- `pre_processed_data/session_*/interactions_preprocessed.csv`
- `pre_processed_data/session_*/varjo_gaze_preprocessed.csv`
- `pre_processed_data/session_*/muse_preprocessed.csv` (when available)

## Run

From workspace root:

```powershell
py -m pip install -r inference/requirements.txt
py inference/run_inference.py
```

## Outputs

All outputs are written under `inference/outputs/`:

- `behavior_session_level.csv`
- `behavior_by_ai.csv`
- `behavior_by_incident_mode.csv`
- `behavior_by_ai_incident_mode.csv`
- `gaze_session_level.csv`
- `gaze_by_ai.csv`
- `gaze_by_incident_mode.csv`
- `cross_focus_session_level.csv`
- `cross_focus_by_ai.csv`
- `cross_focus_by_incident_mode.csv`
- `eeg_session_level.csv`
- `eeg_by_ai.csv`
- `eeg_by_incident_mode.csv`
- `inference_report.md`

## Notes

- Because participant count is small, the pipeline emphasizes descriptive inference and effect-size-like contrasts instead of heavy inferential testing.
- The script is robust to missing EEG files and partially missing trial events.
