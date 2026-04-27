# Understanding EV Charging Interface Cyber Attacks Using Eye Tracking and Machine Learning

This project is a research-oriented implementation for studying risk-aware electric vehicle (EV) charging decisions in immersive virtual reality under infrastructure uncertainty.

The project models a sequential decision environment in which participants drive a virtual route, interact with EV charging kiosks, and make repeated charging choices under uncertain infrastructure conditions. This setup is designed to capture realistic trade-offs between charging strategy, perceived risk, and route continuity.

EVVR integrates a BeamNG.tech driving environment, an in-station interaction interface, and Python backend services for runtime orchestration, AI-assisted recommendations, and synchronized multimodal logging.

The platform supports controlled human-in-the-loop experiments with configurable study conditions (for example, AI support and incident framing), and enables downstream analysis across behavioral outcomes, eye-tracking dynamics, and EEG-derived indicators. The repository therefore serves both as an experimental runtime stack and as a reproducible analysis base for reporting and comparative studies.

## Folder Overview

- `backend/`: Main Python backend for BeamNG runtime orchestration, AI assistance, UI communication, audio, and logging.
- `frontendUI/`: Frontend/UI resources used for station interaction and related visuals.
- `Data Processing/`: Post-processing and inference scripts for behavior, gaze, and EEG analysis.
- `EV_mod/`: BeamNG game-modification files following BeamNG mod structure.

## Important Note on `EV_mod`

`EV_mod` is shared for code visibility and reference purposes.

It should **not** be used in production or by inexperienced users right now. These files modify BeamNG internals and can alter behavior or crash BeamNG if applied incorrectly.

Map and terrain modifications in this repository are **not fully packaged** as a complete standalone level release. The included assets and level edits are partial research-side modifications intended to be layered on top of an existing map installation.

This project requires the external **OGC TWO** map mod as a base dependency.

- OGC TWO map mod: https://www.beamng.com/resources/ogc-two-the-ultimate-map.30908/

## Setup Status

A stable public setup/installation flow is not finalized yet. Current project execution requires:

- a valid BeamNG.tech license,
- correct BeamNG mod placement/structure,
- and project-specific runtime configuration.

A safer, directly usable mod/package workflow is under development and will be updated in this repository.
