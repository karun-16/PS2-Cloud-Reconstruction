# PS2: Generative AI Based Cloud Removal and Reconstruction from Satellite Imagery

Initial project scaffold for the **Bharatiya Antariksh Hackathon 2026** problem statement:

> Generative AI Based Cloud Removal and Reconstruction from Satellite Imagery

The goal of this project is to build a modular pipeline for satellite image cloud detection, cloud removal, and reconstruction. This repository currently contains the production-ready starting structure only. AI model architectures and training logic are intentionally left as placeholders for future hackathon development.

## Project Structure

```text
PS2/
├── data/
│   ├── cloudy/
│   ├── cloudfree/
│   ├── auxiliary/
│   └── masks/
├── models/
├── preprocessing/
├── training/
├── inference/
├── evaluation/
├── app/
├── outputs/
├── notebooks/
├── utils/
├── config/
├── tests/
├── requirements.txt
├── README.md
└── main.py
```

## Module Responsibilities

- `data/`: Local satellite imagery, masks, and auxiliary inputs.
- `models/`: Future model architecture definitions.
- `preprocessing/`: Dataset loading, transforms, tiling, normalization, and mask utilities.
- `training/`: Future training orchestration and experiment loops.
- `inference/`: Future prediction and reconstruction pipeline.
- `evaluation/`: Image quality and reconstruction metrics.
- `app/`: Streamlit-facing demo application.
- `outputs/`: Generated predictions, visualizations, and experiment artifacts.
- `notebooks/`: Exploratory analysis and prototyping notebooks.
- `utils/`: Shared path, logging, and helper utilities.
- `config/`: Central configuration and project constants.
- `tests/`: Structure and unit tests.

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Verify the Scaffold

```bash
python main.py
```

Expected output:

```text
PS2 Project Initialized Successfully
```

## Current Scope

This initial version provides:

- Clean folder structure.
- Placeholder Python modules.
- Basic dependency list.
- Project structure verification.

No AI models are implemented yet.
