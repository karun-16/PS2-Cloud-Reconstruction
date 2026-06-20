# PS2: Generative AI Based Cloud Removal and Reconstruction from Satellite Imagery

Initial project scaffold for the **Bharatiya Antariksh Hackathon 2026** problem statement:

> Generative AI Based Cloud Removal and Reconstruction from Satellite Imagery

The goal of this project is to build a modular pipeline for satellite image cloud detection, cloud removal, and reconstruction. This repository currently contains the production-ready starting structure and dataset-readiness utilities only. AI model architectures and training logic are intentionally left as placeholders for future hackathon development.

## Project Structure

```text
PS2/
|-- data/
|   |-- cloudy/
|   |-- cloudfree/
|   |-- auxiliary/
|   |-- masks/
|   `-- samples/
|-- models/
|-- preprocessing/
|-- training/
|-- inference/
|-- evaluation/
|-- app/
|-- outputs/
|   |-- checkpoints/
|   |-- logs/
|   |-- masks/
|   |-- predictions/
|   |-- reports/
|   `-- visualizations/
|-- notebooks/
|-- utils/
|-- config/
|   |-- config.py
|   |-- settings.py
|   `-- __init__.py
|-- tests/
|-- dataset_manager.py
|-- requirements.txt
|-- README.md
`-- main.py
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
- `config/`: Central configuration architecture and backward-compatible project constants.
- `tests/`: Structure and unit tests.
- `dataset_manager.py`: Dataset folder checks, file counts, and cloudy/cloudfree pair validation.
- `pipeline.py`: Main pipeline integration for sample loading, cloud-mask generation, and output writing.

## Configuration

The configuration architecture lives in `config/config.py` and stores:

- Project name and version.
- Dataset paths.
- Output paths.
- Image defaults.
- Logging settings.
- Future model placeholders.

`main.py` loads the configuration, creates configured folders if they are missing, verifies the structure, and prints a concise configuration status.

## Current Pipeline

The current integrated pipeline performs:

- Configuration loading.
- Dataset verification.
- Supported sample image discovery from `data/samples/`.
- Sample image loading.
- Baseline cloud detection using a simple brightness/whiteness heuristic.
- Cloud mask saving to `outputs/`.
- Connected cloud-region extraction.
- Per-region area, centroid, bounding-box, and contour computation.
- Cloud-region boundary visualization saving to `outputs/`.
- Cloud-region metadata JSON saving to `outputs/reports/`.
- Cloud-region extraction by applying the cloud mask.
- Masked image saving to `outputs/`.
- JSON run report saving to `outputs/reports/`.
- Cloud coverage printing.

Reconstruction is intentionally marked as `NOT_RUN`.

## Dataset Layout

Place paired imagery with matching filenames in:

- `data/cloudy/`: Cloud-affected input images.
- `data/cloudfree/`: Matching cloud-free target images.
- `data/auxiliary/`: Optional metadata, additional bands, or supporting files.
- `data/masks/`: Optional cloud masks or training masks.
- `data/samples/`: Sample images for running the current cloud-detection and mask-application pipeline.

Scaffold files such as `.gitkeep` are ignored by the dataset counter, so empty folders are reported as empty.

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Run the Pipeline

```bash
python main.py
```

Example output:

```text
===============================
PS2 Cloud Reconstruction
========================

Sample Image Loaded

Filename: hyderabad_liss4.png
Width: 1920
Height: 1080

Cloud Detection Completed

Cloud Region Extraction Completed

Cloud Regions Detected: 8877
Largest Region: 84432 pixels
Average Region Size: 55.64 pixels

Applying Cloud Mask...
Masked Image Generated.

Cloud Coverage: 23.82%

Output Saved: D:\PS2\outputs\hyderabad_liss4_cloud_mask.png
Masked Image Saved: D:\PS2\outputs\hyderabad_liss4_masked.png
Region Visualization Saved: D:\PS2\outputs\hyderabad_liss4_cloud_regions.png
Metadata Saved: D:\PS2\outputs\reports\hyderabad_liss4_cloud_regions.json

Pipeline Successful

===============================
```

You can also run the dataset manager directly:

```bash
python dataset_manager.py
```

## Current Scope

This initial version provides:

- Clean folder structure.
- Placeholder Python modules.
- Basic dependency list.
- Project structure verification.
- Configuration loading, folder creation, and settings validation.
- Dataset folder validation and paired filename reporting.
- Integrated sample-image cloud detection, cloud-region extraction, cloud-mask output saving, and masked-image preparation.

No reconstruction model, inpainting, image synthesis, or hallucinated-pixel generation is implemented yet.
