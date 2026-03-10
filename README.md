# AI-Driven Classification & Prediction of Blood Groups through Image Processing

This repository contains a lightweight, classical-ML baseline to support the project described in your document. It provides:

- Image preprocessing (resize keep-aspect, CLAHE)
- Feature extraction (HSV color histogram + LBP texture)
- Two classifiers (ABO and Rh) with SVM or Random Forest
- A CLI to prepare a labeling CSV, train, evaluate, and predict

The baseline is dataset-agnostic: you bring images and fill labels in the generated CSV.

## Folder structure

- `src/bg_classifier/`: library code
- `configs/default.yaml`: default configuration
- `tests/`: simple tests
- `requirements.txt`: pinned dependencies

## Quickstart

1. Install dependencies

```pwsh
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

2. Prepare a labeling CSV from your image folder

```pwsh
python -m src.bg_classifier.cli prepare-csv --input-dir path/to/images --out-csv dataset/labels.csv
```

Open `dataset/labels.csv` and fill `abo_label` with one of {A,B,AB,O} and `rh_label` with {Positive, Negative} for each image.

3. Train models

```pwsh
python -m src.bg_classifier.cli train --csv dataset/labels.csv --out artifacts --config configs/default.yaml --model-type svm
```

4. Evaluate

```pwsh
python -m src.bg_classifier.cli evaluate --csv dataset/labels.csv --models artifacts --config configs/default.yaml
```

5. Predict on new images

```pwsh
python -m src.bg_classifier.cli predict --models artifacts --images path\to\img1.jpg path\to\img2.png --config configs/default.yaml
```

## Notes

- This is a fast, classical baseline. For deep learning (CNN/ViT), add a PyTorch/TensorFlow pipeline later.
- You can tweak `configs/default.yaml` to adjust preprocessing and features.
- The `.docx` report generator is in `generate_blood_group_report.py`. Run it to regenerate the project write-up.

## Safety and Ethics

Use responsibly; this software is for research and educational purposes only and must not be used for clinical decision-making without proper validation and regulatory clearance.
