# Leakage-Free Evaluation of GWO-Optimized Transfer Learning for Parkinson's Disease Detection from Hand Drawings

Code and fold assignments for the article *"A Leakage-Free Evaluation of GWO-Optimized Transfer Learning for Parkinson's Disease Detection from Hand Drawings"* (Applied Sciences, MDPI).

## Data

The images are not included in this repository. Download them from Kaggle:

- Original drawings (204 images, used in Experiment 2): https://www.kaggle.com/datasets/kmader/parkinsons-drawings
- Augmented version (3264 images, used in Experiment 1): https://www.kaggle.com/datasets/banilkumar20phd7071/handwritten-parkinsons-disease-augmented-data

Place the 204 original images in two folders, `Healthy/` and `Parkinson/`, and set `DATASET_DIR` in the notebooks.

## Contents

| Path | Description |
| --- | --- |
| `notebooks/experiment2_grouped_by_drawing.ipynb` | Experiment 2: frozen backbones, nested five-fold cross-validation grouped by drawing. Set `SEARCH_MODE` to `"default"`, `"random"` or `"gwo"` and `BACKBONE_NAME` to one of the six models. |
| `notebooks/experiment2_grouped_by_volunteer.ipynb` | Sensitivity analysis: the same pipeline with all splits grouped by volunteer code (from the file names, e.g. `V01HE01` → `V01H`). |
| `notebooks/gradcam.ipynb` | Grad-CAM maps for two correctly and two incorrectly classified drawings per model. |
| `analysis/compute_tables.py` | Summary metrics (mean ± SD over folds) and per-model accuracy differences with 95% bootstrap confidence intervals (5000 resamples of volunteer codes). |
| `data/fold_assignments.csv` | Outer fold and role (`train`, `val`, `test`) of every image for both groupings (`drawing`, `volunteer_code`). |

## Settings (Experiment 2)

- Backbones: DenseNet121, EfficientNetB0, InceptionV3, MobileNetV2, ResNet50, Xception (ImageNet weights, frozen).
- Splits: in each outer fold, training 64%, validation 16%, test 20%; random seed 42.
- Heads: default head (one hidden layer, 256 ReLU neurons, Adam, learning rate 0.001), random search, and GWO (6 wolves, 4 iterations; 30 evaluations per fold for both searches).
- Fitness: validation accuracy. The selected head is tested once on the outer test fold.

## Reproducing the tables

1. Run the notebooks for every backbone and head (`default`, `random`, `gwo`) with both groupings.
2. Run `python analysis/compute_tables.py <results folder>`.

Note: GPU computations are not fully deterministic, so repeated runs can differ slightly (about one validation image).

## Citation

Please cite the article if you use this code.
