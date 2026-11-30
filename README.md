# Potato Leaf Disease Classification — PlantVillage Potato Subset
A CNN notebook, with a full 30-cell EDA and a
documented small verified run. The notebook CNN (6 layers, 40 epochs, GPU
P100) was **not** retrained locally — there is no TensorFlow/torch or GPU
in this environment. The verified run trains scikit-learn classifiers on
handcrafted features from all 2,152 images. Full detail: [`REPORT.md`](REPORT.md).
- **Dataset:** PlantVillage, potato-leaf subset — 2,152 JPGs, all 256×256 RGB: Early blight 1,000, Late blight 1,000, Healthy 152
- **Notebook:** `potato-leaf-disease-97-100.ipynb` (42 code cells, 0 markdown cells, executed, no errors, ~44 min)
- **Full report:** `REPORT.md`
## Results
The run below was trained only on training data, so there is no held-out test number to check against.
These numbers are the documented small run: 1,054 handcrafted features
(32×32 grayscale + RGB histograms + colour stats), StandardScaler + PCA
(233 components) + classifier, stratified 80/10/10 split, seed 42.
| Model | Train (n=1,721) | Validation (n=215) | Test (n=216) | Test precision (macro) | Test recall (macro) | Test F1 (macro) |
|---|---|---|---|---|---|---|
| LogReg | 0.9983 | 0.8465 | 0.8657 | 0.8806 | 0.8158 | 0.8427 |
| **SVM-RBF** | **1.0000** | **0.8791** | **0.9074** | **0.9352** | **0.8283** | **0.8672** |
| MLP | 1.0000 | 0.8605 | 0.8750 | 0.8750 | 0.7525 | 0.7892 |
5-fold CV (training set): LogReg 0.8722 ± 0.0080, SVM-RBF **0.9018 ± 0.0086**,
MLP 0.8995 ± 0.0082. Best model by validation: SVM-RBF, test **0.9074** —
source CNN. Train accuracy ≈ 1.0 vs validation ≈ 0.85–0.88 shows the
features memorise the training set; the held-out numbers are the honest
ones. Weakest point: Healthy recall is only 0.33 (validation, n=15) /
0.63 (test, n=16) — the healthy class has just 152 images.
## Sample images (one row per class)
![Sample grid](outputs/figures/eda07_sample_grid.png)
## Class balance
![Class balance](outputs/figures/eda05_class_balance.png)
Early blight 1,000 (46.47%), Late blight 1,000 (46.47%), Healthy 152
(7.06%). Diseased 2,000 (92.94%) vs Healthy 152 (7.06%).
## Train vs validation vs test accuracy
![Train vs validation vs test accuracy](outputs/figures/model_accuracy.png)
## Confusion matrices (SVM-RBF, validation + test)
![Confusion matrices](outputs/figures/confusion_matrices.png)
Main errors: Healthy → Late blight (8 of 15 in validation, 6 of 16 in
test) and Late → Early (10 in validation, 9 in test). No Early blight image
was ever predicted Healthy.
## Test predictions (SVM-RBF)
![Test predictions](outputs/figures/predictions_grid.png)
## Dataset
PlantVillage potato-leaf subset, local copy `data/PlantVillage/` (42 MB):
`Potato___Early_blight/` (1,000), `Potato___Late_blight/` (1,000),
`Potato___healthy/` (152). All images 256×256 RGB, JPG only, 0
byte-identical duplicates. EDA finding: Early blight is brightest (mean
grayscale intensity 136.88) and edgiest (Sobel 101.03), Late blight darkest
(117.80) and smoothest (74.66), Healthy greenest (green share 0.3817).
## What's inside
- `potato-leaf-disease-97-100.ipynb` — clean notebook: 42 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
handcrafted features (1,054 dims), 3 models + 5-fold CV, validation (confusion matrices, classification reports, prediction grid)
- `build_notebook.py` — script that builds the notebook
- `data/PlantVillage/` — dataset (2,152 images)
- `outputs/figures/` — 21 PNG charts
- `outputs/tables/` — 22 CSV tables (model comparison, CV, classification reports, EDA tables, …)
- `outputs/models/` — 3 fitted pipelines (`LogReg.joblib`, `SVM-RBF.joblib`, `MLP.joblib`) + `run_summary.txt`
## How to run
```bash
cd 24-potato-leaf-disease-97-100
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
potato-leaf-disease-97-100.ipynb \
--output potato-leaf-disease-97-100.ipynb \
--ExecutePreprocessor.timeout=7200
```
Runs in about 44 minutes and regenerates `outputs/figures/`,
`outputs/tables/` and `outputs/models/`. If it fails with `Errno 122 Disk
quota exceeded`, free quota headroom first and retry (the verified run had
to be staged in `/tmp` and copied back after two quota failures under
concurrent load — see `REPORT.md`).
## Source
Original notebook by **PriyaRK** (priyark), Apache 2.0:
**Limitations in one line:** the CNN was not retrained, so 0.9074 is
the small-run result, not the CNN's; the healthy class has only 152 images
(16 in test); the split is by image, not by plant; PlantVillage photos are
lab shots on uniform backgrounds, not field photos. Not an agricultural
diagnosis tool.
