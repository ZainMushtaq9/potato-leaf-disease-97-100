# Potato Leaf Disease Classification from Hand-Crafted Image Features

Classify potato leaf images — Early blight, Late blight, healthy — from 97 hand-crafted image features (DCT bands, LBP texture, ring and colour statistics) instead of raw pixels.

## Results

| Model | Features | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (3-fold) |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | hand-crafted | 0.9814 | 0.9685 | 0.9685 | 0.9685 | 0.9950 | 0.9820 |
| Logistic Regression | hand-crafted | 0.9582 | 0.9471 | 0.8973 | 0.9190 | 0.9952 | 0.9727 |
| XGBoost | hand-crafted | 0.9490 | 0.9501 | 0.8634 | 0.8968 | 0.9947 | 0.9529 |
| Random Forest | hand-crafted | 0.9350 | 0.9550 | 0.8443 | 0.8840 | 0.9897 | 0.9367 |
| PCA-150 + SVM | pixels 32×32 | 0.9234 | 0.9167 | 0.8269 | 0.8601 | 0.9775 | 0.9163 |
| PCA-150 + LogReg | pixels 32×32 | 0.9049 | 0.8681 | 0.8408 | 0.8533 | 0.9646 | 0.9035 |

- Test set: **431 held-out images** (Early blight 200, Late blight 200, healthy 31).
- The healthy class is the weakest (F1 0.9355) and the smallest — 152 images in the whole file against 1,000 per blight.
- Pixel-only models top out at 0.9234 with the same SVM that reaches 0.9814 on the hand-crafted features.
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test images.

## Data

Potato leaf images from the PlantVillage collection: 2,152 images (Early blight 1,000, Late blight 1,000, healthy 152), each described by 97 hand-crafted features and by 32×32 RGB pixels. The images and the extracted cache (`features.csv`, `pixels.npy`, `labels.npy`) are not shipped in the repository — place the cache files beside the notebook, or a local `PlantVillage` folder with the three class subfolders, before running.

![Sample leaf images, 3 per class](figures/sample-images.png)

![Confusion matrix, SVM (RBF)](figures/confusion-matrix.png)

![Per-class F1 score, SVM (RBF)](figures/per-class-f1.png)

![Random Forest feature importance, top 15](figures/feature-importance.png)

![PCA explained variance, 32×32 RGB pixels](figures/pca-explained-variance.png)

![Learning curve, SVM (RBF)](figures/learning-curve.png)

## Files

- `24-potato-leaf-disease-97-100-github.ipynb` — the full analysis, 32 code cells, executed with stored outputs (0 errors).
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's plot outputs: confusion-matrix.png, correlation-heatmap.png, dct-dc-vs-mean.png, feature-importance.png, green-excess-by-class.png, green-vs-red.png, learning-curve.png, mean-lbp-histogram.png, pca-explained-variance.png, per-class-f1.png, rgb-channel-histograms.png, sample-images.png.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, Pillow, SciPy, scikit-image, scikit-learn and XGBoost. Place the feature cache (`features.csv`, `pixels.npy`, `labels.npy`) — or a local `PlantVillage` folder — in the same folder as the notebook and run it top to bottom; it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
