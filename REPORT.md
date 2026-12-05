# Potato Leaf Disease Classification from Hand-Crafted Image Features

## 1. Title

Potato Leaf Disease Classification: Early Blight, Late Blight and Healthy Leaves from 97 Hand-Crafted Image Features

## 2. Abstract

This project classifies potato leaf images into three classes — Early blight, Late blight and healthy — using 97 hand-crafted features computed from each image instead of raw pixels or a convolutional network. The features combine DCT frequency bands, local binary patterns (LBP), ring and quadrant intensity statistics, Sobel edge measures, Otsu-mask statistics and RGB colour histograms. The data are 2,152 images: 1,000 Early blight, 1,000 Late blight and only 152 healthy. The split is stratified 80/20 (1,721 train / 431 test).

An RBF support-vector machine on the hand-crafted features is best: test accuracy **0.9814**, macro precision, recall and F1 of **0.9685**, macro one-vs-rest ROC-AUC **0.9950**, with 3-fold cross-validation accuracy **0.9820**. Logistic Regression reaches 0.9582, XGBoost 0.9490 and Random Forest 0.9350. A pixel-only baseline — PCA with 150 components on 32×32 RGB pixels — reaches only 0.9234 with the same SVM, showing the hand-crafted features carry signal the raw pixels do not expose at this size. The final three-sample demo scores 3/3. The honest limit is the healthy class: 31 test images, the lowest per-class F1 (0.9355), and only 152 healthy images in the whole file.

## 3. Gap

Two facts shape this problem and both are easy to miss if the file is treated as a balanced three-class task.

First, the classes are badly imbalanced where it matters most. The two blights have 1,000 images each; the healthy class has 152 — 7.1% of the data and 31 images in the test set. A model can score above 0.93 overall while still being weak on the one class a farmer most needs to recognise correctly (a healthy leaf misclassified as blight means wasted spraying; a blight leaf called healthy means a missed infection).

Second, raw pixels are a weak representation at this scale. Flattened 32×32 RGB pixels (3,072 values per image) with 150 PCA components keep 90.23% of the variance yet top out at 0.9234 test accuracy with the same SVM that reaches 0.9814 on hand-crafted features. What was missing was a feature set built from what plant pathologists actually look at — lesion texture, colour shifts, edge density and the spatial pattern of damage across the leaf — and an evaluation that reports the healthy class separately instead of hiding it inside one accuracy number.

## 4. Innovation

The innovation is the 97-feature representation, computed once per image and cached so the heavy extraction never runs twice:

- **DCT frequency bands (17 features):** the DC coefficient plus 16 zigzag band energies from a 2-D discrete cosine transform — blight lesions change the leaf's frequency content.
- **Local binary patterns (10 features):** a uniform-LBP histogram capturing lesion texture at the pixel-neighbourhood scale.
- **Spatial structure (17 features):** eight concentric ring means, ring centre-periphery differences and ratios, quadrant means and left-right / top-bottom symmetry — damage is rarely uniform across a leaf.
- **Edge and mask statistics (11 features):** Sobel edge mean and standard deviation, edge-fraction thresholds, Otsu mask fraction, dark/bright pixel fractions and the centre-region mean.
- **Colour (32 features):** per-channel means and standard deviations, 8-bin histograms for R, G and B, and green-excess ratios — blight yellows and browns the leaf.
- **Intensity (10 features):** mean, standard deviation, max, min, five percentiles and the raw mean.

On top of that representation the winning model is deliberately simple: an RBF SVM (C=10) with `class_weight="balanced"` so the 152 healthy images are not drowned by the 2,000 blight images, with standardised features inside the pipeline. No convolutional network, no augmentation, no pre-training — the features do the work.

## 5. Methodology

1. **Load** the cached feature extraction when present (`features.csv`, `pixels.npy`, `labels.npy`): 2,152 images, 97 hand-crafted features, 32×32 RGB pixels (3,072 values) per image. Without the cache, features are extracted from the PlantVillage image folders (`Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy`) by the extraction code in the notebook.
2. **Explore**: 97 numeric feature columns, 0 missing values, 0 exact duplicate feature rows; class counts Early blight 1,000, Late blight 1,000, healthy 152; per-class feature-group means (DCT, LBP, colour); strongest correlations with the class label (ring_3 −0.643, sob_mean −0.636, edge02 −0.632, ring_2 −0.632, sob_std −0.626).
3. **Clean**: drop exact duplicate feature rows — 0 removed; missing values after cleaning 0; shape after cleaning (2,152, 97).
4. **Split**: stratified 80/20 split, `random_state=42`: train 1,721 images, test 431 images (Early blight 200, Late blight 200, healthy 31). Pixel arrays are split with the same indices (train 1,721 × 3,072, test 431 × 3,072).
5. **Train** six models: on the 97 hand-crafted features — SVM (RBF, C=10, `class_weight="balanced"`, probability on), Random Forest (300 trees, `class_weight="balanced_subsample"`), XGBoost (300 trees, max depth 6, learning rate 0.08), Logistic Regression (C=1.0, max_iter 3,000); on the pixels — PCA-150 + SVM and PCA-150 + Logistic Regression. Features are standardised inside each pipeline.
6. **Validate** with 3-fold stratified cross-validation on the training set, plus a learning curve for the SVM (3-fold, 5 training sizes).
7. **Evaluate** on the 431 held-out test images: accuracy, macro precision, recall, F1 and one-vs-rest ROC-AUC per model, classification report and confusion matrix for the best model, per-class F1, Random Forest feature importance, PCA explained-variance check (50 components 0.7859, 100 components 0.8640, 150 components 0.9023), train-vs-test gaps, and prediction-confidence summary. All metrics are saved to `results_summary.csv`.

## 6. Dataset

Potato leaf images from the PlantVillage collection: three folders, one per class, with 97 hand-crafted features extracted per image. The image files and the extracted cache are not shipped in the repository; the notebook loads the local cache (`features.csv`, `pixels.npy`, `labels.npy`) when present and otherwise extracts features from a local `PlantVillage` folder.

| Item | Value |
|---|---|
| Images | 2,152 |
| Early blight | 1,000 images (46.5%) |
| Late blight | 1,000 images (46.5%) |
| Healthy | 152 images (7.1%) |
| Hand-crafted features | 97 per image |
| Pixels per image | 32×32 RGB (3,072 values) |
| Missing values | 0 |
| Exact duplicate feature rows | 0 |
| Rows removed in cleaning | 0 |
| Train / test images | 1,721 / 431 (Early blight 200, Late blight 200, healthy 31) |

Per-class means show the signal the features capture. Green excess over red: Early blight 4.516, Late blight 1.544, healthy 7.574. Mean green channel: Early blight 141.226, Late blight 119.281, healthy 132.420. DCT DC coefficient: Early blight 8,762.784, Late blight 7,498.221, healthy 8,183.108. Late blight leaves are darker and less green than the other two classes, which is why colour and ring features rank high in the correlation list.

![Correlation heatmap, hand-crafted features](figures/correlation-heatmap.png)

![RGB channel histograms by class](figures/rgb-channel-histograms.png)

![Green excess over red, by class](figures/green-excess-by-class.png)

![Green vs red channel means, coloured by class](figures/green-vs-red.png)

![DCT DC vs mean intensity, coloured by class](figures/dct-dc-vs-mean.png)

![Sample leaf images, 3 per class](figures/sample-images.png)

![Mean LBP histogram by class](figures/mean-lbp-histogram.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the decimals shown.

### Model comparison (test set, n = 431)

| Model | Features | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro, OvR) | CV accuracy (3-fold) |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | hand-crafted | 0.9814 | 0.9685 | 0.9685 | 0.9685 | 0.9950 | 0.9820 |
| Logistic Regression | hand-crafted | 0.9582 | 0.9471 | 0.8973 | 0.9190 | 0.9952 | 0.9727 |
| XGBoost | hand-crafted | 0.9490 | 0.9501 | 0.8634 | 0.8968 | 0.9947 | 0.9529 |
| Random Forest | hand-crafted | 0.9350 | 0.9550 | 0.8443 | 0.8840 | 0.9897 | 0.9367 |
| PCA-150 + SVM | pixels 32×32 | 0.9234 | 0.9167 | 0.8269 | 0.8601 | 0.9775 | 0.9163 |
| PCA-150 + LogReg | pixels 32×32 | 0.9049 | 0.8681 | 0.8408 | 0.8533 | 0.9646 | 0.9035 |

Best model by test accuracy: **SVM (RBF) on the hand-crafted features**. The pixel-only models are 6–8 points worse than the same algorithms on hand-crafted features, which is the central empirical result of this notebook.

### Classification report — SVM (RBF), test set (n = 431)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Early blight | 0.9851 | 0.9950 | 0.9900 | 200 |
| Late blight | 0.9848 | 0.9750 | 0.9799 | 200 |
| healthy | 0.9355 | 0.9355 | 0.9355 | 31 |
| **Accuracy** | | | **0.9814** | **431** |
| Macro avg | 0.9685 | 0.9685 | 0.9685 | 431 |
| Weighted avg | 0.9814 | 0.9814 | 0.9814 | 431 |

The healthy class is the weakest (F1 0.9355 against 0.9900 and 0.9799) — exactly the class with only 31 test images.

![Confusion matrix, SVM (RBF)](figures/confusion-matrix.png)

![Per-class F1 score, SVM (RBF)](figures/per-class-f1.png)

### Feature importance (Random Forest, top 15)

| Feature | Importance |
|---|---|
| lbp_0 | 0.0485 |
| r_hist_2 | 0.0460 |
| b_hist_6 | 0.0409 |
| lbp_5 | 0.0385 |
| lbp_9 | 0.0365 |
| green_excess_r | 0.0358 |
| g_hist_6 | 0.0302 |
| ring_2 | 0.0300 |
| sob_std | 0.0295 |
| lbp_8 | 0.0281 |
| ring_3 | 0.0272 |
| dct_band_1 | 0.0232 |
| dct_band_2 | 0.0228 |
| lbp_3 | 0.0222 |
| green_excess_b | 0.0209 |

Importance is spread across texture (LBP), colour histograms, green excess, rings and DCT bands — no single feature dominates, which is why the full 97-feature set beats the pixel baseline.

![Random Forest feature importance, top 15](figures/feature-importance.png)

PCA on the 32×32 RGB pixels explains 0.7859 of the variance with 50 components, 0.8640 with 100 and 0.9023 with 150 — yet the PCA models still trail the hand-crafted features by 6–8 accuracy points.

![PCA explained variance, 32×32 RGB pixels](figures/pca-explained-variance.png)

## 8. Validation

- **Cross-validation:** 3-fold stratified CV on the training set only. SVM (RBF) 0.9820 ± 0.0059, Logistic Regression 0.9727 ± 0.0008, XGBoost 0.9529 ± 0.0079, Random Forest 0.9367 ± 0.0097, PCA-150 + SVM 0.9163 ± 0.0038, PCA-150 + LogReg 0.9035 ± 0.0092. CV and test accuracy agree within 0.009 for the best model, so the test result is not a lucky split.
- **Train/test gap:** SVM (RBF) train 1.0000, test 0.9814, gap 0.0186. Logistic Regression train 0.9971, test 0.9582, gap 0.0389. XGBoost train 1.0000, test 0.9490, gap 0.0510. Random Forest train 1.0000, test 0.9350, gap 0.0650. PCA-150 + SVM train 1.0000, test 0.9234, gap 0.0766. PCA-150 + LogReg train 0.9936, test 0.9049, gap 0.0887.
- **Overfit / underfit verdict:** mild overfitting at most. The best model's train accuracy is 1.0000 against a test accuracy of 0.9814 (gap 0.0186) and a CV score of 0.9820 that matches the test score — the SVM generalises; the training-set 1.0 reflects that an RBF kernel with C=10 can separate the training images, not that the test score is inflated. The pixel models show the largest gaps (up to 0.0887), so they overfit more, not less.
- **Prediction confidence:** on the test set the best model's mean maximum probability is 0.9767; 92.58% of test rows have confidence at or above 0.90 and none fall below 0.50.
- **Honest reading of 0.9814:** the score is real under the stated protocol, and its limits are the healthy class and the data size. Healthy has 152 images total and 31 in the test set, so its 0.9355 F1 carries a wide uncertainty; the two blights are measured on 200 test images each. The score also says nothing about other potato varieties, field lighting or phone cameras — these are curated PlantVillage images.
- **Data quality:** 0 missing values and 0 exact duplicate feature rows; cleaning removed 0 rows.

![Learning curve, SVM (RBF)](figures/learning-curve.png)

## 9. Final prediction demo

The last notebook cell runs the best model (SVM (RBF), test accuracy 0.9814) live on the first three held-out test images, taken in order, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | Late blight | Late blight | CORRECT |
| 2 | Early blight | Early blight | CORRECT |
| 3 | Early blight | Early blight | CORRECT |

**Correct: 3 / 3.**

## 10. Future plan

1. **More healthy images:** the single biggest weakness is the 152-image healthy class. Collect or augment healthy leaves until the class is comparable in size, then re-check the healthy F1 (currently 0.9355 on 31 test images).
2. **Cross-variety test:** hold out one potato variety or one imaging condition entirely and test on it, so the score measures generalisation across conditions rather than within one curated collection.
3. **Feature pruning:** the Random Forest importance is spread thinly across all 97 features; test whether the top 30–40 keep the 0.9814, which would make the model cheaper to run on a phone.
4. **Compare against a small CNN:** train a compact convolutional network on the same split with the same 80/20 protocol and see whether it beats the 0.9814 hand-crafted result or merely matches it at higher cost.
5. **Calibration check:** the model is highly confident (mean max probability 0.9767); measure calibration error before using its probabilities to decide when to spray.
6. **Per-leaf deployment test:** evaluate on field photos taken with a phone camera, which differ in lighting, background and resolution from the curated images used here.

## 11. References

- PlantVillage potato leaf images — `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy` folders; 2,152 images used here. (Data provenance; the images and the extracted feature cache are loaded as local files alongside the notebook.)
- Scikit-learn — SVC, RandomForestClassifier, LogisticRegression, PCA, StandardScaler, StratifiedKFold cross-validation, learning curves, classification metrics.
- XGBoost — XGBClassifier (gradient-boosted trees).
- scikit-image — local binary patterns, Otsu thresholding, Sobel edges.
- SciPy — 2-D discrete cosine transform for the DCT band features.
- NumPy / pandas / Matplotlib / Seaborn / Pillow — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `24-potato-leaf-disease-97-100-github.ipynb` — 32 code cells, all executed with stored outputs (execution counts 1–32, 0 errors). Run top to bottom; it regenerates `results_summary.csv`.
- **Files needed in the same folder:** the extracted feature cache `features.csv` (2,152 rows × 97 features), `pixels.npy` (2,152 × 3,072) and `labels.npy` (2,152) — or, without the cache, a local `PlantVillage` folder with the three class subfolders, from which the notebook extracts the same 97 features. Neither the cache files nor the images are shipped in the repository; place them beside the notebook before running.
- **Environment:** Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, Pillow, SciPy, scikit-image, scikit-learn and XGBoost. Random seeds are fixed (`random_state=42`) for the split, the SVM, the forest, XGBoost, PCA and the learning curve, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=42`; train 1,721 images, test 431 images (Early blight 200, Late blight 200, healthy 31).
- **Expected outputs:** SVM (RBF) test accuracy 0.9814 with CV 0.9820; Logistic Regression test 0.9582; PCA-150 + SVM test 0.9234; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
