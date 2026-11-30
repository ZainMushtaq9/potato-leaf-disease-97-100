# Potato Leaf Disease Classification — PlantVillage Potato Subset
## Complete Report
**Notebook:** `potato-leaf-disease-97-100.ipynb` (42 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42
**Total runtime of the verified run:** 2633.7 s (about 44 minutes)
**What happened in this resume (29 November 2026):** the first worker was cut
off by a VM restart after writing the notebook (42 code cells, 30 EDA cells)
and most of the outputs, but the notebook itself was never executed — all 42
`cv_table.csv`, `model_accuracy.png` and `predictions_grid.png` from the
final cells were missing. Two fixes were made before re-execution, and only
those two cells changed: (1) the run-summary text in the SAVE-MODELS cell had
the validation and test sizes swapped ("train 1721 / val 216 / test 215") —
corrected to "train 1721 / val 215 / test 216", which is what the split
actually is; (2) the VERIFY cell used to read the notebook file from disk
mid-run, but during `nbconvert` that file is still the pre-execution copy, so
it would always report "42 code cells without output" even on a clean run —
it now reports only what the run itself produced, and the cell/output counts
are checked on the saved notebook afterwards. The notebook was regenerated
from `build_notebook.py` and the diff confirmed only those two cells changed.
**Disk-quota interruption (29 November 2026):** two direct re-executions in
this folder failed with `OSError: [Errno 122] Disk quota exceeded` — the
first after about 16 minutes (during model fitting), the second after about
4 minutes (while writing `eda23_healthy_grid.png`) — while 15+ sibling
notebook jobs were writing concurrently and home-directory writes were
refused everywhere (`df` still showed 40 GB free on the device, so this was
a quota, not a full disk). The successful run was therefore staged in `/tmp`
(`/tmp/potato24_stage`, data + notebook copied there), executed there with
exit code 0, and copied back to this folder; the copy-back was verified with
`sha256sum` on the notebook and key tables and a recursive `diff -r` of
`outputs/` against the staging copy (identical). To make room for the
copy-back, the previous worker's partial `outputs/figures/` and
`outputs/tables/` were deleted only after being backed up to
`/tmp/potato24_backup/`; every output file in this folder now comes from the
single successful staged run. No result in this report comes from the
interrupted runs.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| original runtime | GPU P100, 3m 47s; 17,593 views; 36 comments |
| Dataset used | PlantVillage (dataset, datasetId 414960 in the file's metadata) — potato subset only |
| Models | 6-layer CNN, 40 epochs, batch 32, 256×256 images |
**Important note on the file:** The downloaded source `.ipynb`
contains **30 code cells, 7 markdown cells and 0 stored outputs** (all
execution counts are empty). That means **no accuracy or other result can be
read from the file itself** — there is no measured number written in the
file to copy. The "97–100%" claim exists only as words: in the notebook
title and in the conclusion markdown ("Achieved 97-100% accuracy in
classifying potato leaf diseases using a CNN model"). Section 5 therefore
measured. Nothing in this report is copied from a claim that does not exist
in the file.
What the code does (by cell number in the downloaded file):
- **Cells 0–1:** problem statement (early blight and late blight are the
major potato-leaf diseases) and imports (TensorFlow/Keras, matplotlib,
numpy, pathlib).
- **Cells 2–7:** lists `../input/plant-village/PlantVillage`, copies the
three potato folders (`Potato___Early_blight`, `Potato___Late_blight`,
`Potato___healthy`) into the working directory.
- **Cells 8–12:** global settings — `Image_Size = 256`, `Batch_Size = 32`,
`Channels = 3`, `Epochs = 40`; builds the dataset with
`image_dataset_from_directory` (shuffle on); reads the class names and
the number of batches.
- **Cells 13–18:** plots 12 sample images; splits the dataset 80/10/10
with `shuffle_size=10000, seed=10`; caches, shuffles and prefetches each
split.
- **Cells 19–21:** preprocessing — resize to 256×256 and rescale to 1/255;
augmentation — random horizontal+vertical flip, random rotation 0.5.
- **Cells 22–26:** model — `Sequential` with Conv2D 16 → MaxPool, Conv2D
64 → MaxPool, Conv2D 128 → MaxPool, Conv2D 64 → MaxPool, Conv2D 128 →
MaxPool, Conv2D 64 → MaxPool (all 3×3, relu), Flatten, Dense(128, relu),
Dense(64, softmax); compiled with Adam and
`SparseCategoricalCrossentropy`; trained 40 epochs with validation data.
- **Cells 27–30:** `model.evaluate(train_data)` — evaluated on the
**training** data only, never on the test split; inspects the training
history.
- **Cells 31–35:** training/validation accuracy and loss plots; a 3×3 grid
of train-batch predictions with confidence.
- **Cell 36 (markdown):** conclusion — "Achieved 97-100% accuracy…",
plus claims about scalability, mobile/drone integration and future work.
**Two defects in the model, recorded here because they matter for
anyone running the original code:** (1) the final layer is
`Dense(64, activation='softmax')` for a **3-class** problem — 64 outputs
where 3 are needed; (2) `input_shape` is given as
`(Batch_Size, Image_Size, Image_Size, Channels)`, i.e. it includes the
batch dimension. Neither defect was "fixed" in this run, because
the CNN was not retrained at all (see Section 4).
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | PlantVillage — **potato-leaf subset only** (the full PlantVillage collection covers many crops; only the three potato folders were used, exactly ) |
| Local copy in this repo | `data/PlantVillage/` — 2,152 JPG files, 42 MB |
| Classes | **3** — `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy` |
| Images | **2,152** — Early blight **1,000 (46.47%)**, Late blight **1,000 (46.47%)**, Healthy **152 (7.06%)** |
| Binary split | Diseased **2,000 (92.94%)** vs Healthy **152 (7.06%)** — the healthy class is very small |
| Image size | **All 2,152 images are 256×256 RGB** (exactly one distinct size, aspect ratio 1.0 everywhere) |
| File formats | JPG only (2,152 files, 1 distinct extension) |
| Duplicates | **0 byte-identical duplicates** (2,152 distinct md5 hashes) |
| Filename codes | `RS_Early.B` (1,000), `RS_LB` (1,000), `RS_HL` (152) — one code per class |
| Train / val / test split | Stratified 80/10/10, seed 42 → train **1,721** (800 / 800 / 121), validation **215** (100 / 100 / 15), test **216** (100 / 100 / 16) |
### File sizes (KB)
| Class | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| Early blight | 19.5 | 1.7 | 14.5 | 18.3 | 19.5 | 20.6 | 24.6 |
| Late blight | 16.1 | 2.3 | 9.2 | 14.4 | 16.0 | 17.9 | 22.5 |
| Healthy | 19.6 | 2.4 | 11.8 | 17.8 | 19.4 | 21.2 | 24.0 |
Late-blight files are noticeably smaller on average (16.1 KB vs ~19.5 KB),
which is consistent with darker, lower-detail images (see EDA 11).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). Sampling
inside the EDA uses fixed seeds (42), so the 50-image and 20-image samples
are reproducible: EDA 11/12/16/17/18/25/27 use 50 images per class,
EDA 14/15/26/28 use 20 images per class.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Inventory shape, columns and dtypes | Shape, columns, dtypes, class counts | 2,152 rows × 7 columns; 1,000 / 1,000 / 152 |
| 2 | First 10 rows | `head(10)` | Real file rows; all Early blight at the top (sorted listing) |
| 3 | Last 10 rows | `tail(10)` | All Healthy at the end (sorted listing) |
| 4 | File extensions | Extension counts | JPG only — 2,152 files, 1 distinct extension |
| 5 | Class balance | Counts, % and bar chart | 46.47% / 46.47% / 7.06% — healthy is the rare class |
| 6 | Healthy vs diseased | Binary counts and chart | Diseased 2,000 (92.94%) vs Healthy 152 (7.06%) |
| 7 | Sample grid | 3×4 grid, one row per class | Leaves on a dark background in all classes |
| 8 | Image dimensions | Distinct (height, width) pairs | Exactly one size: 256×256, all 2,152 images |
| 9 | Size by class | Min/max/mean height and width per class | 256×256 in every class, no variation |
| 10 | File size by class | `describe()` of KB + boxplot | Late blight smallest (mean 16.1 KB); Early 19.5, Healthy 19.6 |
| 11 | Mean intensity by class (50/class) | Grayscale mean, std, min, max + bar chart | Early 136.88, Healthy 127.71, Late 117.80 — Early is brightest, Late darkest |
| 12 | Intensity histograms (50/class) | 3 histograms, 50 bins | Background peak near 0 and leaf peak near 100–180 in all classes |
| 13 | Resize before/after | One image at 256×256 vs 32×32 | Original (256, 256, 3); feature size 32×32×3 |
| 14 | RGB channel means (20/class) | Mean R, G, B per class + chart | G > R > B in every class (e.g. Early 133.6 / 140.8 / 115.9) |
| 15 | Colour histograms (20/class) | 8-bin RGB histograms per class | Late blight's mass sits in darker bins; Healthy peaks in mid-green bins |
| 16 | Intensity statistics (50/class) | Mean/std/max/min of grayscale | Mean-of-std: Early 47.15, Healthy 41.49, Late 37.10 — Early has the most within-image contrast |
| 17 | Mean images (50/class) | Pixel-wise mean image per class | Blurred leaf shapes; class means look similar at a glance |
| 18 | Std images (50/class) | Pixel-wise std image per class | Variation concentrates on leaf/lesion areas, not the background |
| 19 | Byte-identical duplicates | md5 over all 2,152 files | 2,152 distinct hashes — **0 duplicates** |
| 20 | Filename suffix codes | Code per class | `RS_Early.B` / `RS_LB` / `RS_HL`, one code per class, no mixing |
| 21 | Early blight grid | 8 random Early blight images | Brown concentric lesions visible on several leaves |
| 22 | Late blight grid | 8 random Late blight images | Dark water-soaked blotches, generally darker leaves |
| 23 | Healthy grid | 8 random Healthy images | Uniform green leaves, no lesions |
| 24 | Aspect ratio | Min/max/mean/std per class | 1.0 everywhere, std 0.0 — all images square |
| 25 | Intensity percentiles (50/class) | p5/p25/p50/p75/p95 | Medians: Early 145, Healthy 134, Late 123 — the same brightness ordering as EDA 11 |
| 26 | Greenness (20/class) | Green share G/(R+G+B) + bar chart | Healthy 0.3817, Early 0.3718, Late 0.3625 — healthy leaves are greenest |
| 27 | Intensity vs file size (50/class) | Scatter + correlation | Correlation **0.338** (n=150 sampled) — brighter images tend to be larger files |
| 28 | Edge strength (20/class) | Mean Sobel gradient magnitude + bar chart | Early 101.03, Healthy 90.03, Late 74.66 — Early blight has the strongest edges (lesion borders) |
| 29 | Train/val/test split | Stratified 80/10/10, seed 42 | Train 1,721 / val 215 / test 216; test has only 16 healthy images |
| 30 | Summary table | Totals, classes, sizes, split, features | 2,152 images, 3 classes, 256×256 RGB, JPG only, features 1,054 dims |
**Main EDA conclusions:** the three classes are separable in simple image
statistics — Early blight is the brightest and edgiest (mean intensity
136.88, Sobel 101.03), Late blight the darkest and smoothest (117.80,
74.66), Healthy the greenest (0.3817) and in between on brightness
(127.71). But the differences are shifts of overlapping distributions, not
clean cut-offs, and the healthy class is tiny (152 images, 16 in the test
set), so any healthy-class metric is estimated from very few images. There
are no duplicates, no size variation and no corrupt-looking files to clean.
---
## 4. Models
**What was actually run — read this first.** The notebook CNN (6-layer,
40 epochs, GPU P100) was **not** retrained locally: there is no
TensorFlow/torch in this environment and no GPU, and the task forbids
claiming a full training result that was not run. Instead the verified run
trains scikit-learn classifiers on handcrafted features from **all 2,152
images**. This is a deliberately smaller, CPU-only, fully documented run —
it tests whether simple features can separate the classes, it does **not**
reproduce the CNN.
| Item | Detail |
|---|---|
| Features per image | **1,054 dims** — 32×32 grayscale pixels (1,024) + RGB histogram, 8 bins × 3 channels (24) + colour mean/std per channel (6); values scaled to 0–1 before histogramming |
| Feature extraction | 45.8 s for all 2,152 images; matrix shape (2152, 1054); 0 NaN, 0 inf; range 0.0–6.281 |
| Split | Stratified 80/10/10, seed 42 → train 1,721, val 215, test 216 |
| Preprocessing | `StandardScaler` (fit on train only) + `PCA(n_components=0.95, random_state=42)` → **233 components** for every model |
| LogReg | Logistic Regression, C=1.0, `max_iter=1000`, seed 42; fit 159.8 s |
| SVM-RBF | SVC, C=10, `gamma="scale"`, `class_weight="balanced"`, seed 42; fit 92.6 s |
| MLP | MLPClassifier, hidden layer (100,), `max_iter=300`, seed 42; fit 245.4 s |
| Model selection | Best model chosen by **validation** accuracy, then reported on the untouched test set |
| Environment | `~/workspace/venv_nb/bin/python`, Python 3.12.3, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, CPU only |
Fit times are wall-clock times from this run and will vary with machine
load (15+ sibling jobs were running concurrently); the accuracies are
deterministic for the fixed seed and split, and the run verified the
first worker's partial-run numbers exactly (see Section 5).
---
## 5. Results accuracy
only on training data, so there is no source test number to compare against.
The "Verified" column is what this project actually measured with the
documented small run (Section 4) — handcrafted features + scikit-learn,
**not** the CNN.
| Model | Verified train accuracy (n=1,721) | Verified val accuracy (n=215) | Verified test accuracy (n=216) | Test precision (macro) | Test recall (macro) | Test F1 (macro) |
|---|---|---|---|---|---|---|
| LogReg | 0.9983 | 0.8465 | 0.8657 | 0.8806 | 0.8158 | 0.8427 |
| **SVM-RBF** | **1.0000** | **0.8791** | **0.9074** | **0.9352** | **0.8283** | **0.8672** |
| MLP | 1.0000 | 0.8605 | 0.8750 | 0.8750 | 0.7525 | 0.7892 |
Full table: `outputs/tables/model_comparison.csv`.
**Best verified test accuracy: SVM-RBF, 0.9074 (n=216)** — 6.3 points
top. That gap is expected, not a contradiction: the verified number comes
from a much weaker model (1,054 handcrafted features + SVM) than the
the CNN, and the number was never measured on a test set
in the file — it was evaluated on training data only. This report does
**not** claim the CNN is wrong, and it does **not** claim 0.9074 is
what the CNN would score. It claims only that the small verified run
described in Section 4 scores 0.9074 on the test set.
**The train/val gap is the headline:** every model fits the training set
almost perfectly (0.9983–1.0000) but scores 0.8465–0.8791 on validation.
With 1,054 features reduced to 233 PCA components for 1,721 training
images, the classifiers memorise the training set. The validation and test
numbers — not the training numbers — are the honest estimate.
**Cross-check:** the first worker's interrupted run had already produced a
`model_comparison.csv` before the VM restart; the successful staged run
verified its accuracies **exactly** (LogReg 0.8657, SVM-RBF 0.9074, MLP
0.8750 on test; same val numbers), so the numbers are stable for this
seed and split. Only the fit times differ (they depend on machine load).
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set, n=1,721)
StratifiedKFold, 5 splits, shuffle, seed 42. Full table:
`outputs/tables/cv_table.csv`. Note the CV scores are accuracies on
training-set folds, so they sit above the validation accuracy, as expected.
| Model | CV accuracy mean ± std | CV accuracy scores |
|---|---|---|
| LogReg | 0.8722 ± 0.0080 | 0.8725, 0.8663, 0.8721, 0.8634, 0.8866 |
| SVM-RBF | **0.9018 ± 0.0086** | 0.9101, 0.9012, 0.8924, 0.8924, 0.9128 |
| MLP | 0.8995 ± 0.0082 | 0.9043, 0.8895, 0.8895, 0.9070, 0.9070 |
**Reading:** CV agrees with the held-out numbers — SVM-RBF and MLP are
close (0.9018 vs 0.8995 in CV, 0.9074 vs 0.8750 on test), LogReg is clearly
behind (0.8722 CV, 0.8657 test). The small standard deviations (±0.008)
mean the ranking is stable across folds, not a one-split fluke.
### 6.2 Confusion matrices (best model SVM-RBF; rows = true, columns = predicted; order Early, Late, Healthy)
| Split | Confusion matrix [[TN…]] |
|---|---|
| Validation (n=215) | [[95, 5, 0], [10, 89, 1], [2, 8, 5]] |
| Test (n=216) | [[95, 5, 0], [9, 91, 0], [0, 6, 10]] |
Chart: `outputs/figures/confusion_matrices.png`.
The dominant error in both splits is **Healthy → Late blight** (8 of 15
validation healthy images, 6 of 16 test healthy images predicted as Late
blight) and **Late → Early** (10 val, 9 test). No Early blight image was
ever predicted Healthy, and no test Healthy image was predicted Early.
The healthy class is where the model fails, and it is also the class with
the fewest images.
### 6.3 Classification report (best model SVM-RBF)
Full tables: `outputs/tables/classification_report_val.csv`,
`outputs/tables/classification_report_test.csv`.
| Split | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Validation | Early blight | 0.8879 | 0.9500 | 0.9179 | 100 |
| Validation | Late blight | 0.8725 | 0.8900 | 0.8812 | 100 |
| Validation | Healthy | 0.8333 | **0.3333** | 0.4762 | 15 |
| Validation | accuracy | — | — | **0.8791** | 215 |
| Test | Early blight | 0.9135 | 0.9500 | 0.9314 | 100 |
| Test | Late blight | 0.8922 | 0.9100 | 0.9010 | 100 |
| Test | Healthy | 1.0000 | **0.6250** | 0.7692 | 16 |
| Test | accuracy | — | — | **0.9074** | 216 |
**Key weakness:** Healthy recall is 0.3333 on validation (5 of 15 found)
and 0.6250 on test (10 of 16 found). With only 15–16 healthy images in
each held-out split, these two estimates disagree by a lot — the honest
statement is that healthy recall is poor and poorly estimated, somewhere
roughly between one-third and two-thirds. Early and Late blight recall is
0.89–0.95 in both splits.
### 6.4 Train vs validation vs test (all models)
Chart: `outputs/figures/model_accuracy.png`. All three models show the
same shape: train ≈ 1.0, validation ≈ 0.85–0.88, test ≈ 0.87–0.91. Test
is slightly above validation for every model, which is consistent with the
test split being marginally easier (or luck) rather than with any leak —
the split was stratified once, before any fitting, and the scaler/PCA were
fit on train only.
### 6.5 Test predictions (best model SVM-RBF)
Chart: `outputs/figures/predictions_grid.png` — 9 random test images with
true vs predicted labels. Most are correct; the misses in the grid are the
same Healthy→Late confusion seen in the matrices.
---
## 7. Graphs and tables
All files are generated by running the notebook (staged run, Section 1).
Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (21 files)
| File | Content |
|---|---|
| `eda05_class_balance.png` | Class balance bar chart (1,000 / 1,000 / 152) |
| `eda06_binary_counts.png` | Diseased vs Healthy bar chart (2,000 vs 152) |
| `eda07_sample_grid.png` | 3×4 sample grid, one row per class |
| `eda10_filekb_boxplot.png` | File-size boxplot by class |
| `eda11_intensity_by_class.png` | Mean grayscale intensity by class (50/class) |
| `eda12_intensity_histograms.png` | Intensity histograms per class (50/class) |
| `eda13_resize_before_after.png` | One image at 256×256 vs 32×32 |
| `eda14_rgb_channels.png` | Mean R/G/B by class |
| `eda15_colour_histograms.png` | 8-bin RGB histograms per class |
| `eda17_mean_images.png` | Pixel-wise mean image per class |
| `eda18_std_images.png` | Pixel-wise std image per class |
| `eda21_early_blight_grid.png` | 8 random Early blight images |
| `eda22_late_blight_grid.png` | 8 random Late blight images |
| `eda23_healthy_grid.png` | 8 random Healthy images |
| `eda24_aspect_ratio.png` | Aspect ratio by class (all 1.0) |
| `eda26_greenness.png` | Green-share bar chart by class |
| `eda27_intensity_vs_filesize.png` | Mean intensity vs file size scatter |
| `eda28_gradient.png` | Mean Sobel gradient by class |
| `confusion_matrices.png` | SVM-RBF confusion matrices, validation + test |
| `model_accuracy.png` | Train vs validation vs test accuracy, all 3 models |
| `predictions_grid.png` | 9 random test images, true vs predicted (SVM-RBF) |
### Tables — `outputs/tables/` (22 files)
| File | Content |
|---|---|
| `eda05_class_counts.csv` | Class counts and percentages |
| `eda06_binary_counts.csv` | Diseased vs Healthy counts and percentages |
| `eda08_image_dimensions.csv` | Distinct image sizes (one row: 256×256, 2,152) |
| `eda09_size_by_class.csv` | Min/max/mean height and width per class |
| `eda10_filekb_by_class.csv` | File-size describe() per class |
| `eda11_intensity_by_class.csv` | Mean intensity per class (50/class) |
| `eda14_rgb_channel_means.csv` | Mean R/G/B per class |
| `eda15_colour_hist.csv` | 8-bin RGB histograms per class |
| `eda16_intensity_stats.csv` | Mean/std/max/min of grayscale per class |
| `eda20_filename_codes.csv` | Filename suffix code per class |
| `eda24_aspect_ratio.csv` | Aspect-ratio stats per class |
| `eda25_intensity_percentiles.csv` | Intensity p5/p25/p50/p75/p95 per class |
| `eda26_greenness.csv` | Green-share mean/std per class |
| `eda28_gradient.csv` | Sobel gradient mean/std per class |
| `eda29_split_sizes.csv` | Train/val/test sizes per class |
| `eda30_summary.csv` | Dataset summary (totals, sizes, split, features) |
| `feature_summary.csv` | Mean/std/min/max of all 1,054 features |
| `split_counts.csv` | Train/val/test sizes per class |
| `model_comparison.csv` | Train/val/test accuracy, precision, recall, F1 — 3 models |
| `cv_table.csv` | 5-fold CV accuracy, all 3 models |
| `classification_report_val.csv` | SVM-RBF per-class report, validation (n=215) |
| `classification_report_test.csv` | SVM-RBF per-class report, test (n=216) |
### Other files in this folder
| File | Content |
|---|---|
| `potato-leaf-disease-97-100.ipynb` | **The new notebook** — 42 code cells, 0 markdown cells, executed, no errors |
| `build_notebook.py` | Script that builds the notebook (42 code cells, 0 markdown, 30 EDA cells); the two resume fixes live here |
| `scratch_proto.py` | Scratch prototype from the first worker (features + split + 3 classifiers); not part of the notebook |
| `data/PlantVillage/` | The dataset — 3 folders, 2,152 JPGs (42 MB) |
| `outputs/models/` | `LogReg.joblib` (2.0 MB), `SVM-RBF.joblib` (3.8 MB), `MLP.joblib` (2.8 MB) — fitted pipelines (scaler + PCA + classifier); `run_summary.txt` — text summary of the verified run |
| `nbconvert_final.log` | Log of the successful staged execution (EXIT=0); `nbconvert.log` / `nbconvert2.log` are logs of the first worker's interrupted runs |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **The notebook CNN was not retrained.** No TensorFlow/torch and no GPU
in this environment. The verified numbers (best test 0.9074) come from
handcrafted features + scikit-learn, a much weaker model, and say
nothing about what the CNN would score.
evaluates only on training data. There is no source test number to
check against.
3. **Severe overfitting in the verified run.** Train accuracy is
0.9983–1.0000 while validation is 0.8465–0.8791. The 233-component PCA
features memorise the training set; the held-out numbers are the only
honest ones.
4. **Tiny healthy class.** 152 healthy images total; 15 in validation, 16
in test. Healthy recall is 0.33 (val) / 0.63 (test) — poor and noisily
estimated. Any claim about healthy-leaf detection from this run would
be unreliable.
5. **Image-level split, not plant-level.** The dataset has no plant or leaf
IDs, so near-identical leaves (same plant, different photo) could sit
on both sides of the split. There are 0 byte-identical duplicates, but
near-duplicates were not checked.
6. **Lab photos, not field photos.** PlantVillage images are single leaves
on uniform dark backgrounds. Results do not transfer to in-field
photos with clutter, lighting variation or other diseases.
7. **Source model defects (for anyone running the original):** final
`Dense(64, softmax)` for 3 classes, `input_shape` including the batch
dimension, and evaluation on training data only.
8. **No threshold tuning, no calibration, no external test set.** The 0.5
decision rule (argmax) was not tuned, and no second dataset was used.
9. **Disk-quota environment.** The verified run had to be staged in `/tmp`
because home-directory writes were refused twice (Errno 122) under
concurrent load; a run in this folder needs enough quota headroom
(the run writes ~19 MB of outputs plus the executed notebook).
10. **Not an agricultural advice tool.** This is a learning / portfolio
notebook. It must not be used to diagnose crop disease or to make
treatment decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 24-potato-leaf-disease-97-100
# 2. Use the project Python environment (sklearn, pandas, matplotlib, opencv, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
potato-leaf-disease-97-100.ipynb \
--output potato-leaf-disease-97-100.ipynb \
--ExecutePreprocessor.timeout=7200
```
The notebook reads `data/PlantVillage/` (already in this folder; 2,152
images). Running it regenerates all files under `outputs/figures/`,
`outputs/tables/` and `outputs/models/`. Runtime is about 44 minutes
(2,634 s in the verified run; most of it is the three model fits plus the
5-fold cross-validation, and it is slower when other jobs share the CPU).
If the run fails with `Errno 122 Disk quota exceeded`, free quota headroom
first and retry — do not delete `data/`; the run needs it.
---
