# AI-Assisted Semiconductor Yield Optimization

**Leakage-aware defect-pattern detection on WM-811K wafer maps, with explanations you can test, plus sensor-based failure screening on UCI SECOM.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-services-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-workbench-FF4B4B?logo=streamlit&logoColor=white)

Wafer-map papers often report 98%+ accuracy, yet about 85% of labelled wafers are simply normal, and public splits can leak information between training and test sets. This project asks a harder question than "how accurate is it?": **what does a high score on this dataset actually mean, and can the model show its work?** We audit the data, rebuild the evaluation, benchmark a detector fairly, and ship it in a working diagnostic workbench.

---

## At a glance

| | |
| :--- | :--- |
| **Task** | 9-class wafer-map defect-pattern classification (center, donut, edge-loc, edge-ring, loc, near-full, none, random, scratch) |
| **Best model** | 137 hand-crafted features + gradient boosting, **0.869 macro-F1** [95% CI 0.842, 0.890] |
| **Beats** | A 64×64 resize CNN (0.820) and a native-size spatial-pyramid-pooling CNN (0.800) |
| **False alarms on normal wafers** | **1.3%** vs 4.8% and 5.2% for the CNNs |
| **Dataset audit** | 3,250 duplicate groups, labels assigned lot by lot, and a **shape-only model that scores 0.380** without seeing a single defect |
| **Explanations** | Integrated Gradients passes completeness, deletion and weight-randomisation checks; Grad-CAM fails the deletion test |
| **Demo** | FastAPI services + Streamlit workbench with input validation, three models side by side, saliency maps and a literature cause lookup |

---

# Defect Detection Model (WM-811K)

## What it does

A wafer map is a grid of die results. Defects leave patterns on it (rings, scratches, clusters) that hint at what went wrong in the fab. The model reads one map and returns one of nine classes with probabilities.

- **Input:** one 2D grid, `0` = off-wafer, `1` = passing die, `2` = failing die. Any size works. Upload as `.npy` or `.csv`.
- **Output:** predicted pattern class and class probabilities from three models, plus an Integrated Gradients saliency map for the CNNs.
- **Not an input:** photos, sensor data or process parameters.

## Results

![WM-811K macro-F1](docs/images/wm811k_macro_f1.png)

Test results on the headline view (12,408 wafers from 941 lots). The test set was scored once, after every design choice was frozen.

| Model | Macro-F1 | Normal wafers flagged | F1 at matched false-alarm rate | Detection AUC |
| :--- | :---: | :---: | :---: | :---: |
| Shape-only baseline (height, width, die count) | 0.312 [0.271, 0.354] | 3.9% | 0.336 | 0.799 |
| **137 features + gradient boosting** | **0.869** [0.842, 0.890] | **1.3%** | 0.869 | 0.997 |
| Resize CNN (64×64) | 0.820 (seeds 0.813–0.824) | 4.8% | 0.858 | 0.996 |
| Native-size SPP-CNN | 0.800 (seeds 0.797–0.804) | 5.2% | 0.848 | 0.997 |

Paired lot-level bootstrap differences (boosting minus CNN) are +0.046 to +0.056 against the resize CNN and +0.066 to +0.072 against the SPP-CNN, and all intervals lie above zero.

**Why the CNNs trail.** All three models detect defects almost equally well (detection AUC 0.996–0.997). The gap is mostly false alarms on normal wafers; matching false-alarm rates shrinks it to 0.011 and 0.021. We report this as a measured effect, not a proven cause: the CNNs were not tuned, and their training recipe differs from the boosting model's.

**The ranking holds on every view of the test set:**

| Model | Full | Excluding pure-shape products | Headline | Complete-lot slice |
| :--- | :---: | :---: | :---: | :---: |
| Shape-only | 0.380 | 0.340 | 0.312 | 0.277 |
| Features + boosting | 0.896 | 0.893 | 0.869 | 0.849 |
| Resize CNN | 0.849 | 0.842 | 0.820 | 0.774 |
| SPP-CNN | 0.841 | 0.831 | 0.800 | 0.769 |

Five-fold lot-grouped cross-validation of the boosting model gives 0.882 [0.873, 0.889] on the headline view.

<details>
<summary><b>Per-class F1 on the headline test view</b></summary>

| Class | Test wafers | Boosting | Resize CNN | SPP-CNN |
| :--- | ---: | :---: | :---: | :---: |
| center | 644 | 0.96 | 0.92 | 0.91 |
| donut | 32 | 0.71 | 0.75 | 0.71 |
| edge-loc | 514 | 0.85 | 0.80 | 0.78 |
| edge-ring | 155 | 0.95 | 0.88 | 0.84 |
| loc | 342 | 0.78 | 0.72 | 0.70 |
| near-full | 15 | 0.97 | 0.95 | 0.91 |
| none | 10,548 | 0.99 | 0.97 | 0.97 |
| random | 67 | 0.90 | 0.77 | 0.77 |
| scratch | 91 | 0.72 | 0.62 | 0.60 |

Scratch and loc are the weakest classes for every model. Donut, near-full and random rest on 15–67 wafers from few lots, so treat them as descriptive.
</details>

## What the data audit found

Before comparing models, we audited the dataset. A score only means something if the test set is honest.

- **Duplicates and conflicts.** 6,502 maps fall into 3,250 duplicate groups, mostly across lots. 14 groups carry identical maps with different labels. After removing 3,252 copies, 14 conflicting maps and 2 degenerate maps, **169,682 labelled maps** remain.
- **Labels come in lot blocks.** For wafers in lots with at least 10 labelled wafers, 95% of a `none` wafer's lot and 94% of an `edge-ring` wafer's lot carry the same label. Effective sample size is the number of lots, so all intervals are lot-clustered.
- **Product shape predicts the label.** A model that sees only height, width and die count scores **0.380 macro-F1** on the full test set. 67.8% of validation and test edge-ring wafers sit in product geometries that are almost entirely edge-ring.
- **Near-identical maps across lots.** 43% of test `center` wafers have a near-identical fail map in another lot. The match vanishes when the comparison wafer is rotated 180°, so it is not explained by a shared blob or fail density. Removing the flagged wafers lowers every model's score slightly and leaves the ranking unchanged.

## Models

**137-feature gradient boosting (`wafer_bar`).** 35 outline features (height, width, die count, 16-point row and column profiles) and 102 pattern features: global fail density, 5 ring and 8 sector densities, 40 polar-cell densities, 40 Radon-transform summaries over 30 angles, and 8 descriptors of the largest fail region. Histogram gradient boosting (200 iterations, depth 6, learning rate 0.1, L2 1.0) with class weights proportional to the square root of inverse class frequency.

**Resize CNN (`wafer_b1`).** One-hot input (off-wafer, pass, fail), area-resized to 64×64. Three blocks of two 3×3 convolutions (32, 64, 128 filters) with batch normalisation, ReLU and 2×2 max-pooling, then a 256-unit dense layer with dropout 0.3.

**Native-size SPP CNN (`wafer_spp`).** The same backbone at native resolution with group normalisation, then a three-level spatial pyramid pooling layer (1×1, 2×2, 4×4) so any map size produces a fixed-length vector. 983,529 parameters. Batches hold wafers of one exact size.

**Training recipe (CNNs).** Each epoch samples at most 8 wafers per (lot, label) pair plus a fresh random subset of `none` wafers, with square-root inverse-frequency loss weights, flip augmentation, Adam at 10⁻³ with learning-rate halving, 30 epochs, last-epoch evaluation and 3 seeds.

## Evaluation protocol

- **Lot-disjoint splits.** Stratified group k-fold (20 folds: 3 test, 3 validation, 14 train) gives 118,735 / 25,688 / 25,259 wafers. No lot and no identical map appears in more than one split.
- **Frozen and hash-verified.** Split files and derived views are frozen with MD5 checksums.
- **Honest intervals.** 95% intervals come from 1,000 lot-level bootstrap resamples, with a paired lot-level bootstrap for model differences.
- **Metrics beyond accuracy.** Macro-F1, average precision, detection AUC, per-class F1 and the false-alarm rate on normal wafers.
- **Shortcut baseline.** Every model is compared against the shape-only floor. The shape-only model still scores 0.312 on the headline view, so we do not claim any view is free of geometric shortcuts.

## Do the explanations deserve trust?

We tested them instead of just plotting them. On 16 correctly classified defect wafers, we deleted the most-attributed fail dies first and checked whether the predicted probability fell faster than under random deletion.

| Method | Effect (guided vs random deletion) | Wafers where guided < random |
| :--- | :---: | :---: |
| Integrated Gradients, SPP-CNN | **0.613** | 14 / 16 |
| Integrated Gradients, resize CNN | **0.557** | 16 / 16 |
| Feature-group Shapley, boosting model | 0.495 | 15 / 16 |
| Grad-CAM, SPP-CNN | −0.040 | 7 / 16 |

- **Integrated Gradients** is complete (median relative error 0.023–0.027) and its maps depend on the learned weights: two trained seeds agree at ρ = 0.53, a randomised output layer at 0.18, and a fully randomised model at −0.01.
- **Grad-CAM fails** the deletion test on the SPP-CNN.
- **Different methods highlight different dies** (rank correlations 0.19–0.30), so one heat map should not be read as *the* explanation.

Scope: correctly classified wafers only; explanations of errors are future work.

---

# Sensor Failure Screening (UCI SECOM)

A second, independent module screens production runs from 590 anonymized sensors (1,567 runs, 104 failures, 6.6%). It is evaluated with repeated random splits and with three expanding time windows, with imputation, scaling and feature selection fitted inside each training fold.

Time-ordered results (3 expanding windows). *Rec 20%* is the share of all failures found by reviewing the riskiest 20% of runs; *lift* is the improvement over random checking.

| Model | ROC-AUC | Rec 20% | Lift 20% |
| :--- | :---: | :---: | :---: |
| Time-only baseline | 0.52 ± 0.07 | 16.4% | 0.82× |
| Balanced random forest | 0.65 ± 0.02 | 41.7% | 2.08× |
| SPE-DT (Optuna tuned) | 0.66 ± 0.10 | 48.3% | 2.41× |
| Plain random forest | 0.66 ± 0.10 | 51.0% | 2.55× |

The signal is real but modest and varies across windows, so we do not rank the tree models. A time-only baseline gives no signal. The service averages a balanced random forest and a tuned SPE-DT ensemble with equal weights (KNN imputation, robust scaling, 63 selected sensors); that average is not separately benchmarked above.

---

# System Architecture

![System architecture](docs/images/system_architecture.png)

The two modules run side by side and are **never combined into a joint score**: WM-811K and SECOM come from different fabs and share no wafer IDs.

| Component | Port | Environment | Role |
| :--- | :---: | :--- | :--- |
| **WM-811K Spatial Service** (`services/wafer/main.py`) | `8001` | `.venv_wm` | Runs 3 models (`wafer_bar` 137-feature GBDT, `wafer_b1` 64×64 Resize CNN, `wafer_spp` Native-Size SPP CNN), input validation, Integrated Gradients saliency, and an audited literature cause lookup. |
| **SECOM Telemetry Service** (`services/secom/main.py`) | `8002` | `.venv_secom` | Runs the equal-weight Balanced Random Forest + Optuna-tuned SPE-DT ensemble (`0.5 / 0.5`), KNN (`k=5`) + RobustScaler + Consensus-RFECV (`63` features), inspection tiering and local TreeSHAP attributions. |
| **Unified API Gateway** (`gateway/main.py`) | `8000` | `.venv_wm` | Orchestrates parallel async calls to `:8001` and `:8002`, isolates faults per panel, and serves Model Cards. |
| **Streamlit Workbench** (`frontend/app.py`) | `8501` | `.venv_wm` | Demo replay, custom `.npy` / `.csv` upload, side-by-side diagnostics and benchmark tables. |

---

# Quick Start

From `C:\Semi_yeild_opti` in PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; .\run_all.ps1
```

Then open the Streamlit workbench at `http://localhost:8501`. Pick a demo wafer, or upload your own map as a `.npy` or `.csv` grid of `0` / `1` / `2` values.

The "Literature cause lookup" lists causes reported in the literature for each pattern. It is a set of hypotheses, not a diagnosis.

---

# Limitations

We state these plainly because the project is about trustworthy evaluation.

- **One dataset per module.** The models were trained only on WM-811K and SECOM. We have not tested other fabs, products or die layouts, and would not expect reliable results on them.
- **CNNs are untuned and use 3 seeds.** Better-tuned networks may narrow the gap, and runs are not bitwise reproducible. The SPP-CNN also differs from the resize CNN in normalisation, head design and batching, not only in input handling.
- **The headline view keeps about half the test wafers** and only 14.9% of edge-ring wafers. No view is free of geometric shortcuts.
- **Small classes.** Donut, near-full and random have 15–67 test wafers from few lots.
- **No process data.** Nothing here identifies the physical cause of a defect. A pattern suggests a cause but does not prove one.
- **SECOM sensors are anonymized** and the sensor signal is modest and variable.
- **Research prototype.** It is not a fab tool and has not been validated on production data.

---

# Reproducibility

- Frozen, MD5-verified split files and derived views; a single evaluation script generates every table and figure.
- Software used for the wafer-map experiments: TensorFlow 2.21.0, Keras 3.13.2, scikit-learn 1.6.1, NumPy 2.1.3, pandas 2.3.3, scikit-image 0.25.2, SciPy 1.16.3, OpenCV 4.14.
- WM-811K and SECOM are public datasets; we do not redistribute the wafer maps.

# References

1. M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer map failure pattern recognition and similarity ranking for large-scale data sets," *IEEE Trans. Semicond. Manuf.*, 2015.
2. J. Senoner, T. Netland, S. Feuerriegel, "Using explainable artificial intelligence to improve process quality: Evidence from semiconductor manufacturing," *Management Science*, 2022.
3. M. Sundararajan, A. Taly, Q. Yan, "Axiomatic attribution for deep networks," *ICML*, 2017.
4. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," *ICCV*, 2017.
5. K. He, X. Zhang, S. Ren, J. Sun, "Spatial pyramid pooling in deep convolutional networks for visual recognition," *IEEE TPAMI*, 2015.
6. M. McCann, A. Johnston, "SECOM," UCI Machine Learning Repository, 2008.

# Team

**Poorab Gadag · Sanjana R Kurubagond · Varsha M Kumbar · Vinay C Agadi**
Guide: Prof. Yashodha Sambrani
Department of Computer Science and Engineering, SDM College of Engineering and Technology, Dharwad (SDMCET)

# Multi-Modal Semiconductor Yield Diagnostics Platform

An isolated, fault-tolerant diagnostic workbench combining **WM-811K Spatial Wafer Map Pattern Classification** and **UCI SECOM Process Telemetry Risk Screening**. Because WM-811K wafer maps and UCI SECOM sensor logs originate from independent, unpaired datasets, both pipelines execute side-by-side and are never combined into a synthetic joint score.

---

## System Architecture

| Component | Port | Environment | Role |
| :--- | :--- | :--- | :--- |
| **WM-811K Spatial Service** (`services/wafer/main.py`) | `8001` | `.venv_wm` | Runs 3 models (`wafer_bar` 137-feature GBDT, `wafer_b1` 64×64 Resize CNN, `wafer_spp` Native-Size SPP CNN), input validation, Integrated Gradients saliency, and audited literature cause lookup. |
| **SECOM Telemetry Service** (`services/secom/main.py`) | `8002` | `.venv_secom` | Runs equal-weight Balanced Random Forest + Optuna-tuned SPE-DT ensemble (`0.5 / 0.5`), KNN(`k=5`) + RobustScaler + Consensus-RFECV (`63` selected features), inspection tiering, and local TreeSHAP attributions. |
| **Unified API Gateway** (`gateway/main.py`) | `8000` | `.venv_wm` | Orchestrates parallel async calls to `:8001` and `:8002`, enforces per-panel fault isolation, and serves Model Cards. |
| **Streamlit Workbench** (`frontend/app.py`) | `8501` | `.venv_wm` | Interactive UI for demo replay, custom `.npy`/`.csv` upload, side-by-side diagnostics, and benchmark tables. |

---

## Quick Start (One-Command Launch)

From `C:\Semi_yeild_opti` in PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; .\run_all.ps1
