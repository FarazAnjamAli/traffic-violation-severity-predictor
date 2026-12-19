# Automated Traffic Violation & Accident Severity Predictor

A deep-learning system that looks at road images and raises an alert when a rider is **not wearing a helmet**
(a traffic violation), when a vehicle shows **accident damage** (minor / moderate / severe), or **both at once**.

It uses two image models:

| Model | Question it answers | Dataset |
|---|---|---|
| **Model 1: Violation** | Is this rider wearing a helmet? | [Helmet Detection](https://www.kaggle.com/datasets/andrewmvd/helmet-detection) (764 street photos, bounding boxes) |
| **Model 2: Severity** | How bad is the damage on this car? | [Car Damage Severity Dataset](https://www.kaggle.com/datasets/prajwalbhamere/car-damage-severity-dataset) (1,631 photos, 3 classes) |

A third step joins both models with an **alert module** that turns the two predictions into one alert level
(INFO → LOW → MEDIUM → WARNING → HIGH → CRITICAL).

Each model is built **two ways**, so the approaches can be compared on exactly the same data:

- **CNN from scratch**: a convolutional network trained from random weights.
- **ResNet50**: pretrained on ImageNet, then fine-tuned on our data in a single stage.

Everything was trained on Kaggle (TensorFlow / Keras, GPU T4 x2). The notebook in `notebooks/` is the
executed version, with all its outputs.

---

## Results at a glance

![Model comparison](assets/results_comparison.png)

| Test set | CNN from scratch | **ResNet50** |
|---|---|---|
| Helmet: accuracy | 0.738 | **0.967** |
| Helmet: macro F1 | 0.706 | **0.958** |
| Helmet: "no helmet" recall | 0.758 | **0.939** |
| Severity: accuracy | 0.552 | **0.636** |
| Severity: macro F1 | 0.544 | **0.628** |
| Weights | 1.18 M | 23.6 M |

Pretraining on ImageNet raised helmet accuracy from **73.8% to 96.7%** and severity accuracy from
**55.2% to 63.6%**. Chance level is 50% (helmet) and 33% (severity).

---

## Repository layout

```
traffic-violation-severity-predictor/
├── README.md
├── requirements.txt
├── notebooks/
│   └── kaggle_run.ipynb    the executed Kaggle notebook: all four training runs, results, alert demo
├── code/
│   ├── prepare_data.py     cleans both datasets and builds leakage-free train / val / test splits
│   ├── train.py            trains + evaluates one model:  --task helmet|car  --model cnn|resnet
│   └── alert.py            alert rules + command-line demo that runs both trained models
├── results/
│   ├── <task>_<model>/     per run: curves.png, history.json, metrics.json (4 runs)
│   ├── metrics_final.json  all test numbers (accuracy, F1, per-class scores, confusion matrices)
│   ├── prep_report.json    every count from data cleaning and splitting
│   └── alert_demo_resnet.txt
└── assets/                 figures used in this README
```

The datasets are **not** included (licences; see [Datasets](#datasets)). `prepare_data.py` rebuilds everything from
the original Kaggle downloads.

---

## System overview

```mermaid
flowchart LR
    IMG["Road image"] --> HD["Head region<br/>(bounding box)"]
    IMG --> CAR["Vehicle image"]
    HD --> CROP["Head crop<br/>resized 160x160"]
    CAR --> RS["Resize 160x160"]
    CROP --> M1["Model 1: Violation<br/>P(helmet), P(no_helmet)"]
    RS --> M2["Model 2: Severity<br/>P(minor), P(moderate), P(severe)"]
    M1 --> AM["Alert module<br/>confidence thresholds<br/>+ rule table"]
    M2 --> AM
    AM --> OUT{"Alert level"}
    OUT --> I["INFO"]
    OUT --> L["LOW"]
    OUT --> M["MEDIUM"]
    OUT --> W["WARNING"]
    OUT --> H["HIGH"]
    OUT --> C["CRITICAL"]
```

---

## Data and splits

### Why not the first dataset

The project started with the tabular Kaggle "Traffic Violations in USA" dataset. It was unusable: the `Accident`
column is "No" in every row, severity is 97% one class, and there is nothing pretrained to fine-tune. We switched to
image datasets and checked each candidate before using it. One popular CCTV accident dataset was **rejected**
because its own discussion page reports the same images in train, test and validation.

### Cleaning (`code/prepare_data.py`)

![Data cleaning](assets/data_cleaning.png)

```mermaid
flowchart TD
    subgraph H["Helmet Detection (VOC boxes)"]
        H1["764 photos + XML boxes"] --> H2["Group duplicates<br/>MD5 (exact) + dHash ≤ 4 bits (near)<br/>→ 612 unique photo groups"]
        H2 --> H3["Merge boxes across duplicate copies<br/>drop 7 boxes whose copies disagree on the class"]
        H3 --> H4["Drop 16 corrupt boxes (outside the image)<br/>and 281 tiny boxes (< 24 px)"]
        H4 --> H5["Crop each head with 15% padding<br/>→ 895 head crops"]
    end
    subgraph C["Car Damage Severity"]
        C1["1,631 images<br/>(original train + validation merged)"] --> C2["Group exact + near duplicates<br/>→ 1,601 groups"]
        C2 --> C3["Drop 4 groups whose copies carry<br/>different labels → 1,597 images"]
    end
    H5 --> S["Split BY GROUP, stratified<br/>70% train / 15% val / 15% test"]
    C3 --> S
```

**Splits are made by photo group, never by crop.** All crops from one photo, and all duplicate copies of a photo,
land in the same split, so the test set measures performance on **unseen photos**. A separate check found
**0** groups, source images or identical files shared between splits.

![Class distribution](assets/class_distribution.png)

| Dataset | Classes | Train | Validation | Test |
|---|---|---|---|---|
| Helmet crops | helmet / no_helmet | 468 / 189 | 82 / 34 | 89 / 33 |
| Car damage | minor / moderate / severe | 363 / 368 / 387 | 78 / 79 / 83 | 78 / 78 / 83 |

![Helmet crop samples](assets/helmet_crop_samples.png)

Problems found in the source data (worth knowing if you reuse it):

- **Helmet Detection:** all 90 exact-duplicate image groups have *different* annotations between copies (e.g. one copy
  has 4 boxes, another 7). 16 boxes have corrupt coordinates far outside the image. The photos mix motorcyclists and
  bicyclists.
- **Car Damage Severity:** images are small (≤ 420 px wide) and scraped; "minor" photos often carry stock-photo
  watermarks and "severe" photos often look like salvage yards, so a model can partly learn the *source* of a photo.

---

## Model architectures

Both models take a **160 x 160 x 3** RGB image and share the same augmentation (training only): horizontal flip,
rotation ±0.08 turn, zoom ±10%, contrast ±10%.

### 1. CNN from scratch (`--model cnn`)

1,175,650 weights (helmet) / 1,175,907 (severity). Four blocks, each with two 3x3 convolutions and max pooling.

```mermaid
flowchart TD
    I["Input<br/>160 x 160 x 3"] --> A["Augmentation (training only)"]
    A --> N["Rescale 0-1"]
    N --> B1["Block 1: [Conv 3x3, 32 → BN → ReLU] x2<br/>MaxPool → out 80 x 80 x 32"]
    B1 --> B2["Block 2: [Conv 3x3, 64 → BN → ReLU] x2<br/>MaxPool → out 40 x 40 x 64"]
    B2 --> B3["Block 3: [Conv 3x3, 128 → BN → ReLU] x2<br/>MaxPool → out 20 x 20 x 128"]
    B3 --> B4["Block 4: [Conv 3x3, 256 → BN → ReLU] x2<br/>MaxPool → out 10 x 10 x 256"]
    B4 --> G["Global Average Pooling → 256"]
    G --> D["Dropout 0.4"]
    D --> O["Dense, softmax<br/>2 classes (helmet) / 3 classes (severity)"]
```

### 2. ResNet50, fine-tuned (`--model resnet`)

23,591,810 weights: 23,587,712 in the pretrained ResNet50 and 4,098 / 6,147 in the new classifier.
ResNet's residual (skip) connections let each block learn `F(x) + x`, which keeps gradients flowing through
50 layers.

```mermaid
flowchart TD
    I["Input<br/>160 x 160 x 3 (0-255)"] --> A["Augmentation (training only)"]
    A --> P["ResNet50 preprocessing<br/>(RGB→BGR, ImageNet mean subtraction)"]
    P --> E["ResNet50 backbone<br/>pretrained on ImageNet, no top<br/>(conv1 + 16 residual bottleneck blocks)<br/>out: 5 x 5 x 2048"]
    E --> G["Global Average Pooling → 2048"]
    G --> D["Dropout 0.2"]
    D --> O["Dense, softmax<br/>2 / 3 classes"]
```

**Pretrained vs fine-tuned.** We did not pretrain anything ourselves: the ImageNet weights come with Keras.
We **fine-tuned** them: replaced the 1,000-class ImageNet head with our own 2- or 3-class layer and trained the
whole network further on our images.

### How the models were trained

```mermaid
flowchart LR
    S["Single stage<br/>all layers trainable from epoch 1<br/>(pretrained BatchNorm kept in inference mode)"] --> O["Adam<br/>lr 1e-3 (CNN) / 1e-4 (ResNet50)<br/>batch 32, ≤ 40 epochs<br/>class weights for imbalance"]
    O --> CB["Reduce LR on plateau (x0.5, patience 3)<br/>Early stopping on val loss<br/>(patience 10, active from epoch 11)<br/>if it stops: restore its best epoch"]
```

| Model | Epochs run | Weights used (epoch) | Training time (T4) |
|---|---|---|---|
| Helmet: CNN / ResNet50 | 29 / 40 | 19 / 40 | 114 s / 305 s |
| Severity: CNN / ResNet50 | 25 / 24 | 15 / 14 | 164 s / 311 s |

Runs that stopped early use the epoch with the lowest validation loss after the warm-up; a run that reaches
40 epochs keeps its final weights (Keras restores the best weights only when early stopping fires).

### Training curves

![Training curves](assets/training_curves.png)

- **Helmet:** ResNet50 passes 90% validation accuracy within about ten epochs and ends near 97%; the scratch CNN climbs slowly and
  its validation accuracy jumps around a lot.
- **Severity:** both models **over-fit**. ResNet50's training accuracy goes to ~1.0 while validation stays at
  about 0.65-0.69; the scratch CNN never gets above ~0.63 on validation.

Per-run files (`curves.png`, `history.json`, `metrics.json`) are in `results/<task>_<model>/`.

### A bug we found and fixed

In an earlier run, both from-scratch CNNs predicted **one class for every image** (helmet CNN: 27% accuracy,
all "no_helmet"; severity CNN: 33%, all "minor"). Validation accuracy stayed at exactly the same value every
epoch (e.g. 0.2931 = 34/116) while training accuracy rose to 0.79.

Cause: with only ~20-35 training steps per epoch, the BatchNorm running statistics (default momentum 0.99) had not
moved away from their initial values, so the network behaved differently at validation time; early stopping then
quit after 8 epochs. Fix: **BatchNorm momentum 0.9** and **early stopping that cannot trigger before epoch 10**.
All results in this README come from the fixed script; the broken numbers are kept in
`results/metrics_final.json → first_run_bug`.

---

## Results (held-out test set)

![Confusion matrices](assets/confusion_matrices.png)

### Model 1: helmet violation (122 test crops: 89 helmet, 33 no helmet)

| | CNN from scratch | ResNet50 |
|---|---|---|
| Accuracy | 0.738 | **0.967** |
| Macro F1 | 0.706 | **0.958** |
| helmet: precision / recall | 0.890 / 0.730 | 0.978 / 0.978 |
| no_helmet: precision / recall | 0.510 / 0.758 | 0.939 / 0.939 |

ResNet50 catches **31 of 33** riders without a helmet and wrongly flags only 2 of 89 riders who wear one.
The scratch CNN flags 24 helmet-wearers as violations, so its "no helmet" alerts would be wrong about half the time.

### Model 2: damage severity (239 test images)

| | CNN from scratch | ResNet50 |
|---|---|---|
| Accuracy | 0.552 | **0.636** |
| Macro F1 | 0.544 | **0.628** |
| minor F1 | 0.638 | **0.705** |
| moderate F1 | 0.378 | **0.479** |
| severe F1 | 0.616 | **0.700** |

**"Moderate" is the hardest class** for both models: it sits between the other two and the line between
moderate and severe is subjective. Severe crashes are rarely called minor (9 of 83 for ResNet50).

---

## Alert module (`code/alert.py`)

```mermaid
flowchart TD
    V["Model 1 output<br/>label + confidence"] --> TV{"no_helmet AND<br/>confidence ≥ 0.60 ?"}
    S["Model 2 output<br/>label + confidence"] --> TS{"confidence ≥ 0.50 ?"}
    TV -- yes --> VI["violation"]
    TS -- yes --> SL["severity label"]
    VI --> R["Rule table"]
    SL --> R
    R --> OUT["Alert level + actions"]
```

| Violation | Severity | Alert | Actions |
|---|---|---|---|
| any | severe | **CRITICAL** | dispatch emergency response (+ violation notice) |
| no helmet | moderate | **HIGH** | issue violation notice, send patrol / assess injuries |
| no helmet | minor / none | **WARNING** | issue violation notice |
| no | moderate | **MEDIUM** | log incident for inspection |
| no | minor | **LOW** | log incident |
| no | none | **INFO** | nothing above the confidence thresholds |

Demo with the ResNet50 models on 6 random test pairs (`results/alert_demo_resnet.txt`):

| True (helmet / damage) | Predicted | Alert |
|---|---|---|
| no_helmet / severe | no_helmet (1.00) / moderate (0.99) | HIGH |
| no_helmet / moderate | no_helmet (1.00) / severe (0.89) | CRITICAL |
| no_helmet / minor | no_helmet (1.00) / moderate (1.00) | HIGH |
| helmet / severe | no_helmet (0.79) / severe (0.75) | CRITICAL |
| helmet / moderate | helmet (1.00) / moderate (0.99) | MEDIUM |
| helmet / minor | helmet (1.00) / moderate (0.53) | MEDIUM |

![Alert demo with ResNet50](assets/alert_demo_resnet.png)

Six pairs are only an illustration (the full test set is the real measure). They do show two typical failure modes:
severity mistakes move the alert one level up or down, and ResNet50 is often **over-confident** (1.00) even when
wrong; a rider in a reflective helmet was read as "no helmet".

---

## How to run

The full run, in order, is in [`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb). To reproduce it:

1. Download both datasets and run `python code/prepare_data.py` with `images/`, `annotations/` (Helmet Detection)
   and `data3a/` (Car Damage Severity) next to the `code/` folder. It writes `prepared/`.
2. Upload `prepared/` as a private Kaggle dataset and attach it to a notebook.
3. **Session options:** accelerator **GPU T4**, **Internet On** (to download the ImageNet weights).
4. Run each model:

```bash
python code/train.py --task helmet --model cnn    --data prepared --out results
python code/train.py --task helmet --model resnet --data prepared --out results
python code/train.py --task car    --model cnn    --data prepared --out results
python code/train.py --task car    --model resnet --data prepared --out results
```

Each run writes `results/<task>_<model>/`: `model.keras`, `metrics.json`, `history.json`, `curves.png`.

5. Alert demo on one image pair:

```bash
python code/alert.py --helmet-model results/helmet_resnet/model.keras --helmet-img head.png \
                     --car-model results/car_resnet/model.keras --car-img car.jpg
```

Locally: `pip install -r requirements.txt`. A GPU is strongly recommended; ResNet50 on a CPU is slow.

---

## Datasets

| Dataset | Author | Licence | Used for |
|---|---|---|---|
| [Helmet Detection](https://www.kaggle.com/datasets/andrewmvd/helmet-detection) | Larxel (andrewmvd) | CC0: Public Domain | Model 1 |
| [Car Damage Severity Dataset](https://www.kaggle.com/datasets/prajwalbhamere/car-damage-severity-dataset) | Prajwal Bhamere | CC BY-NC-SA 4.0 | Model 2 |

The datasets are not redistributed here; download them from Kaggle. The only dataset images in this repository
are the small example grids in `assets/` and in the notebook output (helmet crops: public domain; car photos:
© their original owners via the Car Damage Severity Dataset, CC BY-NC-SA 4.0, shown for non-commercial
illustration with attribution).

---

## Limitations

- **Small test sets.** Only 33 "no helmet" test crops and 239 car images, so a difference of a few percent is noise.
  Report the confusion matrices, not only accuracy.
- **Run-to-run variation.** GPU training is not bit-for-bit repeatable even with a fixed seed; re-running the
  scratch CNNs moved their test accuracy by about 2-3 points. ResNet50 was much more stable.
- **Severity is hard and subjective.** 63.6% is well above chance (33%) but far from reliable; "moderate" is often
  confused with both neighbours.
- **Over-fitting on severity.** ResNet50's training accuracy reaches ~1.0 while validation stays below 0.7; more data or
  stronger regularisation would help more than more epochs.
- **Possible shortcut learning.** Watermarks and salvage-yard backgrounds in the car data may help the model for the
  wrong reason. A Grad-CAM check is the natural next step.
- **Mixed riders.** The helmet data includes bicyclists as well as motorcyclists.
- **No detector.** The system classifies given head crops and car images; a real deployment would first need a
  person / vehicle detector to find them in a camera frame.
- **Trained models not included.** The `model.keras` files (up to ~95 MB each) stay in the Kaggle notebook output.
