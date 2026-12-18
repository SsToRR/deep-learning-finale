# Does transfer learning work on real phone photos? (CSCI1409 Final, Option A)

**Task:** classify a photo of tableware into 5 classes: `cup`, `fork`, `knife`, `plate`, `spoon`.
**Question:** how much better is a pretrained CNN than a CNN trained from scratch, tested on my own phone photos?
**Main metric:** macro-F1 on my own test set (150 iPhone photos).

Everything (data preparation, models, training, evaluation, error analysis, figures, demo) is in **`project_A.ipynb`**.

## Data

| Split | Source | Images | Per class |
|---|---|---|---|
| train | Kaggle *Kitchenware Classification* | 1,600 | 320 |
| val | Kaggle *Kitchenware Classification* | 400 | 80 |
| test | **my own iPhone 16 photos**, 18 Dec 2026 | 150 | 30 |

**Training source:** [Kitchenware Classification](https://www.kaggle.com/competitions/kitchenware-classification)
competition by DataTalks.Club on Kaggle (2022). I use only its labeled `train.csv` part, only my 5 classes
(`glass` dropped), and a random sample of 400 images per class (seed 42), for faster training and balanced classes.
The Kaggle images are **not** in this repository; the notebook rebuilds `data/train` and `data/val` from the
downloaded zip. I checked the competition rules (18 Dec 2026): they allow this use. No synthetic images are used anywhere.

**Test set:** 150 photos I took myself with an iPhone 16 at home, converted from HEIC to JPG (long side 1600 px).
Date and camera metadata are kept, GPS location is removed. Original HEIC files are kept for the defense.

**Splits and leakage:**
- Train/val: stratified 80/20 split of the Kaggle images (seed 42).
- Test: only my own photos, never from Kaggle. An MD5 check over all files (in the notebook) finds no image shared between test and train/val.
- Duplicates: 2 Kaggle images appear twice with different labels (fork/spoon and fork/knife); all 4 files are removed.
- Limitation: each test class shows mostly **one physical object** (knife: two), photographed in different positions, backgrounds and lights.

## Labeling rules

One object per photo; the label is the type of the object:

| Class | Rule | Example |
|---|---|---|
| `cup` | a drinking vessel, with or without a handle; mugs are cups | `data/test/cup/IMG_6358.jpg` |
| `fork` | any fork with 2 or more tines | `data/test/fork/IMG_6377.jpg` |
| `knife` | table knives and kitchen knives | `data/test/knife/IMG_6475.jpg` |
| `plate` | flat or shallow dish for serving food, including its underside | `data/test/plate/IMG_6485.jpg` |
| `spoon` | any spoon: teaspoon, tablespoon | `data/test/spoon/IMG_6465.jpg` |

Unclear cases:
- Two classes in one photo: not used, the photo is retaken.
- Object seen edge-on (a plate held vertically, a spoon from the side): still labeled by the object type.
- Plate seen from below (underside with the maker's mark): `plate`.
- A hand holding the object is allowed; faces, documents and names are never in the frame.

## Results

Test macro-F1 on my own 150 phone photos (mean ± sample std over seeds 0, 1, 2 where 3 seeds are given):

| Setup | Seeds | Test macro-F1 | Test accuracy | Val macro-F1 |
|---|---|---|---|---|
| Small CNN from scratch (**baseline**) | 3 | 0.198 ± 0.024 | 0.260 ± 0.031 | 0.383 |
| ResNet18 pretrained, **fine-tuned** (**main model**) | 3 | **0.792 ± 0.029** | 0.800 ± 0.023 | 0.982 |
| ResNet18 pretrained, frozen feature extractor | 1 | 0.744 | 0.753 | 0.947 |
| ResNet18 fine-tuned, **no** data augmentation | 1 | 0.790 | 0.793 | 0.978 |

- The fine-tuned pretrained model is far better than the baseline (+0.59 macro-F1).
- **Negative result 1:** the from-scratch CNN is at chance level on my photos (0.20 for 5 classes). Each seed collapses onto one or two classes (seed 0: `fork` and `plate`, seed 1: `knife` and `spoon`, seed 2: `plate` and `fork`). 1,600 training images and 15 epochs are not enough to learn visual features from zero.
- **Negative result 2:** data augmentation did not help (0.792 vs 0.790, inside the seed-to-seed spread of ±0.029).
- **Domain gap:** the fine-tuned model reaches 0.98 on validation (Kaggle photos) but 0.79 on my photos.

Per-class correct predictions of the main model (seed 0, 30 photos per class): knife 29, cup 27, fork 26, spoon 24, **plate 16**.

## Error analysis (fine-tuned ResNet18, seed 0: 28 errors out of 150)

All errors with their causes: `results/errors_finetune.csv`, pictures: `results/errors_finetune.png`.

| Cause | Errors | Example |
|---|---|---|
| Angle: object seen edge-on or from the side, its typical shape is hidden | 18 (11 plate, 6 spoon, 1 knife) | plate held vertically looks like a thin line → predicted `knife` |
| Background: cluttered metal surface | 4 (fork) | all 4 photos of the fork on a waffle maker → `knife` |
| Hand-held: object held in a hand against a wall | 4 (3 cup, 1 plate) | Kaggle training photos mostly show objects lying on a surface |
| Look-alike class | 2 (plate) | plate seen from the side and below → `cup` |

No error was caused by light: photos in strong sunlight with hard shadows were classified correctly.

## Models and training

| Name | Model | Trained layers | Learning rate |
|---|---|---|---|
| `scratch` (baseline) | 3 × [conv 3×3 → batch norm → ReLU → max pool] (32, 64, 128 channels) → global average pool → linear | all (~94k parameters) | 1e-3 |
| `finetune` | ResNet18 pretrained on ImageNet, last layer replaced by a 5-class linear layer | all (~11M parameters) | 1e-4 |
| `frozen` | same ResNet18, pretrained layers frozen | last layer only | 1e-3 |

Shared settings: input 224×224, ImageNet normalization, cross-entropy loss, Adam, batch size 32, 15 epochs.
The weights of the epoch with the lowest validation loss are kept. Data augmentation (on by default):
random resized crop (70–100 %), horizontal flip, color jitter. All choices were made on validation; the test set
is evaluated at the end, after all 8 runs.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# download the Kaggle data and unzip it to ../kitchenware_kaggle (folder with train.csv and images/)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace project_A.ipynb   # or "Run all" in Jupyter
```

- Seeds: 0, 1, 2 for the main comparison; 0 for the other runs; 42 for the data split.
- Software: Python 3.9.6, library versions in `requirements.txt`, macOS 26.6.
- Hardware: MacBook with Apple M5, PyTorch `mps` backend (Mac GPU). One run takes about 5 minutes, all 8 runs about 45 minutes.
- Running the whole notebook again on the same machine gives exactly the same numbers.
- Trained weights (main model, `finetune_aug1_seed0.pt`): https://drive.google.com/file/d/1wv1aW_ojqs9lYSsH5MmtTMlA2bFA_h7W/view?usp=sharing

## Files

```
project_A.ipynb                    the whole project, with outputs
data/test/<class>/*.jpg            my own test set (150 photos)
results/experiment_log.csv         every training run: settings, best epoch, validation scores
results/test_results.csv           test accuracy and macro-F1 of every run
results/<run>_test_predictions.csv saved predictions (path, true, pred, confidence) for every reported number
results/<run>_loss.png             training and validation loss curves
results/confusion_matrix_finetune.png, errors_finetune.png, errors_finetune.csv
report/                            figures for the report and slides (made by section 6 of the notebook)
```

To recompute a reported number from saved predictions only (no model needed):
```python
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
df = pd.read_csv("results/finetune_aug1_seed0_test_predictions.csv")
print(accuracy_score(df.true, df.pred), f1_score(df.true, df.pred, average="macro"))   # 0.8133 0.8101
```

## Demo

Section 7 of the notebook: put a photo at `new_photo.jpg`, run the setup, data and models cells, then the demo cell.
