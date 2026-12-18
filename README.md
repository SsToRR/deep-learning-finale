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
downloaded zip. TODO: confirm the competition rules allow this use. No synthetic images are used anywhere.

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

Added after training.
