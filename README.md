# Makima: multi-label retinal disease detection with deep learning

Detecting **diabetic retinopathy (D)**, **glaucoma (G)** and **age-related macular degeneration (A)** in colour fundus (retina) photographs. One image can show more than one disease, so each model predicts three independent labels.

MSc course project, Deep Learning, University of Oulu.
**Mursal Akhtar Aziz:** model design, code and experiments. **Arslan Sultan:** project report.

**Technical report:** [Makima_report.pdf](Makima_report.pdf)

## Results

Macro F1 over the three diseases:

| Model | Test set | Macro F1 |
|---|---|---|
| SE-ResNet18, best single model | Offsite test (200 images) | **82.05%** |
| Final weighted ensemble | Onsite **blind** test (250 images) | **80.19%** |

The onsite test set was blind: its labels were never available during development. The final ensemble scored **1.39% above the course reference ResNet18 baseline** on that set.

Per disease, glaucoma was detected best. AMD was the hardest, with subtle macular changes and lower recall.

## What was done

| Stage | Question | Finding |
|---|---|---|
| **1. Transfer learning** (`task1.py`) | How much of a pretrained network needs retraining for fundus images? | Starting from pretrained ResNet18 and EfficientNet-B0 weights provided by the course, compared a frozen backbone, head-only training and full fine-tuning. **Full fine-tuning gave the best results.** |
| **2. Class imbalance** (`task2.py`, `task2_improved.py`) | Which loss handles rare classes best? | Compared binary cross-entropy, focal loss and class-balanced loss. **Class-balanced loss improved macro F1 by 1.21% over BCE** on a fully fine-tuned ResNet18. Focal loss did not help. |
| **3. Attention** (`task3.py`) | Do attention modules help ResNet18? | Added Squeeze-and-Excitation (SE) and multi-head attention (MHA). **SE gave the best single model.** MHA helped glaucoma but was weaker overall and needed far more memory. |
| **4. Ensemble and inference** (`task4.py`, `task4_improved.py`, `task4_final.py`) | How far can combining models and tuning inference go? | Weighted ensemble of SE-ResNet18, MHA-ResNet18 and class-balanced ResNet18, with five-view test-time augmentation and **per-class decision thresholds** tuned on validation data. |

**What did not work:** aggressive test-time augmentation and longer training with more complex losses both made results worse.

## Repository layout

| File | Purpose |
|---|---|
| `code_template.py` | Shared dataset class, model builder and evaluation (course template) |
| `task1.py` | Stage 1: frozen, head-only and full fine-tuning |
| `task2.py`, `task2_improved.py` | Stage 2: loss functions for class imbalance |
| `task3.py` | Stage 3: SE and multi-head attention on ResNet18 |
| `task4.py`, `task4_improved.py`, `task4_final.py` | Stage 4: test-time augmentation, threshold tuning and ensembles |
| `generate_predictions.py` | Predictions for the blind onsite test set |
| `train.csv`, `val.csv`, `offsite_test.csv` | Labels for each split (id, D, G, A) |
| `onsite_test_submission.csv` | Submitted predictions for the blind test set |
| `checkpoints/`, `pretrained_backbone/` | Model weights |

## Data

Images come from the **ODIR** fundus dataset, as provided for the course, and are **not included in this repository**.

| Split | Images |
|---|---|
| Train | 800 |
| Validation | 200 |
| Offsite test | 200 |
| Onsite (blind) test | 250 |

Images are resized to 256 × 256 RGB. The scripts expect them in:

```
images/train/  images/val/  images/offsite_test/  images/onsite_test/
```

## How to run

Python 3; a GPU is recommended.

```bash
pip install -r requirements.txt
python task1.py            # transfer learning comparison
python task2.py            # loss functions
python task3.py            # attention modules
python task4_final.py      # final ensemble
python generate_predictions.py
```

## Stack

Python · PyTorch · torchvision · scikit-learn · pandas · NumPy · Pillow

*This is a course project. It is not published research and not intended for clinical use.*
