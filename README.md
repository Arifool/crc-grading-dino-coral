# 🔬 Self-Supervised & Ordinal-Aware Deep Learning for Colorectal Cancer Grading

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research-purple)

**A comparative study of six deep learning architectures for histopathological grading of colorectal cancer, combining self-supervised pretraining with ordinal-aware classification.**

[Paper](#paper) • [Architecture](#architecture) • [Results](#results) • [Usage](#usage) • [Dataset](#dataset)

</div>

---

## 📌 Overview

This repository contains the implementation of our research on automated **Colorectal Cancer (CRC) histopathology grading** using a novel hybrid framework that combines:

- **DINO** (Self-Distillation with No Labels) for self-supervised ViT pretraining
- **CORAL** (Cumulative Ordinal Regression with Absolute Logits) for ordinal-aware classification
- Comprehensive comparison across **6 model architectures**

> 🏥 Clinical motivation: Grade 3 (poorly differentiated) CRC tumors are the hardest to detect yet most critical for prognosis. Our framework improves Grade 3 F1 by **up to 17.3 percentage points** over supervised CNN baselines.

---

## 🧠 Architecture

The proposed **Hybrid ViT-DINO + CORAL** framework:

```
Input Image (224×224)
    ↓ CLAHE + Augmentation
    ↓
ViT-Base Backbone (DINO pretrained)
    → 12 Transformer Encoder Blocks
    → CLS Token → 768-D Feature Vector
    ↓
CORAL Ordinal Regression Head
    → K-1 shared binary classifiers
    → Cumulative probability outputs
    ↓
Grade Prediction (Grade 1 / 2 / 3)
```

**Key design choices:**
- **Self-supervised pretraining** with DINO avoids need for large labeled datasets
- **CORAL loss** explicitly models ordinal grade relationships, penalizing severe misclassifications more than adjacent-grade errors
- **Grad-CAM** visualization for clinical interpretability

---

## 📊 Results

### Overall Classification Performance

| Model | Accuracy (%) | Macro-F1 | Weighted-F1 | Severe Misclass. (%) |
|---|---|---|---|---|
| CNN-ResNet-50 (Baseline) | 78.4 ± 1.8 | 0.754 | 0.781 | 5.7 |
| MoCo v2 ResNet-50 | 83.2 ± 1.4* | 0.810 | 0.829 | 3.2 |
| ConvNeXt-Tiny | 82.6 ± 1.5* | 0.803 | 0.823 | 4.1 |
| MAE-ViT | 85.7 ± 1.2** | 0.837 | 0.854 | 2.3 |
| **DINO-ViT + CORAL (Ours)** | **84.9 ± 1.1**\*\* | **0.831** | **0.847** | **2.3** |
| CTransPath† | 87.3 ± 0.9** | 0.859 | 0.871 | 2.7 |

> *p < 0.01, **p < 0.001 vs. CNN-ResNet-50 baseline. †Domain-specific foundation model pretrained on millions of pathology images.

### Grade-Specific Performance (F1)

| Model | Grade 1 | Grade 2 | Grade 3 | Balanced F1 |
|---|---|---|---|---|
| CNN-ResNet-50 | 0.823 | 0.745 | 0.696 | 0.754 |
| **DINO-ViT + CORAL** | **0.897** | **0.829** | **0.769** | **0.832** |
| CTransPath | 0.912 | 0.847 | 0.819 | 0.859 |

### Probability Calibration (ECE — lower is better)

| Model | ECE | Brier Score |
|---|---|---|
| CNN-ResNet-50 | 0.142 | 0.386 |
| DINO-ViT + CORAL | 0.068 | 0.262 |
| CTransPath | 0.065 | 0.255 |

---

## 🗂️ Repository Structure

```
crc-grading/
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml                # All hyperparameters
├── src/
│   ├── dataset.py                 # CRC dataset loader, augmentations, CLAHE
│   ├── models.py                  # ViT-DINO backbone + CORAL head
│   ├── losses.py                  # CORAL ordinal loss
│   ├── train.py                   # Training loop with early stopping
│   ├── evaluate.py                # Metrics: accuracy, F1, ECE, AUC
│   └── gradcam.py                 # Grad-CAM for ViT interpretability
├── scripts/
│   ├── train_dino_coral.py        # Main training script
│   └── predict.py                 # Inference on new images
├── notebooks/
│   └── hybrid-vit-dino-coral.ipynb  # Full experiment notebook (Kaggle)
└── assets/
    └── architecture.png           # Model diagram
```

---

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/crc-grading-dino-coral.git
cd crc-grading-dino-coral

pip install -r requirements.txt
```

**Requirements:** Python 3.8+, CUDA 11.3+ recommended

---

## 📦 Dataset

We use the **CRC-HGD-v1** dataset — a histopathological image dataset for grading colorectal cancer, acquired at 20× magnification (H&E stained).

| Grade | Class | Total | Train | Val | Test |
|---|---|---|---|---|---|
| Grade 1 | Well Differentiated | 129 | 90 | 19 | 20 |
| Grade 2 | Moderately Differentiated | 107 | 75 | 16 | 16 |
| Grade 3 | Poorly Differentiated | 49 | 34 | 7 | 8 |
| **Total** | | **285** | **199** | **42** | **44** |

**Preprocessing pipeline:**
1. Tissue detection — exclude background (< 80% tissue coverage)
2. Patch extraction — non-overlapping 224×224 patches
3. Macenko color normalization for H&E stain consistency
4. ImageNet normalization: mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`

---

## 🚀 Usage

### Training

```bash
python scripts/train_dino_coral.py \
    --data_root /path/to/CRC-HGD-v1 \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-4 \
    --output_dir ./checkpoints
```

### Inference

```python
from src.models import ViT_DINO_CORAL
import torch
from PIL import Image
from torchvision import transforms

# Load model
model = ViT_DINO_CORAL(num_classes=3)
model.load_state_dict(torch.load("checkpoints/best_model.pth"))
model.eval()

# Predict
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

img = transform(Image.open("patch.png").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    logits = model(img)  # CORAL logits: (1, K-1)
    probs = torch.sigmoid(logits).sum(dim=1)  # ordinal rank score
    grade = int(torch.round(probs).clamp(0, 2).item())

print(f"Predicted CRC Grade: {grade + 1}")
```

---

## 🔬 Key Contributions

1. **First direct comparison** of self-supervised pretraining paradigms (MAE, MoCo v2, DINO) vs. supervised CNNs for CRC grading on a balanced/imbalanced dataset
2. **CORAL ordinal regression** integration with ViT-DINO, reducing severe (off-by-two) misclassification from **5.7% → 2.3%** (Cohen's d = 2.89)
3. **Superior probability calibration** — self-supervised models achieve ECE < 0.08 vs. 0.142 for supervised baseline
4. **Grad-CAM for ViT** — adapted reshape transform for transformer attention maps

---

## 📄 Paper

> **Self-Supervised and Ordinal-Aware Deep Learning Framework for Colorectal Cancer Histopathology Grading**  
> Md. Ariful Islam, Mahedi Masnad Ether, Farjana Zannat Juthi, Kazi Maisha Mehzabin, Yeasin Md. Al Kafi, Israt Jahan, Ahmed Wasif Reza  
> Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh

---

## 👥 Authors

| Name | Role |
|---|---|
| Md. Ariful Islam | Lead Developer & Researcher |
| Mahedi Masnad Ether | Co-Researcher |
| Farjana Zannat Juthi | Co-Researcher |
| Kazi Maisha Mehzabin | Co-Researcher |
| Yeasin Md. Al Kafi | Co-Researcher |
| Israt Jahan | Co-Researcher |
| Ahmed Wasif Reza | Supervisor |

---

## 📜 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
⭐ If you find this work useful, please star the repository!
</div>
