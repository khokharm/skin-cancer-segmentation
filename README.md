# Skin Lesion Segmentation — U-Net Project
**Course:** Neural Networks — Toronto Metropolitan University (TMU)

## Overview
This project implements two U-Net-based segmentation models for dermoscopic skin lesion
analysis, trained on the HAM10000-derived Skin Cancer Lesions Segmentation dataset from Kaggle.

Dermoscopic image analysis by clinicians is time-consuming and subject to inter-observer
variability. This project explores deep learning as a means of reliably delineating lesion
boundaries across multiple skin cancer types — mirroring challenges in medical imaging more
broadly, such as those described in brain tumor MRI segmentation research (Arafat et al., 2023).

## Models
- **Single-class U-Net** — Trained exclusively on melanocytic nevi (NV) images,
  allowing the network to specialize on a single lesion morphology.
- **Multi-class U-Net** — Trained on all seven lesion types (MEL, NV, BCC, AKIEC, BKL,
  DF, VASC) using stratified sampling and inverse-frequency sample weighting to handle
  severe class imbalance.

Both models share the same architecture (32-filter base, 256×256 input) and are trained
with a combined BCE + Dice loss.

## Architecture
The U-Net architecture follows an encoder-decoder structure with skip connections:
- **Encoder (contracting path):** successive convolutional blocks with max pooling to
  capture context and reduce spatial dimensions
- **Decoder (expanding path):** up-convolution layers that restore spatial resolution
- **Skip connections:** concatenate encoder feature maps to the decoder at each level,
  preserving fine-grained spatial detail for precise boundary segmentation

This design is well-established in biomedical image segmentation and was similarly employed
for brain tumor delineation in MRI scans (Arafat et al., 2023), underscoring its
versatility across medical imaging domains.

## Results
| Model         | Dice     | IoU    |
|---------------|----------|--------|
| NV-only       | 0.9491   | 0.9034 |
| All-classes   | 0.9028   | —      |
| Macro Dice    | 0.8972   | —      |

Specializing on a single class yields higher peak performance, while the class-balanced
multi-class model provides strong, generalizable segmentation across under-represented
lesion types.

For reference, the brain tumor segmentation U-Net from Arafat et al. (2023) achieved a
Dice coefficient of 0.94 on MRI data — consistent with the performance range observed here,
validating U-Net as a robust architecture across different medical imaging tasks.

## Tech Stack
- Python, TensorFlow/Keras
- U-Net (encoder-decoder with skip connections)
- Loss: Binary Cross-Entropy + Dice Loss
- Metrics: Dice Coefficient, IoU, Precision, Recall
- Dataset: HAM10000 / Kaggle Skin Cancer Lesions Segmentation

## Dataset
The **HAM10000** ("Human Against Machine with 10000 training images") dataset contains
dermatoscopic images across seven diagnostic categories:

| Label  | Description                          |
|--------|--------------------------------------|
| MEL    | Melanoma                             |
| NV     | Melanocytic nevi                     |
| BCC    | Basal cell carcinoma                 |
| AKIEC  | Actinic keratoses / intraepithelial carcinoma |
| BKL    | Benign keratosis-like lesions        |
| DF     | Dermatofibroma                       |
| VASC   | Vascular lesions                     |

Class imbalance is significant — NV dominates the dataset — motivating the use of
inverse-frequency sample weighting in the multi-class model.

## Key Concepts (Neural Networks Course)
Relevant topics from the TMU Neural Networks course demonstrated in this project:

- **Convolutional Neural Networks (CNNs):** spatial feature extraction via learned filters
- **Encoder-Decoder Architectures:** hierarchical feature learning with spatial recovery
- **Skip Connections:** gradient flow and fine detail preservation (cf. ResNet principles)
- **Loss Functions:** combining Binary Cross-Entropy for pixel-level classification with
  Dice Loss to directly optimize the overlap metric
- **Class Imbalance Handling:** inverse-frequency weighting and stratified sampling
- **Evaluation Metrics:** Dice coefficient, IoU (Jaccard index), Precision, Recall

## Related Work
This project draws on the broader literature in deep learning for medical image segmentation:

- **Arafat, A., Mamtani, D., & Jansi, K.R. (2023).** *Brain Tumor MRI Image Segmentation
  and Classification based on Deep Learning Techniques.* 2023 2nd International Conference
  on Smart Technologies and Systems for Next Generation Computing (ICSTSN). IEEE.
  — Demonstrates U-Net + CNN pipeline for brain MRI segmentation and VGG-16-based
  classification, achieving ~0.94 Dice for segmentation and ~99% classification accuracy.

## File Structure
```
├── Skin_Cancer_NV_only_Final.ipynb      # Single-class (NV) U-Net training & evaluation
├── Skin_Cancer_AllClasses_final.ipynb   # Multi-class U-Net with class balancing
└── README.md
```