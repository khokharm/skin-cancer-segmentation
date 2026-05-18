## Overview
This project implements two U-Net-based segmentation models for dermoscopic skin lesion 
analysis, trained on the HAM10000-derived Skin Cancer Lesions Segmentation dataset from Kaggle.

Dermoscopic image analysis by clinicians is time-consuming and subject to inter-observer 
variability. This project explores deep learning as a means of reliably delineating lesion 
boundaries across multiple skin cancer types.

## Models
- **Single-class U-Net** — Trained exclusively on melanocytic nevi (NV) images, 
  allowing the network to specialize on a single lesion morphology.
- **Multi-class U-Net** — Trained on all seven lesion types (MEL, NV, BCC, AKIEC, BKL, 
  DF, VASC) using stratified sampling and inverse-frequency sample weighting to handle 
  severe class imbalance.

Both models share the same architecture (32-filter base, 256×256 input) and are trained 
with a combined BCE + Dice loss.

## Results
| Model         | Dice     | IoU    |
|---------------|----------|--------|
| NV-only       | 0.9491   | 0.9034 |
| All-classes   | 0.9028   | —      |
| Macro Dice    | 0.8972   | —      |

Specializing on a single class yields higher peak performance, while the class-balanced 
multi-class model provides strong, generalizable segmentation across under-represented 
lesion types.

## Tech Stack
- Python, TensorFlow/Keras
- U-Net (encoder-decoder with skip connections)
- Loss: Binary Cross-Entropy + Dice Loss
- Metrics: Dice Coefficient, IoU, Precision, Recall
- Dataset: HAM10000 / Kaggle Skin Cancer Lesions Segmentation
