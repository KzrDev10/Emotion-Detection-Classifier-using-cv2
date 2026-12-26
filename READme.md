<div align="center">

# Emotion Detection Classifier

**Real-time facial emotion recognition powered by a fine-tuned MobileNetV3 model in PyTorch and live OpenCV webcam inference.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MobileNetV3-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time_CV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-FER2013-00B4D8?style=for-the-badge)

![Emotion Detection Classifier Banner](assets/banner.jpeg)

[Overview](#overview) · [Results & Confusion Matrix](#results--confusion-matrix) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Roadmap](#roadmap)

</div>

---

## Overview

Facial emotion recognition in the wild requires a model that is fast enough for real-time CPU/webcam loops without sacrificing too much classification accuracy. This project fine-tunes a lightweight **MobileNetV3** architecture on the **FER2013** dataset (7 emotion classes) and pairs it with an **OpenCV** live inference pipeline that tracks predictions with smoothing and real-time FPS overlay.

## Results & Confusion Matrix

| Metric | Value |
| :--- | :--- |
| **Backbone** | MobileNetV3 (PyTorch fine-tuned) |
| **Dataset** | FER2013 (7 emotion classes) |
| **Validation Accuracy** | **61.10%** |
| **Inference Mode** | Live CPU webcam (`cv2`) & single-image testing |

### Confusion Matrix

<div align="center">
  <img src="fer2013_mobilenetv3_cm.png" alt="FER2013 MobileNetV3 Confusion Matrix" width="700" />
</div>

### Per-Class Recall & Error Analysis (7,178 Validation Samples · 61.10% Acc.)

| Emotion | Support | Correct | Recall | Main Confusion / Leakage |
| :--- | :---: | :---: | :---: | :--- |
| **happy** | 1,774 | 1,500 | **84.6%** | `neutral` (5.9%), `sad` (3.8%) |
| **surprise** | 831 | 603 | **72.6%** | `fear` (9.3%), `neutral` (6.0%) |
| **neutral** | 1,233 | 790 | **64.1%** | `sad` (15.5%), `happy` (9.7%) |
| **sad** | 1,247 | 660 | **52.9%** | `neutral` (22.0%), `angry` (8.7%) |
| **angry** | 958 | 452 | **47.2%** | `sad` (16.6%), `neutral` (13.9%) |
| **disgust** | 111 | 41 | **36.9%** | `angry` (25.2%), `fear` (13.5%) |
| **fear** | 1,024 | 340 | **33.2%** | `sad` (21.1%), `neutral` (16.5%) |

### Key Takeaways
* **Strongest classes:** `happy` (84.6%) and `surprise` (72.6%) have the clearest visual separation, keeping webcam feedback responsive for expressive states.
* **Severe minority-class bottleneck:** `disgust` has only 111 validation samples and is frequently pulled into `angry` (25.2%).
* **High-overlap clusters:** `fear` (33.2% recall) and `angry` (47.2% recall) bleed heavily into `sad` (21.1% and 16.6%) and `neutral` (16.5% and 13.9%), while `sad` leaks 22.0% into `neutral`.
* **Next levers:** Class-weighted cross-entropy or focal loss for `disgust`, targeted augmentation on `fear`/`angry`, and temporal smoothing in `inference.py` to dampen frame-to-frame `neutral`/`sad` flicker.
* **Strengths:** MobileNetV3 keeps CPU webcam inference responsive while achieving solid baseline accuracy (61.10%) on a noisy, low-resolution benchmark like FER2013.
* **Known Limitations:** Visually similar negative emotions (such as fear, sadness, and anger) and subtle expressions are harder to separate on 48×48 grayscale-derived crops under varying webcam lighting.

## Architecture

```mermaid
flowchart LR
    A["Webcam Frame / Image"] --> B["OpenCV Face Detection & Crop"]
    B --> C["Preprocessing & Tensor Transform"]
    C --> D["Fine-Tuned MobileNetV3 (PyTorch)"]
    D --> E["Prediction Smoothing"]
    E --> F["Emotion Label + CPU FPS Overlay"]
  ```


> [!NOTE]
> **Model Weights:** Hosted on Hugging Face at [KzrDev10/fer2013-mobilenetv3-emotion](https://huggingface.co/KzrDev10/fer2013-mobilenetv3-emotion). Download the checkpoint and verify `metadata.json` matches your local inference scripts before running `webcam_emotion.py` or `test_image.py`.
