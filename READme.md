<div align="center">

# Emotion Detection Classifier

**Real-time facial emotion recognition powered by a fine-tuned MobileNetV3 model in PyTorch and live OpenCV webcam inference.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MobileNetV3-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time_CV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-FER2013-00B4D8?style=for-the-badge)

![Emotion Detection Classifier Banner](assets/banner.jpg)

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

### Key Diagnostics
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