# ✨ GBFreq: Adaptive Granular Ball and Frequency Interaction for Infrared and Visible Image Fusion

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c?logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-Supported-76B900?logo=nvidia&logoColor=white)

**English** | [简体中文](README_zh-CN.md)

> 🌡️ Infrared × 📷 Visible: bringing complementary information together.

This repository accompanies the paper **GBFreq: Adaptive Granular Ball and Frequency Interaction for Infrared and Visible Image Fusion**, which explores adaptive granular balls and frequency interaction for infrared and visible image fusion.

📌 **This is a partial release: the network architecture, supporting components, and loss functions are currently available. Adaptive granular ball code, training code, fusion code, and model weights will be released after the paper is accepted.**

## 🖼️ Qualitative Comparison

![Qualitative comparison 1](assets/qualitative-comparison-1.png)

![Qualitative comparison 2](assets/qualitative-comparison-2.png)

## 📦 Release Roadmap

### ✅ Available Now

- [x] Network architecture
- [x] Supporting components
- [x] Loss functions

### ⏳ Coming After Paper Acceptance

- [ ] Adaptive granular ball code
- [ ] Training code
- [ ] Fusion code
- [ ] Model weights

🌱 The remaining materials will be added to this repository after the paper is accepted. Stay tuned!

## 📂 File Guide

Curious about the architecture and how the components fit together? Start here 👇

| File | Description |
| --- | --- |
| [`net/network.py`](net/network.py) | Overall architecture connecting frequency decomposition, the adaptive granular ball interface, the encoder, and the decoder. |
| [`net/encoder.py`](net/encoder.py) | Encoder and fusion modules for high- and low-frequency features. |
| [`net/decoder.py`](net/decoder.py) | Decoder that reconstructs the output image from fused features. |
| [`components.py`](components.py) | Supporting components, including Haar wavelet decomposition, attention, and frequency interaction modules. |
| [`loss/fusion_loss.py`](loss/fusion_loss.py) | Composition and computation of the fusion loss. |
| [`loss/loss.py`](loss/loss.py) | Implementations of intensity, gradient, structural similarity, contrast, and frequency loss terms. |

💡 The current release is intended for exploring the model architecture and implementation. The complete training and fusion workflows will follow in a later release.

## 💬 Contact & Support

📊 If you need experimental data related to this work, feel free to contact me.

⭐ If this work helps with your research or learning, please consider giving the repository a **Star**. Thank you for your interest and support!
