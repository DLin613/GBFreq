# ✨ Adaptive Granular and Frequency Interaction for Infrared and Visible Image Fusion

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c?logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-Supported-76B900?logo=nvidia&logoColor=white)

[English](README.md) | **简体中文**

> 🌡️ 红外 × 📷 可见光，让互补信息在融合图像中相遇。

这里是论文 **Adaptive Granular and Frequency Interaction for Infrared and Visible Image Fusion** 的代码仓库，围绕自适应粒球与频率交互开展红外与可见光图像融合研究。

📌 **当前为部分开源阶段：已公开网络结构、相关组件和损失函数。论文接收后，将进一步公开自适应粒球代码、训练代码、融合代码及网络权重。**

## 🖼️ 定性比较｜Qualitative Comparison

![Qualitative comparison 1](assets/qualitative-comparison-1.png)

![Qualitative comparison 2](assets/qualitative-comparison-2.png)

## 📦 开源进度｜分阶段解锁

### ✅ 当前已公开

- [x] 网络结构
- [x] 相关组件
- [x] 损失函数

### ⏳ 论文接收后公开

- [ ] 自适应粒球代码
- [ ] 训练代码
- [ ] 融合代码
- [ ] 网络权重

🌱 后续内容将在论文接收后更新至本仓库，欢迎关注更新。

## 📂 文件速览｜先从这里看起

想了解网络如何组织、组件如何交互，可以从下面这些文件开始 👇

| 文件 | 内容介绍 |
| --- | --- |
| [`net/network.py`](net/network.py) | 整体网络结构，串联频率分解、自适应粒球接口、编码器与解码器。 |
| [`net/encoder.py`](net/encoder.py) | 编码器与高、低频特征融合模块。 |
| [`net/decoder.py`](net/decoder.py) | 解码器，将融合特征重建为输出图像。 |
| [`components.py`](components.py) | 网络相关组件，包括 Haar 小波分解、注意力及频率交互模块等。 |
| [`loss/fusion_loss.py`](loss/fusion_loss.py) | 融合损失的组合与调用。 |
| [`loss/loss.py`](loss/loss.py) | 强度、梯度、结构相似性、对比度和频率等损失项的实现。 |

💡 当前公开内容主要用于了解模型结构与实现思路；完整训练与融合流程将在后续开放。

## 💬 联系与支持

📊 如果你需要相关实验数据，欢迎联系我。

⭐ 如果这项工作对你的研究或学习有所帮助，欢迎点个 **Star**，感谢你的关注与支持！
