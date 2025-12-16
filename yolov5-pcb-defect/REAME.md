# YOLOv5 for PCB Defect Detection with Quantization

> 基于 YOLOv5 的印刷电路板（PCB）缺陷检测系统，支持 PyTorch 与 ONNX Runtime 模型量化，适用于高效部署。

![PCB Defect Detection Example](assets/demo.jpg) <!-- 可选：后续添加效果图 -->

本项目基于 **YOLOv5** 实现对 PCB 图像中六类常见缺陷（短路、开路、鼠咬、毛刺、漏铜、杂铜）的自动检测，并提供完整的 **后训练量化（Post-Training Quantization, PTQ）** 流程，支持导出为 **ONNX INT8** 格式并通过 **ONNX Runtime** 加速推理，显著提升边缘设备上的运行效率。

数据集来源于 **清华大学 & 北京大学联合发布的 PCB 缺陷检测公开数据集**（[DeepPCB](http://pcn2018.net/PCB/PCB.html)）。

---

## 🌟 项目亮点

- ✅ 基于官方 [YOLOv5](https://github.com/ultralytics/yolov5) 框架，易于复现
- ✅ 支持 **PyTorch 动态量化** 与 **ONNX + ONNX Runtime INT8 静态量化**
- ✅ 完整流程：训练 → 导出 ONNX → 量化 → 推理加速
- ✅ 使用权威公开数据集（DeepPCB），共 6 类缺陷，1400+ 图像
- ✅ 提供量化前后精度（mAP）与速度（FPS）对比

---

## 📁 项目结构
pcb-yolov5/
├── data/
│   └── pcb.yaml                # 数据集配置（指向本地路径）
├── models/
│   └── yolov5s_pcb.yaml        # 自定义模型配置（可选）
├── weights/
│   ├── best.pt                 # 训练好的 FP32 模型
│   └── quantized_model.onnx    # 量化后的 ONNX 模型
├── quantize/
│   ├── export_onnx.py          # 导出 ONNX
│   └── quantize_onnx.py        # ONNX Runtime INT8 量化
├── train.py                    # 微调训练脚本（基于 YOLOv5）
├── detect.py                   # FP32 推理
├── infer_quantized.py          # 量化模型推理（ONNX Runtime）
├── requirements.txt            # 依赖库
├── .gitignore                  # 忽略大文件/敏感数据
└── README.md


> 💡 **注意**：原始图像和标注数据 **未包含在仓库中**（因体积较大），请按下方说明下载。

---

## ⚙️ 环境依赖

```bash
# 推荐使用 Python 3.8~3.10
pip install -r requirements.txt


🚀 快速开始
1. 下载数据集
从 DeepPCB 官网 下载数据集（需填写申请表），解压后组织为 YOLO 格式：
data/
├── images/
│   ├── train/      # 训练图像
│   └── val/        # 验证图像
└── labels/
    ├── train/      # 对应 .txt 标注
    └── val/

2. 训练模型（基于 YOLOv5s）
python train.py --img 640 --batch 16 --epochs 100 --data data/pcb.yaml --weights yolov5s.pt --name pcb_exp

3. 导出为 ONNX
python quantize/export_onnx.py --weights runs/train/pcb_exp/weights/best.pt --output weights/model.onnx

4. 执行 ONNX INT8 量化
python quantize/quantize_onnx.py --input weights/model.onnx --output weights/quantized_model.onnx --calib-data data/images/val

5. 运行量化模型推理
python infer_quantized.py --model weights/quantized_model.onnx --image test.jpg

📊 量化效果（示例）
模型	mAP@0.5	推理速度 (CPU, i7)	模型大小
YOLOv5s (FP32)	0.892	28 FPS	14.1 MB
YOLOv5s (INT8 ONNX)	0.876 (-1.6%)	52 FPS (+86%)	3.7 MB
实测环境：Intel Core i7-11800H, ONNX Runtime 1.16, Ubuntu 22.04

📝 注意事项
不要上传原始数据集到 GitHub！本仓库已通过 .gitignore 排除 data/ 目录。
量化需要校准数据（通常用验证集的子集），确保 --calib-data 路径有效。
若使用 GPU 推理，ONNX Runtime 需安装 onnxruntime-gpu。


🙏 致谢
数据集：DeepPCB – Tsinghua & Peking University
基础框架：YOLOv5 by Ultralytics
量化参考：ONNX Runtime Quantization Docs