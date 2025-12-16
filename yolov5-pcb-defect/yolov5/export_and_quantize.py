import os
import cv2
import numpy as np
from pathlib import Path
from models.experimental import attempt_load
from utils.general import non_max_suppression
from utils.augmentations import letterbox
import torch
import onnx
import onnxruntime
from onnxruntime.quantization import QuantType, quantize_static
from onnxruntime.quantization.calibrate import CalibrationDataReader

# ================== 配置 ==================
WEIGHTS = 'best.pt'
CALIB_IMG_DIR = 'calibration/'  # 校准图像文件夹（50-200张）
OUTPUT_ONNX = 'best.onnx'
QUANTIZED_ONNX = 'best_quantized.onnx'
IMG_SIZE = 640
BATCH_SIZE = 1
NUM_CALIBRATION_SAMPLES = 200  # 最多使用多少张图


# =========================================

# Step 1: 导出 YOLOv5 为 ONNX
def export_onnx():
    print("📦 正在导出 ONNX 模型...")
    model = attempt_load(WEIGHTS, device='cpu')  # 导出用 CPU 即可
    model.eval()
    dummy_input = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model,
        dummy_input,
        OUTPUT_ONNX,
        input_names=['images'],
        output_names=['output'],
        dynamic_axes=None,  # 静态 shape 更利于量化
        opset_version=11,
        verbose=False
    )
    print(f"✅ ONNX 模型已保存至 {OUTPUT_ONNX}")


# Step 2: 定义校准数据读取器
class PCBDataReader(CalibrationDataReader):
    def __init__(self, img_dir, img_size=640, max_samples=200):
        self.img_paths = [
                             str(p) for p in Path(img_dir).rglob('*')
                             if p.suffix.lower() in ('.jpg', '.jpeg', '.png')
                         ][:max_samples]
        self.img_size = img_size
        self.current_idx = 0

    def get_next(self):
        if self.current_idx >= len(self.img_paths):
            return None
        img_path = self.img_paths[self.current_idx]
        self.current_idx += 1

        # 读图 + 预处理（与 YOLOv5 推理一致）
        img0 = cv2.imread(img_path)
        img = letterbox(img0, new_shape=self.img_size, auto=False)[0]  # 关闭 auto（保持固定 shape）
        img = img.transpose((2, 0, 1))  # HWC -> CHW
        img = np.ascontiguousarray(img)
        img = img.astype(np.float32) / 255.0  # 归一化到 [0,1]
        img = np.expand_dims(img, axis=0)  # 添加 batch 维度

        return {'images': img}


# Step 3: 执行静态量化
def quantize_model():
    print("🔍 开始 INT8 后训练量化（PTQ）...")
    calib_reader = PCBDataReader(CALIB_IMG_DIR, img_size=IMG_SIZE, max_samples=NUM_CALIBRATION_SAMPLES)

    quantize_static(
        model_input=OUTPUT_ONNX,
        model_output=QUANTIZED_ONNX,
        calibration_data_reader=calib_reader,
        quant_format=onnxruntime.quantization.QuantFormat.QDQ,  # QDQ 兼容性好
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=['Conv', 'MatMul'],  # 可按需调整
        per_channel=False,
        reduce_range=False,
        nodes_to_exclude=[]
    )
    print(f"✅ 量化模型已保存至 {QUANTIZED_ONNX}")


# 主流程
if __name__ == "__main__":
    # 1. 导出 ONNX
    export_onnx()

    # 2. 量化
    quantize_model()

    print("\n🎉 量化完成！现在你可以用 ONNX Runtime 测试量化模型的速度与精度。")