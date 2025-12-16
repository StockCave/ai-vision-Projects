import onnxruntime as ort
import numpy as np
import time
from pathlib import Path
import cv2
from utils.augmentations import letterbox  # 确保 yolov5/utils 在路径中

# ========== 配置 ==========
ONNX_FP32 = "best.onnx"          # 你的 ONNX FP32 模型
ONNX_INT8  = "best_quantized.onnx"  # 你的 ONNX INT8 模型
TEST_IMG_DIR = "valid/"    # 和 test_yolov5_speed.py 相同
IMG_SIZE = 640
MAX_IMGS = 100
NUM_WARMUP = 10
# =========================

def load_test_images(img_dir, img_size=640, max_imgs=100):
    """复用与 test_yolov5_speed.py 完全相同的预处理"""
    imgs = []
    for p in Path(img_dir).rglob("*"):
        if p.suffix.lower() in (".jpg", ".png"):
            im0 = cv2.imread(str(p))
            if im0 is None:
                continue
            # 关键：使用 YOLOv5 默认的 letterbox（auto=False, stride=32）
            im = letterbox(im0, img_size, auto=False, stride=32)[0]
            im = im.transpose((2, 0, 1))  # HWC -> CHW
            im = np.ascontiguousarray(im)
            imgs.append(im)
            if len(imgs) >= max_imgs:
                break
    return imgs  # list of [3, H, W] numpy arrays

def preprocess_for_onnx(img_np, img_size=640):
    """
    将单张 [3, H, W] numpy 图像转为 ONNX 输入格式: [1, 3, 640, 640] float32
    """
    # 归一化到 [0, 1]
    img_norm = img_np.astype(np.float32) / 255.0
    # 添加 batch 维度
    img_input = np.expand_dims(img_norm, axis=0)  # [1, 3, H, W]
    return img_input

def benchmark_onnx_model(model_path, images, num_warmup=10):
    """测试 ONNX 模型在 CPU 上的推理速度"""
    print(f"🔍 加载模型: {model_path}")
    sess = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]  # 强制 CPU
    )
    input_name = sess.get_inputs()[0].name

    # 预热
    for _ in range(num_warmup):
        input_tensor = preprocess_for_onnx(images[0])
        _ = sess.run(None, {input_name: input_tensor})

    # 正式测试
    times = []
    for img in images:
        input_tensor = preprocess_for_onnx(img)
        start = time.time()
        _ = sess.run(None, {input_name: input_tensor})
        elapsed = time.time() - start
        times.append(elapsed)

    avg_time = sum(times) / len(times)
    fps = 1.0 / avg_time
    return avg_time, fps

# 主程序
if __name__ == "__main__":
    # 加载和之前完全相同的图像
    images = load_test_images(TEST_IMG_DIR, IMG_SIZE, MAX_IMGS)
    print(f"✅ 加载 {len(images)} 张测试图像（与 test_yolov5_speed.py 一致）")

    # 测试 ONNX FP32
    time_fp32, fps_fp32 = benchmark_onnx_model(ONNX_FP32, images, NUM_WARMUP)

    # 测试 ONNX INT8
    time_int8, fps_int8 = benchmark_onnx_model(ONNX_INT8, images, NUM_WARMUP)

    # 输出结果（与之前表格风格一致）
    print("\n" + "="*70)
    print("📊 ONNX 模型 CPU 推理速度对比（相同数据集）")
    print("="*70)
    print(f"{'模型':<20} {'平均延迟 (ms)':<15} {'FPS':<10} {'加速比'}")
    print("-"*70)
    print(f"{'ONNX FP32':<20} {time_fp32*1000:<15.2f} {fps_fp32:<10.2f} 1.0×")
    print(f"{'ONNX INT8':<20} {time_int8*1000:<15.2f} {fps_int8:<10.2f} ↑{fps_int8/fps_fp32:.1f}×")
    print("="*70)