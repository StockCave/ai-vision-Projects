import torch
import time
from models.experimental import attempt_load
from utils.general import non_max_suppression
import os

# ========== 配置 ==========
WEIGHTS = "best.pt"
TEST_IMG_DIR = "valid/"  # 和 test_yolov5_speed.py 相同
IMG_SIZE = 640
MAX_IMGS = 100
NUM_WARMUP = 10
# =========================

# 复用你的数据加载函数（确保和 test_yolov5_speed.py 一致）
def load_test_images(img_dir, img_size=640, max_imgs=100):
    from pathlib import Path
    from utils.augmentations import letterbox
    import cv2
    imgs = []
    for p in Path(img_dir).rglob("*"):
        if p.suffix.lower() in (".jpg", ".png"):
            im0 = cv2.imread(str(p))
            if im0 is None:
                continue
            im = letterbox(im0, img_size, auto=False, stride=32)[0]
            im = im.transpose((2, 0, 1))  # HWC -> CHW
            imgs.append(torch.from_numpy(im))
            if len(imgs) >= max_imgs:
                break
    return imgs

# 测试 GPU 上的 FP16
def test_fp16_on_gpu(images):
    print("🚀 测试 FP16 模型 (GPU)...")
    model = attempt_load(WEIGHTS, device="cuda")
    model.eval().half()

    # 预热
    for _ in range(NUM_WARMUP):
        img = images[0].unsqueeze(0).to("cuda").float() / 255.0
        img = img.half()
        _ = model(img)
    torch.cuda.synchronize()

    # 正式测试
    times = []
    with torch.no_grad():
        for img_cpu in images:
            img = img_cpu.unsqueeze(0).to("cuda").float() / 255.0
            img = img.half()
            start = time.time()
            pred = model(img)
            torch.cuda.synchronize()
            times.append(time.time() - start)

    avg_time = sum(times) / len(times)
    return avg_time, 1.0 / avg_time

# 测试 CPU 上的 FP32（通过 ONNX 更标准，但这里用 PyTorch 模拟）
def test_fp32_on_cpu(images):
    print("🐢 测试 FP32 模型 (CPU)...")
    model = attempt_load(WEIGHTS, device="cpu")
    model.eval()

    # 预热
    for _ in range(NUM_WARMUP):
        img = images[0].unsqueeze(0).float() / 255.0
        _ = model(img)

    # 正式测试
    times = []
    with torch.no_grad():
        for img_cpu in images:
            img = img_cpu.unsqueeze(0).float() / 255.0
            start = time.time()
            pred = model(img)
            times.append(time.time() - start)

    avg_time = sum(times) / len(times)
    return avg_time, 1.0 / avg_time

# 主程序
if __name__ == "__main__":
    # 加载和 test_yolov5_speed.py 完全相同的图像
    images = load_test_images(TEST_IMG_DIR, IMG_SIZE, MAX_IMGS)
    print(f"✅ 加载 {len(images)} 张测试图像")

    # 测试 FP32 on CPU
    time_cpu, fps_cpu = test_fp32_on_cpu(images)

    # 测试 FP16 on GPU
    time_gpu, fps_gpu = test_fp16_on_gpu(images)

    # 输出结果
    print("\n" + "="*60)
    print("📊 推理速度对比（相同数据集）")
    print("="*60)
    print(f"{'平台':<12} {'精度':<8} {'平均延迟 (ms)':<15} {'FPS':<10}")
    print("-"*60)
    print(f"{'CPU':<12} {'FP32':<8} {time_cpu*1000:<15.2f} {fps_cpu:<10.2f}")
    print(f"{'GPU':<12} {'FP16':<8} {time_gpu*1000:<15.2f} {fps_gpu:<10.2f}")
    print("="*60)