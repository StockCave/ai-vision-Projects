import os
import time
import torch
import cv2
from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes, Profile
from utils.torch_utils import select_device
from utils.augmentations import letterbox
from tqdm import tqdm
import numpy as np

# ================== 配置区 ==================
WEIGHTS = 'best.pt'             # 模型路径
IMAGE_DIR = 'valid/'      # 测试图片文件夹
IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')
DEVICE = 'cpu'                     # '' 自动选 GPU/CPU；设为 'cpu' 强制 CPU
IMG_SIZE = 640                  # 推理尺寸（与训练时一致）
CONF_THRES = 0.25               # 置信度阈值
IOU_THRES = 0.45                # NMS IOU 阈值
# ==========================================

def main():
    # 设备 & 模型
    device = select_device(DEVICE)
    model = DetectMultiBackend(WEIGHTS, device=device)
    stride, pt = model.stride, model.pt
    model.warmup(imgsz=(1, 3, IMG_SIZE, IMG_SIZE))  # 预热

    # 获取图片列表
    image_paths = [
        os.path.join(IMAGE_DIR, f) for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(IMG_EXTENSIONS)
    ]
    if not image_paths:
        print(f"❌ 在 {IMAGE_DIR} 中未找到图片！")
        return

    print(f"✅ 找到 {len(image_paths)} 张图片，开始推理测试（设备: {device})...")

    total_time = 0.0
    results_list = []

    for img_path in tqdm(image_paths, desc="Inferencing"):
        # 读图
        im0 = cv2.imread(img_path)
        if im0 is None:
            print(f"⚠️ 跳过无效图像: {img_path}")
            continue

        # 预处理：letterbox resize + 归一化 + CHW + batch=1
        im = letterbox(im0, IMG_SIZE, stride=stride)[0]
        im = im.transpose((2, 0, 1))  # HWC to CHW
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im).to(model.device)
        im = im.half() if model.fp16 else im.float()
        im /= 255.0
        if len(im.shape) == 3:
            im = im[None]  # expand for batch dim

        # 推理 + 计时
        start_time = time.time()
        pred = model(im, augment=False, visualize=False)
        pred = non_max_suppression(pred, CONF_THRES, IOU_THRES, None, False, max_det=100)
        elapsed = time.time() - start_time

        total_time += elapsed
        results_list.append((img_path, elapsed))

    # 输出结果
    avg_time = total_time / len(results_list) if results_list else 0
    fps = 1.0 / avg_time if avg_time > 0 else 0

    print("\n" + "="*50)
    print(f"📊 总图片数: {len(results_list)}")
    print(f"⏱️  平均单图推理时间: {avg_time * 1000:.2f} ms")
    print(f"🚀 平均 FPS (仅模型推理): {fps:.2f}")
    print("="*50)

    # 保存详细耗时
    with open("yolov5_inference_times.txt", "w") as f:
        for path, t in results_list:
            f.write(f"{os.path.basename(path)}\t{t*1000:.2f} ms\n")
    print("💾 耗时详情已保存至 yolov5_inference_times.txt")

if __name__ == "__main__":
    main()