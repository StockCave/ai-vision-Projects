# infer_fp16.py (基于 yolov5 detect API)
import time, os
from pathlib import Path
from models.common import DetectMultiBackend  # yolov5 repo internal
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes, xyxy2xywh
import cv2, torch
import numpy as np

weights = "runs/train/pcb_yolov5_run4/weights/best.pt"
device = "cuda:0"
source = "../datasets/pcb/valid/images"
img_size = 640
conf_thres = 0.2
iou_thres = 0.45

# init
device = torch.device(device)
model = DetectMultiBackend(weights, device=device, dnn=False)
model.model.half()  # 转 FP16
stride, pt = model.stride, model.pt
# list images
img_paths = list(Path(source).rglob("*.*"))
times = []
for p in img_paths[:100]:  # 测前 N 张
    img0 = cv2.imread(str(p))
    img = letterbox(img0, img_size, stride=stride, auto=True)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, to 3xHxW
    img = np.ascontiguousarray(img)
    im = torch.from_numpy(img).to(device)
    im = im.half() / 255.0  # FP16 tensor
    if im.ndim == 3:
        im = im.unsqueeze(0)
    t0 = time.time()
    pred = model(im, augment=False, visualize=False)
    t1 = time.time()
    times.append(t1 - t0)
print("avg latency (ms):", np.mean(times)*1000)
