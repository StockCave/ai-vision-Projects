import cv2
import numpy as np
import os

def create_calib_data(num_imgs=104):
    # 获取项目根目录的绝对路径（假设代码在 yolov5 目录下）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    calibration_dir = os.path.join(script_dir, "calibration")

    # 验证路径是否存在
    if not os.path.exists(calibration_dir):
        raise FileNotFoundError(f"Calibration directory not found: {calibration_dir}")

    calib_imgs = []
    img_list = os.listdir(calibration_dir)
    if len(img_list) < num_imgs:
        raise ValueError(f"Need at least {num_imgs} images in {calibration_dir}, found {len(img_list)}.")

    for img_name in img_list[:num_imgs]:
        img_path = os.path.join(calibration_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Failed to read {img_path}, skipping...")
            continue

        img = cv2.resize(img, (640, 640))
        img = img.transpose(2, 0, 1)  # HWC → CHW
        img = img.astype(np.float32) / 255.0
        calib_imgs.append(img)

    np.save('pcb_calib.npy', np.array(calib_imgs))
    print(f"Calibration data saved to pcb_calib.npy ({len(calib_imgs)} images)")

# 直接调用函数（无需传参）
create_calib_data()