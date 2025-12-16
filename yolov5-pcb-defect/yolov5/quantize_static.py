from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, calibrate
import onnx
import os
from PIL import Image
import numpy as np

# 创建一个简单的 CalibrationDataReader
class ImageFolderDataReader(CalibrationDataReader):
    def __init__(self, image_dir, input_name, img_size=640):
        self.image_files = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.lower().endswith(('.jpg','.png'))][:100]
        self.input_name = input_name
        self.img_size = img_size
        self.data_iter = iter(self.image_files)

    def get_next(self):
        try:
            img_path = next(self.data_iter)
        except StopIteration:
            return None
        img = Image.open(img_path).convert('RGB').resize((self.img_size, self.img_size))
        arr = np.array(img).astype('float32') / 255.0
        arr = arr.transpose(2,0,1)[None,...].astype('float32')  # 1x3xHxW
        return {self.input_name: arr}

# 准备
onnx_model = "best.onnx"
calib_images = "../datasets/pcb/valid/images"  # 用验证集里的一些图做校准
# 获取输入名
import onnxruntime as ort
sess = ort.InferenceSession(onnx_model, providers=['CPUExecutionProvider'])
input_name = sess.get_inputs()[0].name

data_reader = ImageFolderDataReader(calib_images, input_name, img_size=640)
quantize_static(onnx_model, "best_static_int8.onnx", data_reader, quant_format=QuantType.QOperator, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
print("saved best_static_int8.onnx")
