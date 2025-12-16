from onnxruntime.quantization import quantize_dynamic, QuantType

def quantize_onnx_model(input_model_path, output_model_path):
    quantize_dynamic(
        model_input=input_model_path,
        model_output=output_model_path,
        weight_type=QuantType.QInt8  # 或 QuantType.QUInt8（根据硬件选择）
    )
    print(f"✅ INT8 量化完成！模型已保存至: {output_model_path}")

if __name__ == "__main__":
    input_model_path = "best.onnx"
    output_model_path = "best_quantized.onnx"
    quantize_onnx_model(input_model_path, output_model_path)