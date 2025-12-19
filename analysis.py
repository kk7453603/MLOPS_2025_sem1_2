import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification, AutoImageProcessor
import thop
import numpy as np

MODEL_NAME = "google/vit-base-patch16-224"

class WrappedViT(nn.Module):
    def __init__(self, vit_model):
        super().__init__()
        self.vit = vit_model
        hidden_size = vit_model.config.hidden_size
        self.projection = nn.Linear(hidden_size, 32)

    def forward(self, x):
        with torch.no_grad():
            outputs = self.vit(x, output_hidden_states=True)
        last_hidden_state = outputs.hidden_states[-1]
        cls_token = last_hidden_state[:, 0, :]
        projected = self.projection(cls_token)
        return projected

def compute_flops(model, input_shape):
    dummy_input = torch.randn(*input_shape)
    flops, params = thop.profile(model, inputs=(dummy_input,), verbose=False)
    return flops, params

def arithmetic_intensity(flops, memory_access_bytes):
    """Арифметическая интенсивность (FLOP/byte)"""
    if memory_access_bytes == 0:
        return float('inf')
    return flops / memory_access_bytes

def analyze_layer_intensity():
    """Анализ арифметической интенсивности для основных слоев ViT"""
    # Примерные формулы для FLOPs и памяти для разных операций
    # Для линейного слоя: FLOPs = 2 * in_features * out_features * batch_size
    # Память: чтение весов (in_features * out_features) + чтение входов (batch_size * in_features) + запись выходов (batch_size * out_features)
    # Для attention: FLOPs ~ 2 * seq_len * d_model * (d_model + seq_len) * batch_size (упрощенно)
    # Мы будем использовать приближенные значения для ViT-base:
    hidden_size = 768
    num_heads = 12
    ff_dim = 3072
    seq_len = 197  # (224/16)^2 + 1 CLS token

    batch_sizes = [4, 32, 128, 512]
    results = []

    for bs in batch_sizes:
        # 1. Линейный слой (проекция в attention)
        # QKV проекция: из hidden_size в 3*hidden_size
        flops_qkv = 2 * hidden_size * (3 * hidden_size) * bs
        memory_qkv = hidden_size * (3 * hidden_size) + bs * hidden_size + bs * (3 * hidden_size)
        ai_qkv = arithmetic_intensity(flops_qkv, memory_qkv)

        # 2. Attention вычисление: Q*K^T и умножение на V
        # QK^T: FLOPs = 2 * seq_len * hidden_size * seq_len * bs (но hidden_size/num_heads для каждого head)
        head_dim = hidden_size // num_heads
        flops_qk = 2 * seq_len * head_dim * seq_len * bs * num_heads
        memory_qk = bs * num_heads * seq_len * head_dim * 2  # Q и K
        ai_qk = arithmetic_intensity(flops_qk, memory_qk)

        # 3. FFN layer (два линейных слоя)
        flops_ffn1 = 2 * hidden_size * ff_dim * bs
        memory_ffn1 = hidden_size * ff_dim + bs * hidden_size + bs * ff_dim
        ai_ffn1 = arithmetic_intensity(flops_ffn1, memory_ffn1)

        flops_ffn2 = 2 * ff_dim * hidden_size * bs
        memory_ffn2 = ff_dim * hidden_size + bs * ff_dim + bs * hidden_size
        ai_ffn2 = arithmetic_intensity(flops_ffn2, memory_ffn2)

        results.append({
            'batch_size': bs,
            'QKV_projection_AI': ai_qkv,
            'Attention_QK_AI': ai_qk,
            'FFN_first_AI': ai_ffn1,
            'FFN_second_AI': ai_ffn2,
        })
    return results

def main():
    print("Загрузка модели...")
    model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
    wrapped_model = WrappedViT(model)
    wrapped_model.eval()

    # FLOPs для всей модели для разных размеров батча
    batch_sizes = [4, 32, 128, 512]
    flops_results = []
    for bs in batch_sizes:
        input_shape = (bs, 3, 224, 224)
        flops, params = compute_flops(wrapped_model, input_shape)
        flops_results.append((bs, flops, params))
        print(f"Batch {bs}: FLOPs = {flops:.2e}, Params = {params:.2e}")

    # Анализ интенсивности по слоям
    intensity_results = analyze_layer_intensity()
    print("\nАрифметическая интенсивность (FLOP/byte) для разных слоев:")
    for res in intensity_results:
        print(f"Batch {res['batch_size']}:")
        print(f"  QKV проекция: {res['QKV_projection_AI']:.2f}")
        print(f"  Attention QK: {res['Attention_QK_AI']:.2f}")
        print(f"  FFN первый слой: {res['FFN_first_AI']:.2f}")
        print(f"  FFN второй слой: {res['FFN_second_AI']:.2f}")

    # Характеристики Nvidia A10 (примерные)
    # Источник: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/a10-datasheet.pdf
    a10_memory_bandwidth = 600  # GB/s
    a10_fp32_perf = 31.2  # TFLOPS
    print(f"\nХарактеристики Nvidia A10:")
    print(f"  Пропускная способность памяти: {a10_memory_bandwidth} GB/s")
    print(f"  Производительность FP32: {a10_fp32_perf} TFLOPS")

    # Определение ограничений
    # Обычно, если AI < (Peak FLOPS / Peak Bandwidth), то операция ограничена памятью
    # Иначе ограничена арифметикой.
    roofline_ai = a10_fp32_perf * 1e12 / (a10_memory_bandwidth * 1e9)  # FLOP/byte
    print(f"  Критическая AI (Roofline): {roofline_ai:.2f} FLOP/byte")

    # Оценка для batch=32 (пример)
    sample_ai = intensity_results[1]  # batch=32
    print("\nОценка ограничений для batch=32:")
    for layer_name, ai in sample_ai.items():
        if layer_name == 'batch_size':
            continue
        if ai < roofline_ai:
            print(f"  {layer_name}: ограничен памятью (AI={ai:.2f} < {roofline_ai:.2f})")
        else:
            print(f"  {layer_name}: ограничен арифметикой (AI={ai:.2f} >= {roofline_ai:.2f})")

    # Сохранение результатов для отчета
    with open('analysis_results.txt', 'w') as f:
        f.write("FLOPs analysis:\n")
        for bs, flops, params in flops_results:
            f.write(f"Batch {bs}: FLOPs={flops:.2e}, Params={params:.2e}\n")
        f.write("\nArithmetic Intensity (FLOP/byte):\n")
        for res in intensity_results:
            f.write(f"Batch {res['batch_size']}:\n")
            for key, val in res.items():
                if key != 'batch_size':
                    f.write(f"  {key}: {val:.2f}\n")
        f.write(f"\nNvidia A10 Roofline AI: {roofline_ai:.2f} FLOP/byte\n")

    print("\nРезультаты сохранены в analysis_results.txt")

if __name__ == "__main__":
    main()