import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification, AutoImageProcessor
import onnxruntime as ort
import numpy as np
from PIL import Image
import requests

# 1. Выбор модели ViT из Hugging Face
MODEL_NAME = "google/vit-base-patch16-224"

class WrappedViT(nn.Module):
    """Обертка для ViT с добавлением проекционного слоя до 32 выходов."""
    def __init__(self, vit_model):
        super().__init__()
        self.vit = vit_model
        # Добавляем линейный слой для проекции выхода модели в (B, 32)
        # Узнаем размерность выхода ViT
        hidden_size = vit_model.config.hidden_size  # 768 для vit-base
        self.projection = nn.Linear(hidden_size, 32)

    def forward(self, IMAGE_INPUT):
        # Вход: тензор изображения (B, C, H, W)
        # Получаем выход ViT (последний скрытый состояние класса [CLS])
        outputs = self.vit(IMAGE_INPUT)
        # Берем пулер-выход (для ViT это обычно hidden states последнего слоя для токена [CLS])
        # В AutoModelForImageClassification выходы: logits, hidden_states, attentions
        # Мы используем logits для классификации, но нам нужно скрытое состояние.
        # Вместо этого можно взять выход последнего скрытого слоя через vit.forward
        # Упростим: используем выход пулера (если есть) или среднее по последовательности.
        # Для ViT из transformers, модель возвращает tuple, где первый элемент - logits.
        # Чтобы получить скрытые состояния, нужно установить output_hidden_states=True.
        # Но в обертке мы просто передаем вход в модель и берем logits, а затем проецируем.
        # Однако условие требует проекцию выхода модели (не logits) в (B,32).
        # Поэтому будем использовать скрытое состояние токена [CLS] из последнего слоя.
        # Для этого изменим forward модели, чтобы возвращать hidden states.
        # Проще: используем vit.vit, чтобы получить энкодер и взять его выход.
        # Но чтобы не усложнять, воспользуемся тем, что у vit есть метод get_intermediate_layers?
        # Нет, в стандартном ViT нет. Поэтому мы изменим подход: 
        # Передадим изображение через vit и возьмем выход последнего скрытого слоя токена [CLS].
        # Для этого установим output_hidden_states=True и возьмем последний hidden_state.
        with torch.no_grad():
            outputs = self.vit(IMAGE_INPUT, output_hidden_states=True)
        # outputs.hidden_states - кортеж из тензоров (слой 0, ..., слой N)
        last_hidden_state = outputs.hidden_states[-1]  # (B, seq_len, hidden_size)
        # Берем токен [CLS] (первый токен)
        cls_token = last_hidden_state[:, 0, :]  # (B, hidden_size)
        # Проекция в 32
        projected = self.projection(cls_token)  # (B, 32)
        return projected


def main():
    print("Загрузка модели и процессора...")
    model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    # Создаем обернутую модель
    wrapped_model = WrappedViT(model)
    wrapped_model.eval()

    # 2. Подготовка синтетических инпутов
    # Динамический батч: используем None для оси батча
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224)

    # 3. Экспорт в ONNX
    onnx_path = "vit_wrapped.onnx"
    print(f"Экспорт модели в ONNX: {onnx_path}")
    torch.onnx.export(
        wrapped_model,
        dummy_input,
        onnx_path,
        input_names=["IMAGE_INPUT"],
        output_names=["PROJECTED_OUTPUT"],
        dynamic_axes={
            "IMAGE_INPUT": {0: "batch_size"},
            "PROJECTED_OUTPUT": {0: "batch_size"}
        },
        opset_version=12,
        do_constant_folding=True,
        export_params=True,
    )
    print("Экспорт завершен.")

    # 4. Проверка с onnxruntime
    print("Загрузка ONNX модели и проверка...")
    ort_session = ort.InferenceSession(onnx_path)

    # Подготовка входных данных для ONNX Runtime
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}

    # Выполнение инференса
    ort_outputs = ort_session.run(None, ort_inputs)
    ort_output = ort_outputs[0]

    # Выполнение инференса оригинальной модели
    with torch.no_grad():
        torch_output = wrapped_model(dummy_input).numpy()

    # Сравнение выходов
    print(f"Выход Torch shape: {torch_output.shape}")
    print(f"Выход ONNX shape: {ort_output.shape}")

    # Вычисление отклонения (MSE)
    mse = np.mean((torch_output - ort_output) ** 2)
    print(f"MSE между Torch и ONNX выходами: {mse}")

    # Также проверим на реальном изображении
    print("\nТест на реальном изображении...")
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = Image.open(requests.get(url, stream=True).raw)
    inputs = processor(image, return_tensors="pt")
    real_input = inputs["pixel_values"]

    # ONNX инференс
    ort_inputs = {ort_session.get_inputs()[0].name: real_input.numpy()}
    ort_output_real = ort_session.run(None, ort_inputs)[0]

    # Torch инференс
    with torch.no_grad():
        torch_output_real = wrapped_model(real_input).numpy()

    mse_real = np.mean((torch_output_real - ort_output_real) ** 2)
    print(f"MSE на реальном изображении: {mse_real}")

    if mse < 1e-6 and mse_real < 1e-6:
        print("Проверка пройдена: отклонение минимально.")
    else:
        print("Внимание: отклонение больше порога.")


if __name__ == "__main__":
    main()