#!/usr/bin/env python3
"""
Sanity-check скрипт для проверки работы Triton Inference Server.
Предполагается, что Triton запущен с model_repository.
"""

import tritonclient.http as httpclient
import numpy as np
from PIL import Image
import requests
import sys
import time


def test_triton_connection(url="localhost:8000"):
    """Проверка подключения к Triton серверу."""
    try:
        client = httpclient.InferenceServerClient(url=url, verbose=False)
        if not client.is_server_live():
            print("ERROR: Triton сервер не отвечает")
            return False
        print("✓ Triton сервер работает")
        
        if not client.is_server_ready():
            print("ERROR: Triton сервер не готов")
            return False
        print("✓ Triton сервер готов")
        
        return True
    except Exception as e:
        print(f"ERROR: Не удалось подключиться к Triton: {e}")
        return False


def test_model_loading(url="localhost:8000", model_name="ensemble"):
    """Проверка загрузки модели."""
    try:
        client = httpclient.InferenceServerClient(url=url, verbose=False)
        
        # Проверка, что модель загружена
        if not client.is_model_ready(model_name):
            print(f"ERROR: Модель '{model_name}' не загружена")
            return False
        print(f"✓ Модель '{model_name}' загружена")
        
        # Получение метаданных модели
        metadata = client.get_model_metadata(model_name)
        print(f"✓ Метаданные модели получены")
        print(f"  Платформа: {metadata.platform}")
        print(f"  Входы: {[input.name for input in metadata.inputs]}")
        print(f"  Выходы: {[output.name for output in metadata.outputs]}")
        
        return True
    except Exception as e:
        print(f"ERROR: Не удалось проверить модель: {e}")
        return False


def prepare_test_image():
    """Подготовка тестового изображения."""
    try:
        # Загрузка тестового изображения
        url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        img = Image.open(requests.get(url, stream=True).raw)
        
        # Преобразование в numpy array и нормализация как в препроцессинге
        img = img.resize((224, 224))
        img_array = np.array(img).astype(np.float32)
        
        # Транспонирование из HWC в CHW
        img_array = img_array.transpose(2, 0, 1)
        
        # Нормализация (примерная, как в ViT препроцессинге)
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        img_array = (img_array / 255.0 - mean) / std
        
        return img_array
    except Exception as e:
        print(f"ERROR: Не удалось подготовить изображение: {e}")
        return None


def test_inference(url="localhost:8000", model_name="ensemble"):
    """Тестирование инференса через ансамбль."""
    try:
        client = httpclient.InferenceServerClient(url=url, verbose=False)
        
        # Подготовка тестового изображения
        print("\nПодготовка тестового изображения...")
        image_data = prepare_test_image()
        if image_data is None:
            return False
        
        # Создание тензора для Triton
        inputs = []
        inputs.append(httpclient.InferInput(
            "RAW_IMAGE", [1, 3, 224, 224], "FP32"
        ))
        inputs[0].set_data_from_numpy(image_data.reshape(1, 3, 224, 224))
        
        # Создание выходов
        outputs = []
        outputs.append(httpclient.InferRequestedOutput("PROJECTED_OUTPUT"))
        
        print("Отправка запроса на инференс...")
        start_time = time.time()
        
        # Выполнение инференса
        result = client.infer(
            model_name=model_name,
            inputs=inputs,
            outputs=outputs
        )
        
        inference_time = time.time() - start_time
        
        # Получение результатов
        output_data = result.as_numpy("PROJECTED_OUTPUT")
        
        print(f"✓ Инференс выполнен успешно за {inference_time:.3f} секунд")
        print(f"  Размер выхода: {output_data.shape}")
        print(f"  Первые 5 значений: {output_data[0, :5]}")
        print(f"  Минимум: {output_data.min():.4f}, Максимум: {output_data.max():.4f}")
        print(f"  Среднее: {output_data.mean():.4f}, STD: {output_data.std():.4f}")
        
        return True
    except Exception as e:
        print(f"ERROR: Инференс не удался: {e}")
        return False


def test_individual_models(url="localhost:8000"):
    """Тестирование отдельных моделей (препроцессинг и ONNX)."""
    try:
        client = httpclient.InferenceServerClient(url=url, verbose=False)
        
        models_to_test = ["preprocessing", "vit_onnx"]
        for model in models_to_test:
            if client.is_model_ready(model):
                print(f"✓ Модель '{model}' доступна")
            else:
                print(f"✗ Модель '{model}' не доступна")
                
        return True
    except Exception as e:
        print(f"ERROR: Не удалось проверить отдельные модели: {e}")
        return False


def main():
    """Основная функция sanity-check."""
    print("=" * 60)
    print("Sanity-check для Triton Inference Server")
    print("=" * 60)
    
    # URL Triton сервера
    triton_url = "localhost:8000"
    if len(sys.argv) > 1:
        triton_url = sys.argv[1]
    
    print(f"Используемый URL: {triton_url}")
    print()
    
    # Выполнение проверок
    checks = []
    
    print("1. Проверка подключения к серверу...")
    checks.append(test_triton_connection(triton_url))
    
    if checks[-1]:
        print("\n2. Проверка загрузки моделей...")
        checks.append(test_model_loading(triton_url, "ensemble"))
        checks.append(test_individual_models(triton_url))
        
        print("\n3. Тестирование инференса...")
        checks.append(test_inference(triton_url, "ensemble"))
    
    # Итоговый результат
    print("\n" + "=" * 60)
    print("ИТОГИ SANITY-CHECK:")
    
    success_count = sum(checks)
    total_count = len(checks)
    
    if success_count == total_count:
        print("✓ ВСЕ проверки пройдены успешно!")
        print(f"  Успешно: {success_count}/{total_count}")
        return 0
    else:
        print("✗ НЕКОТОРЫЕ проверки не пройдены")
        print(f"  Успешно: {success_count}/{total_count}")
        print("\nРекомендации:")
        print("1. Убедитесь, что Triton сервер запущен:")
        print("   docker run --gpus=all --rm -p8000:8000 -p8001:8001 -p8002:8002 \\")
        print("   -v $(pwd)/model_repository:/models \\")
        print("   nvcr.io/nvidia/tritonserver:25.08-py3 \\")
        print("   tritonserver --model-repository=/models")
        print("\n2. Проверьте логи Triton на наличие ошибок загрузки моделей")
        print("3. Убедитесь, что model_repository имеет правильную структуру")
        return 1


if __name__ == "__main__":
    sys.exit(main())