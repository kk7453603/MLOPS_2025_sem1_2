import numpy as np
import triton_python_backend_utils as pb_utils
from PIL import Image
import io

class TritonPythonModel:
    def initialize(self, args):
        self.model_config = args['model_config']
        
    def execute(self, requests):
        responses = []
        
        for request in requests:
            # Получаем входные данные (байты изображения)
            image_bytes = pb_utils.get_input_tensor_by_name(request, "RAW_IMAGE").as_numpy()
            
            processed_images = []
            for img_bytes in image_bytes:
                # Декодируем изображение
                img = Image.open(io.BytesIO(img_bytes.tobytes()))
                # Ресайз до 224x224
                img = img.resize((224, 224))
                # Конвертируем в numpy array и нормализуем
                img_array = np.array(img).astype(np.float32)
                
                # Если изображение в градациях серого, конвертируем в RGB
                if len(img_array.shape) == 2:
                    img_array = np.stack([img_array] * 3, axis=-1)
                elif img_array.shape[2] == 4:  # RGBA
                    img_array = img_array[:, :, :3]
                
                # Нормализация (примерные значения для ViT)
                # В реальности нужно использовать значения из оригинального процессора
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                img_array = (img_array / 255.0 - mean) / std
                
                # Изменяем формат (H, W, C) -> (C, H, W)
                img_array = np.transpose(img_array, (2, 0, 1))
                processed_images.append(img_array)
            
            processed_batch = np.array(processed_images, dtype=np.float32)
            
            # Создаем выходной тензор
            output_tensor = pb_utils.Tensor("IMAGE_INPUT", processed_batch)
            
            responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))
        
        return responses