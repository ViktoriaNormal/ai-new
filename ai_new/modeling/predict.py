from pathlib import Path
import json
from typing import Optional, Union, List, Dict, Any
import torch
import onnxruntime as ort
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from loguru import logger

from ai_new.modeling.train import TrainingConfig


class ONNXImageClassifier:
    """Класс для работы с ONNX моделью классификации изображений."""

    def __init__(self, onnx_path: Path, class_names: Optional[List[str]] = None):
        self.onnx_path = Path(onnx_path) if not isinstance(onnx_path, Path) else onnx_path

        # Если class_names не переданы, пытаемся загрузить из метаданных
        if class_names is None:
            metadata_path = self.onnx_path.with_suffix('.json')
            if metadata_path.exists():
                try:
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    class_names_dict = metadata.get("class_names", {})
                    if isinstance(class_names_dict, dict):
                        class_names = [
                            class_names_dict.get("class_0", "Курица"),
                            class_names_dict.get("class_1", "Свинья"),
                            class_names_dict.get("class_2", "Ленивец")
                        ]
                    else:
                        class_names = class_names_dict if isinstance(class_names_dict, list) else ["Курица", "Свинья",
                                                                                                   "Ленивец"]
                except:
                    class_names = ["Курица", "Свинья", "Ленивец"]

            else:
                class_names = ["Курица", "Свинья", "Ленивец"]

        self.class_names = class_names

        # Создаем ONNX Runtime session
        self.session = ort.InferenceSession(str(onnx_path))

        # Получаем информацию о входе
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.input_type = self.session.get_inputs()[0].type

        logger.info(f"ONNX model loaded from {onnx_path}")
        logger.info(f"Input name: {self.input_name}")
        logger.info(f"Input shape: {self.input_shape}")
        logger.info(f"Input type: {self.input_type}")

    def preprocess_image(self, image: Union[str, Path, Image.Image], image_size: int = TrainingConfig.image_size) -> np.ndarray:
        """Предобрабатывает изображение для инференса."""
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be a path or PIL Image")

        # Трансформации
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Применяем трансформации
        tensor = transform(image)

        # Добавляем batch dimension
        tensor = tensor.unsqueeze(0)

        # Конвертируем в numpy
        return tensor.numpy()

    def predict(self, image: Union[str, Path, Image.Image], return_probabilities: bool = False) -> Dict[str, Any]:
        """Предсказывает класс изображения."""
        # Предобрабатываем изображение
        input_data = self.preprocess_image(image)

        # Выполняем инференс
        outputs = self.session.run(None, {self.input_name: input_data})
        logits = outputs[0]

        # Применяем softmax для получения вероятностей
        probabilities = torch.softmax(torch.tensor(logits), dim=1).numpy()[0]

        # Получаем предсказанный класс
        predicted_class_idx = np.argmax(probabilities)
        predicted_class = self.class_names[predicted_class_idx]
        confidence = probabilities[predicted_class_idx]

        result = {
            "predicted_class": predicted_class,
            "predicted_class_idx": int(predicted_class_idx),
            "confidence": float(confidence)
        }

        if return_probabilities:
            result["probabilities"] = {
                class_name: float(prob) for class_name, prob in zip(self.class_names, probabilities)
            }

        return result


