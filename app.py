"""
Gradio приложение для классификации изображений с помощью ONNX модели.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import gradio as gr
from PIL import Image
from loguru import logger

# Добавляем путь к модулям проекта
sys.path.append(str(Path(__file__).parent))

from ai_new.config import MODELS_DIR
from ai_new.modeling.predict import ONNXImageClassifier


class GradioImageClassifier:
    """Класс для работы с ONNX моделью в Gradio приложении."""

    def __init__(self, onnx_path: Path):
        self.onnx_path = onnx_path
        self.classifier = None
        self.class_names = ["Курица", "Свинья", "Ленивец"]

        # Загружаем метаданные если есть
        metadata_path = onnx_path.with_suffix('.json')
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            self.class_names = [
                metadata.get("class_names", {}).get("class_0", "Курица"),
                metadata.get("class_names", {}).get("class_1", "Свинья"),
                metadata.get("class_names", {}).get("class_2", "Ленивец")
            ]

        self._load_model()

    def _load_model(self):
        """Загружает ONNX модель."""
        try:
            self.classifier = ONNXImageClassifier(self.onnx_path, self.class_names)
            logger.info(f"Model loaded successfully from {self.onnx_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.classifier = None

    def predict(self, image: Image.Image) -> Tuple[Dict[str, float], str]:
        """
        Предсказывает класс изображения.
        
        Args:
            image: PIL изображение
        
        Returns:
            Tuple[Dict[str, float], str]: Словарь с вероятностями и строка с результатом
        """
        if self.classifier is None:
            return {}, "❌ Модель не загружена"

        if image is None:
            return {}, "❌ Изображение не загружено"

        try:
            # Делаем предсказание
            result = self.classifier.predict(image, return_probabilities=True)

            # Подготавливаем результат для Gradio
            probabilities = result.get("probabilities", {})
            predicted_class = result.get("predicted_class", "Неизвестно")
            confidence = result.get("confidence", 0.0)

            # Создаем словарь для отображения вероятностей
            prob_dict = {}
            for class_name, prob in probabilities.items():
                # Используем читаемые названия классов
                if class_name == "class_0":
                    readable_name = "Курица"
                elif class_name == "class_1":
                    readable_name = "Свинья"
                elif class_name == "class_2":
                    readable_name = "Ленивец"
                else:
                    readable_name = f"❓ {class_name}"

                prob_dict[readable_name] = float(prob)

            # Создаем текстовый результат
            if predicted_class == "class_0":
                emoji = ""
                readable_predicted = "Курица"
            elif predicted_class == "class_1":
                emoji = ""
                readable_predicted = "Свинья"
            elif predicted_class == "class_2":
                readable_predicted = "Ленивец"
            else:
                emoji = "❓"
                readable_predicted = predicted_class

            result_text = f"{emoji} **{readable_predicted}** (уверенность: {confidence:.2%})"

            return prob_dict, result_text

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {}, f"❌ Ошибка предсказания: {str(e)}"


def create_gradio_interface(onnx_path: Path) -> gr.Interface:
    """
    Создает Gradio интерфейс для классификации изображений.
    
    Args:
        onnx_path: Путь к ONNX модели
    
    Returns:
        gr.Interface: Gradio интерфейс
    """
    # Создаем классификатор
    classifier = GradioImageClassifier(onnx_path)

    def predict_and_show(image):
        """Функция для обработки изображения в Gradio."""
        if image is None:
            return {}, "❌ Пожалуйста, загрузите изображение"

        # Конвертируем в PIL если нужно
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image).convert('RGB')

        return classifier.predict(image)

    # Создаем интерфейс
    interface = gr.Interface(
        fn=predict_and_show,
        inputs=[
            gr.Image(
                type="pil",
                label="📸 Загрузите изображение для классификации",
                height=300
            )
        ],
        outputs=[
            gr.Label(
                label="📊 Вероятности классов",
                num_top_classes=3
            ),
            gr.Textbox(
                label="🎯 Результат предсказания",
                lines=2
            )
        ],
        title="🤖 Классификатор изображений животных",
        description="""
        ### Загрузите изображение животного для классификации!
        
        **Поддерживаемые классы:**
        - **Курица**
        - **Свинья**
        - **Ленивец**
        
        **Инструкция:**
        1. Загрузите изображение (JPG, PNG)
        2. Дождитесь результата классификации
        3. Посмотрите на вероятности и финальный результат
        """,
        article="""
        ### 📝 О модели
        
        Эта модель обучена с использованием **Transfer Learning** на базе предобученных моделей из библиотеки `timm`.
        
        **Технические детали:**
        - Архитектура: ResNet18 или EfficientNet-B0
        - Предобработка: Resize(224x224), Normalization
        - Формат модели: ONNX для быстрого инференса на CPU
        
        **Точность модели:** ~90%+ на валидационном наборе
        """,
        examples=[
            # Можно добавить примеры изображений если они есть
        ],
        cache_examples=True,
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            font-family: 'Arial', sans-serif;
        }
        .gr-button-primary {
            background: linear-gradient(90deg, #4CAF50, #45a049);
            border: none;
        }
        """
    )

    return interface


def find_best_model() -> Optional[Path]:
    """
    Ищет лучшую обученную модель в ONNX формате.
    
    Returns:
        Optional[Path]: Путь к ONNX модели или None если не найдена
    """
    models_dir = MODELS_DIR

    # Ищем файл с информацией о лучшей модели
    best_model_info_path = models_dir / "best_model_info.json"
    if best_model_info_path.exists():
        try:
            with open(best_model_info_path, 'r') as f:
                info = json.load(f)

            model_name = info.get("config", {}).get("model_name", "resnet18")
            onnx_path = models_dir / f"{model_name}.onnx"

            if onnx_path.exists():
                logger.info(f"Found best model: {onnx_path}")
                return onnx_path
        except Exception as e:
            logger.warning(f"Failed to load best model info: {e}")

    # Ищем любую ONNX модель
    onnx_files = list(models_dir.glob("*.onnx"))
    if onnx_files:
        onnx_path = onnx_files[0]
        logger.info(f"Found ONNX model: {onnx_path}")
        return onnx_path

    # Если ONNX моделей нет, создаем демо модель
    logger.warning("No ONNX models found. Creating demo model...")
    return None


def create_demo_model() -> Path:
    """
    Создает демо ONNX модель для тестирования интерфейса.
    
    Returns:
        Path: Путь к созданной демо модели
    """
    import torch
    import torch.nn as nn

    # Простая демо модель
    class DemoModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.AdaptiveAvgPool2d((7, 7)),
                nn.Flatten(),
                nn.Linear(7 * 7 * 3, 64),
                nn.ReLU(),
                nn.Linear(64, 3)
            )

        def forward(self, x):
            return self.features(x)

    # Создаем и экспортируем демо модель
    model = DemoModel()
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)
    onnx_path = MODELS_DIR / "demo_model.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output']
    )

    # Создаем метаданные
    metadata = {
        "model_config": {"model_name": "demo", "num_classes": 3},
        "class_names": {"class_0": "Курица", "class_1": "Свинья", "class_2": "Ленивец"}
    }

    with open(onnx_path.with_suffix('.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Created demo model: {onnx_path}")
    return onnx_path


def main():
    """Основная функция для запуска Gradio приложения."""
    logger.info("Starting Gradio application...")

    # Создаем директории если их нет
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Ищем модель
    onnx_path = find_best_model()

    if onnx_path is None:
        logger.warning("No trained model found. Please train a model first or use demo mode.")
        onnx_path = create_demo_model()

    # Создаем интерфейс
    interface = create_gradio_interface(onnx_path)

    # Запускаем приложение
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True,
        show_error=True
    )


if __name__ == "__main__":
    main()
