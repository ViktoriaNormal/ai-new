from pathlib import Path
import json
import torch
import onnx
from loguru import logger
from ai_new.modeling.model import create_model
from ai_new.config import MODELS_DIR


def export_to_onnx(
        model_path: Path = MODELS_DIR / "efficientnet_b0_best.pth",
        onnx_path: Path = MODELS_DIR / "efficientnet_b0_best.onnx",
        input_shape: tuple = (1, 3, 250, 250),
        opset_version: int = 11,
        device: str = "cpu"
) -> bool:
    """
    Экспортирует PyTorch модель в ONNX формат.

    Args:
        model_path: Путь к PyTorch модели
        onnx_path: Путь для сохранения ONNX модели
        input_shape: Форма входного тензора
        opset_version: Версия ONNX opset
        device: Устройство для экспорта

    Returns:
        True если экспорт успешен, False иначе
    """
    try:
        logger.info(f"Loading PyTorch model from {model_path}")

        # Загружаем модель
        checkpoint = torch.load(model_path, map_location=device)
        model_config = checkpoint.get('model_config', {})

        # Создаем модель (фильтруем только нужные параметры)
        model_params = {k: v for k, v in model_config.items()
                        if k in ['model_name', 'num_classes', 'pretrained', 'freeze_backbone']}
        model = create_model(**model_params)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        model.to(device)

        logger.info(f"Model loaded successfully")
        logger.info(f"Model config: {model_config}")

        # Создаем dummy input
        dummy_input = torch.randn(input_shape).to(device)

        logger.info(f"Exporting model to ONNX format...")
        logger.info(f"Input shape: {input_shape}")
        logger.info(f"ONNX opset version: {opset_version}")

        # Экспортируем в ONNX
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )

        logger.success(f"Model exported to {onnx_path}")

        # Проверяем ONNX модель
        logger.info("Validating ONNX model...")
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        logger.success("ONNX model validation passed")

        # Сохраняем метаданные
        class_names = checkpoint.get("class_names", {
            "class_0": "Курица",
            "class_1": "Свинья",
            "class_2": "Ленивец"
        })

        metadata = {
            "model_config": model_config,
            "input_shape": input_shape,
            "opset_version": opset_version,
            "class_names": class_names
        }

        metadata_path = onnx_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Metadata saved to {metadata_path}")

        return True

    except Exception as e:
        logger.error(f"Failed to export model to ONNX: {e}")
        return False


if __name__ == "__main__":
    export_to_onnx()
