import torch.nn as nn
import timm
from typing import Dict
from loguru import logger


def create_model(
        model_name: str = "resnet18",
        num_classes: int = 3,
        pretrained: bool = True,
        freeze_backbone: bool = True,
) -> nn.Module:
    """
    Создает модель для классификации изображений, используя timm.
    
    Args:
        model_name: Название модели из timm
        num_classes: Количество классов
        pretrained: Использовать предобученные веса
        freeze_backbone: Заморозить backbone модели

    Returns:
        Модель PyTorch
    """
    logger.info(f"Creating model: {model_name}")
    logger.info(f"Num classes: {num_classes}")
    logger.info(f"Pretrained: {pretrained}")
    logger.info(f"Freeze backbone: {freeze_backbone}")

    # Создаем модель
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )

    # Замораживаем backbone если нужно
    if freeze_backbone:
        logger.info("Freezing backbone layers...")
        # Замораживаем все параметры кроме классификатора
        for name, param in model.named_parameters():
            # Не замораживаем последний слой (classifier/head)
            if 'classifier' not in name and 'head' not in name and 'fc' not in name:
                param.requires_grad = False

        # Считаем количество замороженных параметров
        frozen_params = sum(1 for param in model.parameters() if not param.requires_grad)
        total_params = sum(1 for param in model.parameters())
        logger.info(f"Frozen {frozen_params}/{total_params} parameters")

    return model


def get_model_info(model: nn.Module) -> Dict:
    """
    Возвращает информацию о модели.
    
    Args:
        model: Модель PyTorch
    
    Returns:
        Словарь с информацией о модели
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": total_params - trainable_params,
        "trainable_percentage": (trainable_params / total_params) * 100 if total_params > 0 else 0
    }


if __name__ == "__main__":
    # Тестируем создание модели
    logger.info("Testing model creation...")

    # Создаем модель ResNet
    model1 = create_model("resnet18", num_classes=3, pretrained=True, freeze_backbone=True)
    info1 = get_model_info(model1)
    logger.info(f"ResNet18 info: {info1}")

    # Создаем модель EfficientNet
    model2 = create_model("efficientnet_b0", num_classes=3, pretrained=True, freeze_backbone=False)
    info2 = get_model_info(model2)
    logger.info(f"EfficientNet-B0 info: {info2}")

    logger.success("Model creation test completed!")
