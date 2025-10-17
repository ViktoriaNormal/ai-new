import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, List
import json

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from loguru import logger

from ai_new.config import RAW_DATA_DIR, MODELS_DIR, FIGURES_DIR
from ai_new.dataset import ImageClassificationDataset, get_transforms
from ai_new.modeling.model import create_model, get_model_info


@dataclass
class TrainingConfig:
    """Конфигурация для обучения модели."""

    # Модель
    model_name: str = "efficientnet_b0"
    num_classes: int = 3
    pretrained: bool = True
    freeze_backbone: bool = True

    # Данные
    data_dir: str = str(RAW_DATA_DIR / "images")
    image_size: int = 224
    batch_size: int = 32
    val_split: float = 0.2  # Процент данных для валидации

    # Обучение
    epochs: int = 5
    learning_rate: float = 0.01
    weight_decay: float = 1e-4
    optimizer: str = "adam"  # adam, sgd, adamw
    scheduler: str = "step"  # step, cosine, none
    step_size: int = 7

    # Сохранение
    save_dir: str = str(MODELS_DIR)

    # Воспроизводимость
    seed: int = 42

    # Логирование
    log_interval: int = 10
    save_plots: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Конвертирует конфигурацию в словарь."""
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TrainingConfig":
        """Создает конфигурацию из словаря."""
        return cls(**config_dict)

    def save(self, path: Path):
        """Сохраняет конфигурацию в JSON файл."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "TrainingConfig":
        """Загружает конфигурацию из JSON файла."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)


def set_seed(seed: int = 42):
    """Устанавливает seed для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    logger.info(f"Set random seed to {seed}")


class Trainer:
    """Класс для обучения модели классификации изображений."""

    def __init__(self, config: TrainingConfig):
        self.config = config

        # Устанавливаем seed
        set_seed(config.seed)

        # История обучения
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "learning_rates": []
        }

        # Лучшая валидационная точность
        self.best_val_acc = 0.0

        # Создаем директории
        Path(config.save_dir).mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    def prepare_data(self) -> tuple:
        """Подготавливает данные для обучения."""
        logger.info("Preparing data...")

        # Получаем трансформации
        train_transform, val_transform = get_transforms(self.config.image_size)

        # Создаем датасеты
        train_dataset = ImageClassificationDataset(
            Path(self.config.data_dir),
            train_transform,
            split="train",
            val_split=self.config.val_split,
            random_state=self.config.seed
        )
        val_dataset = ImageClassificationDataset(
            Path(self.config.data_dir),
            val_transform,
            split="val",
            val_split=self.config.val_split,
            random_state=self.config.seed
        )

        logger.info(f"Train samples: {len(train_dataset)}")
        logger.info(f"Val samples: {len(val_dataset)}")
        logger.info(f"Val split: {self.config.val_split * 100:.1f}%")

        # Создаем DataLoader'ы
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        return train_loader, val_loader

    def create_model(self) -> nn.Module:
        """Создает модель."""
        logger.info("Creating model...")

        model = create_model(
            model_name=self.config.model_name,
            num_classes=self.config.num_classes,
            pretrained=self.config.pretrained,
            freeze_backbone=self.config.freeze_backbone
        )

        # Выводим информацию о модели
        model_info = get_model_info(model)
        logger.info(f"Model info: {model_info}")

        return model

    def create_optimizer_and_scheduler(self, model: nn.Module) -> tuple:
        """Создает оптимизатор и планировщик."""
        # Оптимизатор
        if self.config.optimizer.lower() == "adam":
            optimizer = optim.Adam(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer.lower() == "sgd":
            optimizer = optim.SGD(
                model.parameters(),
                lr=self.config.learning_rate,
                momentum=0.9,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer.lower() == "adamw":
            optimizer = optim.AdamW(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

        # Планировщик
        if self.config.scheduler.lower() == "step":
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=7,
                gamma=0.1
            )
        elif self.config.scheduler.lower() == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.config.epochs
            )
        elif self.config.scheduler.lower() == "none":
            scheduler = None
        else:
            raise ValueError(f"Unknown scheduler: {self.config.scheduler}")

        logger.info(f"Optimizer: {self.config.optimizer}")
        logger.info(f"Scheduler: {self.config.scheduler}")

        return optimizer, scheduler

    def train_epoch(self, model: nn.Module, train_loader: DataLoader,
                    optimizer: optim.Optimizer, criterion: nn.Module) -> tuple:
        """Обучает модель на одной эпохе."""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc="Training")
        for batch_idx, (data, target) in enumerate(pbar):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

            if batch_idx % self.config.log_interval == 0:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100. * correct / total:.2f}%'
                })

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate_epoch(self, model: nn.Module, val_loader: DataLoader,
                       criterion: nn.Module) -> tuple:
        """Валидирует модель на одной эпохе."""
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation")
            for data, target in pbar:
                output = model(data)
                loss = criterion(output, target)

                running_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100. * correct / total:.2f}%'
                })

        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc, all_preds, all_targets

    def save_model(self, model: nn.Module, optimizer: optim.Optimizer,
                   epoch: int, val_acc: float, is_best: bool = False):
        """Сохраняет модель."""
        model_config = {
            "model_name": self.config.model_name,
            "num_classes": self.config.num_classes,
            "pretrained": self.config.pretrained,
            "freeze_backbone": self.config.freeze_backbone
        }

        # Отдельно сохраняем названия классов для ONNX метаданных
        class_names_config = {
            "class_0": "Курица",
            "class_1": "Свинья",
            "class_2": "Ленивец"
        }

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'config': self.config.to_dict(),
            'model_config': model_config,
            'class_names': class_names_config,
            'history': self.history
        }

        # Сохраняем лучшую модель
        if is_best:
            save_path = Path(self.config.save_dir) / f"{self.config.model_name}_best.pth"
            torch.save(checkpoint, save_path)
            logger.info(f"Best model saved to {save_path} (val_acc: {val_acc:.4f})")

    def plot_training_history(self):
        """Строит графики обучения."""
        if not self.config.save_plots:
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Accuracy
        axes[0, 1].plot(self.history['train_acc'], label='Train Acc')
        axes[0, 1].plot(self.history['val_acc'], label='Val Acc')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Learning Rate
        axes[1, 0].plot(self.history['learning_rates'])
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].grid(True)

        # Удаляем пустой subplot
        axes[1, 1].remove()

        plt.tight_layout()

        save_path = FIGURES_DIR / f"{self.config.model_name}_training_history.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training plots saved to {save_path}")
        plt.close()

    def plot_confusion_matrix(self, y_true: List[int], y_pred: List[int]):
        """Строит матрицу ошибок."""
        if not self.config.save_plots:
            return

        cm = confusion_matrix(y_true, y_pred)
        class_names = ["Курица", "Свинья", "Ленивец"]

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {self.config.model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')

        save_path = FIGURES_DIR / f"{self.config.model_name}_confusion_matrix.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
        plt.close()

    def train(self):
        """Основной метод обучения."""
        logger.info("Starting training...")
        logger.info(f"Configuration: {self.config.to_dict()}")

        # Подготавливаем данные
        train_loader, val_loader = self.prepare_data()

        # Создаем модель
        model = self.create_model()

        # Создаем оптимизатор и планировщик
        optimizer, scheduler = self.create_optimizer_and_scheduler(model)

        # Функция потерь
        criterion = nn.CrossEntropyLoss()

        # Обучение
        for epoch in range(self.config.epochs):
            logger.info(f"Epoch {epoch + 1}/{self.config.epochs}")

            # Сохраняем learning rate
            current_lr = optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)
            logger.info(f"Learning rate: {current_lr:.6f}")

            # Обучение
            train_loss, train_acc = self.train_epoch(model, train_loader, optimizer, criterion)

            # Валидация
            val_loss, val_acc, val_preds, val_targets = self.validate_epoch(model, val_loader, criterion)

            # Сохраняем историю
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # Обновляем планировщик
            if scheduler:
                scheduler.step()

            # Логируем результаты
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            # Сохраняем модель
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc

            self.save_model(model, optimizer, epoch, val_acc, is_best)

        # Строим графики
        self.plot_training_history()

        # Матрица ошибок для лучшей модели
        if val_preds and val_targets:
            self.plot_confusion_matrix(val_targets, val_preds)

            # Отчет по классификации
            class_names = ["Курица", "Свинья", "Ленивец"]
            report = classification_report(val_targets, val_preds, target_names=class_names)
            logger.info(f"Classification Report:\n{report}")

        logger.success(f"Training completed! Best validation accuracy: {self.best_val_acc:.4f}")

        return model


def train():
    """
    Обучает модель классификации изображений.
    """
    config = TrainingConfig()

    # Сохраняем конфигурацию
    config_save_path = Path(config.save_dir) / f"{config.model_name}_config.json"
    config.save(config_save_path)
    logger.info(f"Config saved to {config_save_path}")

    # Создаем тренер и запускаем обучение
    trainer = Trainer(config)
    model = trainer.train()

    return model


if __name__ == "__main__":
    train()
