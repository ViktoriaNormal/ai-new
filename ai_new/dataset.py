from pathlib import Path

from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from loguru import logger
from sklearn.model_selection import train_test_split


class ImageClassificationDataset(Dataset):
    """Dataset для классификации изображений с 3 классами."""

    def __init__(self, data_dir: Path, transform=None, split: str = "train", 
                 val_split: float = 0.2, random_state: int = 42):
        self.data_dir = data_dir
        self.transform = transform
        self.split = split
        self.val_split = val_split
        self.random_state = random_state
        self.classes = ["class_0", "class_1", "class_2"]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        # Человекочитаемые названия классов
        self.class_names = {
            "class_0": "Курица",
            "class_1": "Свинья",
            "class_2": "Ленивец"
        }

        # Собираем все изображения
        self.samples = []
        self._load_samples()

    def _load_samples(self):
        """Загружает пути к изображениям и их метки, делая split на train/val."""
        # Сначала собираем все изображения по классам
        all_samples_by_class = {class_name: [] for class_name in self.classes}
        
        for class_name in self.classes:
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                # Собираем все изображения из разных форматов
                image_extensions = ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]
                for extension in image_extensions:
                    for img_path in class_dir.glob(extension):
                        all_samples_by_class[class_name].append(
                            (img_path, self.class_to_idx[class_name])
                        )
        
        # Делаем split для каждого класса отдельно (stratified split)
        for class_name in self.classes:
            class_samples = all_samples_by_class[class_name]
            if len(class_samples) == 0:
                logger.warning(f"No samples found for class {class_name}")
                continue
                
            if len(class_samples) == 1:
                # Если только один образец, кладем его в train
                if self.split == "train":
                    self.samples.extend(class_samples)
                continue
            
            # Разделяем на train и val
            train_samples, val_samples = train_test_split(
                class_samples,
                test_size=self.val_split,
                random_state=self.random_state,
                shuffle=True
            )
            
            if self.split == "train":
                self.samples.extend(train_samples)
            else:  # val
                self.samples.extend(val_samples)

        logger.info(f"Loaded {len(self.samples)} samples for {self.split} split")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Загружаем изображение
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(image_size: int = 250):
    """Возвращает трансформации для обучения и валидации."""
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform