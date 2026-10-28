from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.datasets import OxfordIIITPet
from torchvision.models import ResNet18_Weights, resnet18


SEED = 84
EPOCHS = 5
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = Path("data/raw/oxford-pet")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PetImages(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform: T.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, target = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), target


def main() -> None:
    seed_everything(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    trainval = OxfordIIITPet(
        root=DATA_ROOT, split="trainval", target_types="category", download=True
    )
    all_paths = [Path(path) for path in trainval._images]
    all_targets = np.asarray(trainval._labels, dtype=np.int64)
    class_names = trainval.classes
    counts = np.bincount(all_targets, minlength=len(class_names))
    selected = np.flatnonzero(counts >= 90)[:4]
    if len(selected) != 4:
        raise ValueError(f"Dataset harus punya 4 kelas dengan >=90 citra; counts={counts.tolist()}")

    names = [class_names[index] for index in selected]
    remap = {int(original): new for new, original in enumerate(selected)}
    samples = [
        (path, remap[int(target)])
        for path, target in zip(all_paths, all_targets)
        if int(target) in remap
    ]
    targets = np.asarray([target for _, target in samples], dtype=np.int64)
    indices = np.arange(len(samples))
    train_indices, remainder = train_test_split(
        indices, train_size=0.70, stratify=targets, random_state=SEED
    )
    val_indices, test_indices = train_test_split(
        remainder, train_size=0.50, stratify=targets[remainder], random_state=SEED
    )

    weights = ResNet18_Weights.IMAGENET1K_V1
    tf_eval = weights.transforms()
    mean, std = tf_eval.mean, tf_eval.std
    side = tf_eval.crop_size[0]
    mild = T.Compose(
        [
            T.RandomResizedCrop(side, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    aggressive = T.Compose(
        [
            T.RandomResizedCrop(side, scale=(0.3, 1.0)),
            T.RandomRotation(degrees=45),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    print(
        {
            "dataset": "Oxford-IIIT Pet",
            "classes": names,
            "class_counts": counts[selected].tolist(),
            "split_sizes": {
                "train": len(train_indices),
                "validation": len(val_indices),
                "test": len(test_indices),
            },
            "seed": SEED,
            "device": str(DEVICE),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
        }
    )

    base = resnet18(weights=weights)
    base.fc = nn.Linear(base.fc.in_features, len(selected))
    initial_state = copy.deepcopy(base.state_dict())

    def evaluate(model: nn.Module, dataset: Dataset) -> tuple[float, float]:
        model.eval()
        criterion = nn.CrossEntropyLoss(reduction="sum")
        total_loss = 0.0
        correct = 0
        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                logits = model(images)
                total_loss += criterion(logits, labels).item()
                correct += (logits.argmax(dim=1) == labels).sum().item()
        return total_loss / len(dataset), correct / len(dataset)

    for label, train_transform in [("ringan", mild), ("agresif", aggressive)]:
        seed_everything(SEED)
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(selected))
        model.load_state_dict(initial_state)
        model.to(DEVICE)
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
        model.eval()
        model.fc.train()

        optimizer = torch.optim.Adam(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=1e-3,
        )
        criterion = nn.CrossEntropyLoss()
        train_dataset = PetImages([samples[i] for i in train_indices], train_transform)
        val_dataset = PetImages([samples[i] for i in val_indices], tf_eval)
        generator = torch.Generator().manual_seed(SEED)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        history: list[tuple[float, float]] = []
        started = time.perf_counter()
        for epoch in range(1, EPOCHS + 1):
            model.eval()
            model.fc.train()
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                criterion(model(images), labels).backward()
                optimizer.step()
            val_loss, val_acc = evaluate(model, val_dataset)
            history.append((val_loss, val_acc))
            print(
                f"{label} epoch {epoch}: val_loss={val_loss:.4f}, "
                f"val_acc={val_acc:.4f}"
            )
        print(
            {
                "run": label,
                "final_val_loss": history[-1][0],
                "final_val_acc": history[-1][1],
                "best_val_acc": max(acc for _, acc in history),
                "elapsed_seconds": round(time.perf_counter() - started, 1),
                "history": history,
            }
        )


if __name__ == "__main__":
    main()
