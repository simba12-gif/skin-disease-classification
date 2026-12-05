"""ImageFolder labels and stratified validation split of official train only."""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from src.augmentation import training_transform
from src.preprocessing import evaluation_transform


def training_datasets(config):
    root = Path(config['data_dir']) / 'train'
    train = ImageFolder(root, transform=training_transform(config['image_size']))
    validation = ImageFolder(root, transform=evaluation_transform(config['image_size']))
    if len(train.classes) != config['num_classes']:
        raise ValueError(f"Expected {config['num_classes']} classes, found {len(train.classes)}")
    targets = np.asarray(train.targets)
    train_indices, val_indices = train_test_split(
        np.arange(len(targets)), test_size=config['validation_fraction'],
        random_state=config['seed'], stratify=targets,
    )
    counts = np.bincount(targets[train_indices], minlength=len(train.classes))
    if np.any(counts == 0):
        raise ValueError('Every class must have training samples.')
    weights = len(train_indices) / (len(train.classes) * counts)
    return (Subset(train, train_indices), Subset(validation, val_indices),
            train.classes, weights)


def test_dataset(config, class_names):
    dataset = ImageFolder(
        Path(config['data_dir']) / 'test',
        transform=evaluation_transform(config['image_size']),
    )
    if dataset.classes != class_names:
        raise ValueError('Official test class mapping differs from the checkpoint.')
    return dataset
