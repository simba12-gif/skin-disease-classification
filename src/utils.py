"""Shared configuration, reproducibility and result writing."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path, encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    for key in ('data_dir', 'checkpoint_path', 'results_dir'):
        config[key] = str((PROJECT_ROOT / config[key]).resolve())
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else torch.device(name)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
