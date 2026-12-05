"""Metrics for validation and explicit, separate official test evaluation."""

import argparse
import csv
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from models.hybrid_msca_cnn import HybridMSCAEfficientNet
from src.dataset import test_dataset
from src.utils import get_device, load_config, save_json


@torch.inference_mode()
def evaluate_model(model, loader, device, class_names, output_dir, split):
    model.eval()
    truth, predictions = [], []
    for images, labels in loader:
        outputs = model(images.to(device, non_blocking=True))
        predictions.extend(outputs.argmax(dim=1).cpu().tolist())
        truth.extend(labels.tolist())
    indices = list(range(len(class_names)))
    report = classification_report(truth, predictions, labels=indices,
                                   target_names=class_names, output_dict=True, zero_division=0)
    metrics = {
        'accuracy': accuracy_score(truth, predictions),
        'macro_precision': report['macro avg']['precision'],
        'macro_recall': report['macro avg']['recall'],
        'macro_f1': report['macro avg']['f1-score'],
        'weighted_f1': report['weighted avg']['f1-score'],
        'num_images': len(truth),
    }
    output_dir = Path(output_dir)
    save_json(output_dir / f'{split}_metrics.json', metrics)
    save_json(output_dir / f'{split}_classification_report.json', report)
    matrix = confusion_matrix(truth, predictions, labels=indices)
    with (output_dir / f'{split}_confusion_matrix.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['true / predicted', *class_names])
        for name, row in zip(class_names, matrix):
            writer.writerow([name, *row.tolist()])
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/baseline.yaml')
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(config['device'])
    checkpoint = torch.load(config['checkpoint_path'], map_location=device, weights_only=True)
    saved_config = checkpoint['config']
    classes = checkpoint['class_names']
    # Use the trained model's preprocessing and architecture, even if YAML changed.
    test_config = {**config, 'image_size': saved_config['image_size']}
    dataset = test_dataset(test_config, classes)
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=False,
                        num_workers=config['num_workers'], pin_memory=device.type == 'cuda')
    model = HybridMSCAEfficientNet(saved_config['num_classes'], pretrained=False,
                                  frozen_backbone=saved_config['frozen_backbone']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics = evaluate_model(model, loader, device, classes, config['results_dir'], 'test')
    for name, value in metrics.items():
        print(f'{name}: {value}')


if __name__ == '__main__':
    main()
