"""Train the multi-level EfficientNet-B0 experiment."""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from models.multilevel_efficientnet import MultiLevelEfficientNetB0
from src.dataset import training_datasets
from src.evaluate import evaluate_model
from src.utils import get_device, load_config, save_json, seed_everything


def run_one_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    running_loss = correct = total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(
        description="Train multi-level EfficientNet-B0."
    )
    parser.add_argument("--config", default="configs/multilevel.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(config["seed"])
    device = get_device(config["device"])

    train, validation, classes, weights = training_datasets(config)

    loader_options = dict(
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda"
    )

    train_loader = DataLoader(train, shuffle=True, **loader_options)
    val_loader = DataLoader(validation, shuffle=False, **loader_options)

    model = MultiLevelEfficientNetB0(
        num_classes=config["num_classes"],
        pretrained=config["pretrained"],
        frozen_backbone=config["frozen_backbone"]
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config["scheduler_factor"],
        patience=config["scheduler_patience"]
    )

    checkpoint_path = Path(config["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    results = Path(config["results_dir"])
    results.mkdir(parents=True, exist_ok=True)

    save_json(results / "config.json", config)
    save_json(results / "class_names.json", classes)

    samples = train.dataset.samples
    save_json(results / "split.json", {
        name: [
            str(Path(samples[int(i)][0]).relative_to(
                Path(config["data_dir"]) / "train"
            ))
            for i in subset.indices
        ]
        for name, subset in [
            ("train", train),
            ("validation", validation)
        ]
    })

    best_loss = float("inf")
    stale_epochs = 0

    with (results / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:

        writer = csv.writer(handle)
        writer.writerow([
            "epoch", "train_loss", "val_loss",
            "train_accuracy", "val_accuracy", "learning_rate"
        ])

        for epoch in range(1, config["epochs"] + 1):
            learning_rate = optimizer.param_groups[0]["lr"]

            train_loss, train_acc = run_one_epoch(
                model, train_loader, criterion, device, optimizer
            )
            val_loss, val_acc = run_one_epoch(
                model, val_loader, criterion, device
            )

            if not torch.isfinite(
                torch.tensor([train_loss, val_loss])
            ).all():
                raise RuntimeError("Non-finite loss; training stopped.")

            scheduler.step(val_loss)

            writer.writerow([
                epoch, train_loss, val_loss,
                train_acc, val_acc, learning_rate
            ])
            handle.flush()

            print(
                f"Epoch {epoch}/{config['epochs']}: "
                f"train loss {train_loss:.4f}, "
                f"val loss {val_loss:.4f}, "
                f"val accuracy {val_acc:.2%}"
            )

            if val_loss < best_loss:
                best_loss = val_loss
                stale_epochs = 0

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "class_names": classes,
                    "config": config,
                    "epoch": epoch,
                    "val_loss": val_loss
                }, checkpoint_path)
            else:
                stale_epochs += 1

            if stale_epochs >= config["early_stopping_patience"]:
                print("Early stopping triggered.")
                break

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = evaluate_model(
        model, val_loader, device,
        classes, results, "validation"
    )

    print(
        f"Best epoch: {checkpoint['epoch']}; "
        f"validation macro F1: {metrics['macro_f1']:.4f}"
    )
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
