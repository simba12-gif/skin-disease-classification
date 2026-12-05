# Hybrid MSCA-CNN

A modular baseline for the pacificrm Kaggle Skin Disease Dataset (reported 15,444 images, 22 classes).

The supplied `notebooks/notebook728cf66b54.ipynb` explicitly labels cell 5 as a **reconstruction**: the deleted original architecture was unavailable. These files reuse that reconstruction, not a verified original baseline. Supply the original notebook/code if exact historical reproduction is required. The existing notebook is unchanged.

## Architecture

Pretrained EfficientNet-B0 features (1280 channels) ? parallel 1?1, 3?3 and 5?5 convolutions (85/85/86 channels) ? concatenation and 1?1 fusion ? channel attention ? residual refinement with channel attention ? global average pooling ? Linear(256,128), ReLU, Dropout(0.4), Linear(128,22).

`models/` contains the notebook's architecture and attention modules. `src/` contains preprocessing, augmentation, data loading, training and evaluation. `configs/baseline.yaml` controls training. `experiments/experiment_log.csv` is a manual tracking template; `results/` and `checkpoints/` hold generated outputs.

## Setup and data

Use the existing `.venv`; required packages are already installed: torch, torchvision, numpy, scikit-learn, PyYAML and Pillow. No installation or dataset download is performed by this project.

Manually place the dataset under the following structure, or edit `data_dir` in `configs/baseline.yaml` to the folder containing `train` and `test`:

```text
data/SkinDisease/SkinDisease/
  train/<class_name>/<image files>
  test/<class_name>/<image files>
```

Class labels come from ImageFolder's sorted folder names, are checked against 22 classes, and are saved with the checkpoint. A stratified 15% validation split is drawn exclusively from `train`, with seed 42; class weights use only the remaining training samples. The official test set is used only by the separate evaluation command, with its class mapping checked against the checkpoint.

## Run from the project root

```powershell
.\.venv\Scripts\python.exe -m src.train --config configs/baseline.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/baseline.yaml
```

Training uses 224?224 inputs, batch size 32, weighted cross-entropy, AdamW (learning rate 0.001, weight decay 0.0001), and ReduceLROnPlateau (factor 0.5, patience 3). The notebook reconstruction supplies the 25-epoch limit and early-stopping patience 7; these are not verified historical settings. Augmentation matches notebook cell 2.

Backbone parameters are frozen. For fidelity to the notebook's actual epoch loop, backbone BatchNorm statistics still update and its train-mode stochastic layers remain active during training. The notebook's earlier `backbone.eval()` call was overridden by `model.train()` inside that loop; this behavior is preserved explicitly.

The first training invocation may download torchvision's pretrained EfficientNet weights if they are not already cached; it never downloads the dataset. For offline training, cache those weights first. Evaluation restores the complete checkpoint without downloading weights.

The lowest-validation-loss model is saved to `checkpoints/best_hybrid_msca_efficientnet.pth`, with class labels, configuration and best epoch. Training saves history, split membership, configuration and best-checkpoint validation metrics. Separate evaluation saves official test accuracy, macro precision/recall, macro and weighted F1, per-class report, and a labeled confusion-matrix CSV (rows=true, columns=predicted). Accuracy and F1 values are fractions in [0,1]. Epoch loss reporting preserves the notebook's sample-weighted mean of batch losses.

Each run overwrites the configured checkpoint/results paths; change these paths to retain separate runs and record them in the experiment log. Dataset files, checkpoints, virtual environments and generated results are gitignored. No training or official test evaluation has been run during setup.
