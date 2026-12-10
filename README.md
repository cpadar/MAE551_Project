# Trash vs. Recycling Classification: CNN vs. Transformer
Across ASU, items are improperly disposed in the recycling and trash receptacles. We trained computer vision models to classify a student’s waste for proper sorting. An open source, prelabeled dataset of trash and recyclable items was used to fine-tune a CNN, specifically YOLO, and a vision transformer model, DeiT. 

This project trains image classifiers that sort a single waste item into **recycle** or **trash**, and compares a convolutional network against a vision transformer on the same task:
 
- **YOLO11x-cls** (CNN, 28.4M parameters)
- **DeiT-Small** (Transformer, 21.7M parameters)
 
The models also use a **trash fallback**: an item is only sent to recycling when the model is highly confident it is recyclable. Otherwise it goes to trash, because contaminating the recycling stream is the more costly mistake.
 
---
 
## Classes
 
| Class | Bin |
|---|---|
| cardboard, paper, glass, hard_plastic, metal | Recycle |
| organic (food waste), other_trash (masks, wrappers, plastic film, styrofoam, etc.) | Trash |
 
The fallback rule computes a score `s = log P(recycle classes) − log P(trash classes)` and sends the item to recycling only if `s ≥ t`. The threshold `t` was chosen on the validation set so that at most 2% of trash would be sent to recycling.
 
---
 
## Repository contents
 
| File | Purpose |
|---|---|
| `predict.py` | Classify one image or a folder of images (CPU or GPU) |
| `evaluate.py` | Reproduce the test-set results from the released weights |
| `train.py` | Train either model from ImageNet-pretrained weights |
| `requirements.txt` | Python dependencies |
 
---
 
## Setup
 
Tested with Python 3.11 on Ubuntu with an NVIDIA RTX 5070 Ti laptop GPU.
 
```bash
conda create -n recycle python=3.11 -y
conda activate recycle
 
# PyTorch: pick ONE line
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU (CUDA 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # CPU only (predict.py only)
 
pip install -r requirements.txt
```
 
A GPU is required for `train.py` and `evaluate.py`. `predict.py` runs on CPU.
 
---
 
## Dataset
 
Dataset is public on Kaggle: **[ASU Trash vs Recycling (Curated)](https://www.kaggle.com/datasets/corinneshankles/asu-trash-vs-recycling)**
 
17,677 images in 7 classes, split into train (13,715), validation (1,981), and test (1,981). Validation and test have 283 images per class. Exact and near-duplicate images were removed before splitting.
 
Download it with the Kaggle CLI (log in once with `kaggle auth login`):
 
```bash
kaggle datasets download corinneshankles/asu-trash-vs-recycling -p data --unzip
```
 
This creates `data/processed/` with `train/`, `val/`, `test/`, and `manifest.csv`.
 
---
 
## Trained weights
 
Download from the **[Releases page](sha256:e31a507d1e2a8396ec30fce6ce18bd383cc6e573dfab08044c9934368222b907)** and place them in a `weights/` folder:
 
- `yolo11x-cls_run1.pt`
- `deit-s_run3.pt`
 
---
 
## Usage
 
**Classify an image** (no dataset needed):
 
```bash
python predict.py --weights weights/yolo11x-cls_run1.pt --image path/to/item.jpg
python predict.py --weights weights/deit-s_run3.pt --image path/to/folder/
```
 
Prints the top predicted classes with probabilities and the final bin decision, with and without the fallback.
 
**Reproduce the test results:**
 
```bash
python evaluate.py --weights weights/yolo11x-cls_run1.pt weights/deit-s_run3.pt --data data/processed
```
 
Reports test accuracy, macro F1, per-class recall, recycle vs trash AUROC, and the false recycle and missed recycle rates with and without the fallback.
 
**Retrain:**
 
```bash
python train.py --model yolo11x-cls --seed 0 --data data/processed
python train.py --model deit_small_patch16_224 --seed 0 --data data/processed
```
 
Each run takes roughly 10 to 25 minutes on an RTX 5070 Ti laptop GPU. 
 
---
 
## Data source
 
The dataset was curated from a public datasets. Please credit it if you use it:
 
- **Merged Waste Classification Dataset**: Jahan, Tasneem & Rifha, https://data.mendeley.com/datasets/x863v66fv3/1

 
---
 
## Authors
 
Elizabeth Maziarka and Corinne Shankles

MAE 551 Applied Machine Learning for Mechanical and Aerospace Engineers, Arizona State University, Fall 2026
