# PackEat 🍎 — Packaged Produce Variety Classifier

A deep learning system that identifies **26 fine-grained produce varieties**
(6 species: apple, banana, cabbage, grape, pepper, tomato) from images of
packaged fruits and vegetables, built for an autonomous retail checkout scenario.

Four modern architectures were compared under controlled hyperparameter
sweeps, and the best model of each family was deployed behind a Streamlit app.

## ✨ Features

- **Multi-architecture comparison**: ConvNeXt-Tiny, ViT-B/16, EfficientNet-V2-S, MobileNetV3-Large (all ImageNet-pretrained)
- **Controlled hyperparameter sweeps** (12 experiments total):
  - ConvNeXt → learning rate {1e-4, 5e-5, 1e-5}
  - ViT → dropout {0.0, 0.1, 0.3}
  - EfficientNet-V2 → LR scheduler {CosineAnnealingLR, ReduceLROnPlateau, None}
  - MobileNetV3 → optimizer {SGD, AdamW, RMSprop}
- **Reproducible pipeline**: fixed random seeds, stratified 80/10/10 train/val/test split, ImageNet normalization
- **Streamlit deployment app**: select a backbone, upload a photo, get the predicted variety + confidence, with a session scan history

## 📊 Dataset

- **Source**: Kaggle — *Packed Fruits and Vegetables Recognition Benchmark*
- **Size**: 46,973 images across 26 fine-grained classes (species_variety)
- **Split**: stratified 80% train / 10% validation / 10% test
  (37,578 / 4,697 / 4,698 images)
- **Preprocessing**: resize to 224×224, ImageNet normalization; training-only
  augmentation (random rotation ±15°, horizontal flip, color jitter)

## 🏆 Results (validation accuracy, best configuration per architecture)

| Architecture   | Best Config             | Val Accuracy |
|----------------|-------------------------|--------------|
| ConvNeXt-Tiny  | LR = 5e-5               | **99.66%**   |
| EfficientNet-V2-S | ReduceLROnPlateau    | **99.66%**   |
| ViT-B/16       | Dropout = 0.0           | 99.50%       |
| MobileNetV3-Large | AdamW                | 98.30%       |

Key observations:
- All architectures converged quickly thanks to ImageNet pretraining, reaching
  &gt;98% val accuracy within 3 epochs.
- ConvNeXt and EfficientNet-V2 tied for best; EfficientNet-V2 offers the best
  accuracy/efficiency trade-off for edge deployment.
- MobileNetV3, designed for mobile devices, was most sensitive to optimizer
  choice (SGD struggled at 94.8% vs AdamW 98.3%).

## 🚀 Getting Started

### 1. Training (notebook)
Open `notebooks/training_pipeline.ipynb` in Jupyter/Colab/Kaggle. Update the
`BASE_DIR` and `CSV_PATH` constants to point to your local copy of the dataset,
then run all cells. The sweep trains 12 model variants and saves:

- `all_models_experiments/` — every experimental checkpoint
- `best_models_and_plots/` — best weights per architecture + learning curves

### 2. Running the app
```bash
pip install streamlit torch torchvision pillow

In app/streamlit_app.py, set WEIGHTS_DIR to the folder containing the best
model weights, then:
streamlit run app/streamlit_app.py
```
Upload a produce image, choose a backbone, and click Scan Item & Predict.

🛠️ Tech Stack

Deep learning: PyTorch, torchvision (transfer learning, AMP, schedulers)

Data: pandas, scikit-learn (stratified splits), PIL

App: Streamlit

Visualization: matplotlib, seaborn

🔮 Future Work

Extend to all dataset classes (beyond the 6 selected species)

ONNX/TensorRT export of EfficientNet-V2 for true edge deployment

Add test-set confusion matrix + per-class metrics to the app

Explore test-time augmentation (TTA) for confidence calibration

📄 License & Acknowledgements

Dataset: [Packed Fruits and Vegetables Recognition Benchmark on Kaggle]
(sergeynesteruk). Project developed as part of a university Deep Learning course.
