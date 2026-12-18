# Plant Leaf Disease Detection (MobileNetV2 Transfer Learning)

## 1. Project Overview
Early detection of crop diseases helps prevent widespread yield loss in agriculture. This project applies **Transfer Learning** and **Two-Stage Fine-Tuning** using Google's pretrained **MobileNetV2** backbone to classify tomato leaf images into three categories: **Healthy**, **Early Blight**, and **Late Blight**.

---

## 2. Dataset
- **Source**: [PlantVillage Dataset on Kaggle (`emmarex/plantdisease`)](https://www.kaggle.com/datasets/emmarex/plantdisease) (subset of 3 tomato classes).
- **Size**: `1,118` RGB leaf images across 3 classes (`381` Healthy, `361` Early Blight, `376` Late Blight).
- **Preprocessing**:
  - Loaded with OpenCV (`cv2`), converted `BGR -> RGB`, resized to `(224, 224)`.
  - Stratified 80/20 train/test split (`894` training images, `224` test images).
  - Normalized pixel values to `[0.0, 1.0]`, then rescaled to `[-1.0, 1.0]` inside the model via `layers.Rescaling(2.0, offset=-1.0)` for MobileNetV2 compatibility.
- **Data Augmentation**: `RandomFlip("horizontal_and_vertical")` and `RandomRotation(0.2)` applied during training.

> **Note**: Large image directories (`plant_leaves/`) and saved model files (`*.keras`) are excluded from Git via `.gitignore`. Cell 1 in [`plant_disease.ipynb`](./plant_disease.ipynb) automatically downloads and prepares the `plant_leaves/` subset via `kagglehub` if it is not present locally.

---

## 3. Technologies Used
- **Python 3.10+**
- **TensorFlow / Keras** — Transfer learning (`MobileNetV2`), augmentation layers, and fine-tuning
- **OpenCV (`cv2`)** — Image loading, color-space conversion, and resizing
- **NumPy** — Image tensor preparation
- **Scikit-learn** — Stratified train/test splitting, classification report, and confusion matrix
- **Matplotlib & Seaborn** — Training curve visualization and confusion matrix heatmaps
- **KaggleHub** — Automated dataset download

---

## 4. Model Architecture
Two-part transfer learning pipeline (`2,261,827` total parameters):

| Stage / Layer | Configuration | Purpose |
| :--- | :--- | :--- |
| Input | `(224, 224, 3)` | RGB tomato leaf image |
| Augmentation | `RandomFlip`, `RandomRotation(0.2)` | Increases invariance to orientation |
| Rescaling | `Rescaling(2.0, offset=-1.0)` | Maps `[0, 1] -> [-1, 1]` |
| Backbone | `MobileNetV2(include_top=False, weights="imagenet")` | Pretrained convolutional feature extractor |
| Pooling | `GlobalAveragePooling2D()` | Aggregates spatial feature maps (`1,280` dims) |
| Regularization | `Dropout(0.2)` | Reduces overfitting |
| Output Head | `Dense(3, activation="softmax")` | 3-class disease probability prediction |

---

## 5. Training Process
- **Stage 1 (Feature Extraction — Epochs 1–5)**:
  - `base_model.trainable = False` (`3,843` trainable parameters).
  - **Optimizer**: `Adam`, **Loss**: `sparse_categorical_crossentropy`, **Epochs**: `5`.
- **Stage 2 (Fine-Tuning — Epochs 6–10)**:
  - Unfreezes `base_model` layers from index `100` onward while keeping all `BatchNormalization` layers frozen.
  - **Optimizer**: `Adam(learning_rate=1e-5)`, **Loss**: `sparse_categorical_crossentropy`, **Epochs**: `5` (`epochs=10, initial_epoch=5`).

---

## 6. Results
Inside [`plant_disease.ipynb`](./plant_disease.ipynb), results include:
- **Final Test Accuracy**: **91.96%** (`Final Test Loss: 0.1784` on 224 stratified test images)
- **Combined Training Curves**: Accuracy and loss across Stage 1 (feature extraction) and Stage 2 (fine-tuning), marked with a fine-tuning transition boundary.
- **Classification Report & Confusion Matrix**: Precision, recall, F1-score, and confusion matrix heatmap across `Healthy`, `Early Blight`, and `Late Blight`.
- **Single-Image Prediction**: Visual verification on a sample test leaf with prediction confidence.

---

## 7. How to Run
```bash
# 1. Navigate to the project folder
cd Plant-Leaf-Disease-Detection

# 2. Install required packages
pip install -r requirements.txt

# 3. Launch Jupyter Notebook
jupyter notebook plant_disease.ipynb
```
Run **Kernel → Restart & Run All**. If `plant_leaves/` is not present locally, Cell 1 will download and prepare the subset from Kaggle using `kagglehub`.
