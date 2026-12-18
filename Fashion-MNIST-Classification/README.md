# Fashion-MNIST Classification

## 1. Project Overview
This project builds a multi-class image classification neural network to categorize grayscale clothing images into 10 apparel categories (`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`). It serves as a clean, practical benchmark for image classification with **TensorFlow / Keras**.

---

## 2. Dataset
- **Source**: Built-in `keras.datasets.fashion_mnist` (Zalando Research Fashion-MNIST).
- **Size**: `70,000` grayscale images (`28 × 28` pixels each):
  - **Training set**: `60,000` images (further split 80/20 during training into `48,000` train and `12,000` validation samples).
  - **Test set**: `10,000` images.
- **Classes (10)**: `T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`.
- **Preprocessing**: Pixel intensities are converted to `float32` and normalized from `[0, 255]` to `[0, 1]`.

---

## 3. Technologies Used
- **Python 3.10+**
- **TensorFlow / Keras** — Dataset loading, model building, and training
- **NumPy** — Array normalization and prediction argmax decoding
- **Scikit-learn** — Confusion matrix and per-class classification metrics
- **Matplotlib & Seaborn** — Sample image grids, learning curves, and confusion matrix plots

---

## 4. Model Architecture
A sequential neural network (`101,770` trainable parameters) designed for `28 × 28` grayscale images:

| Layer | Type | Output Shape | Activation | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| Input | `Input` | `(28, 28)` | — | Accepts normalized grayscale image |
| Flatten | `Flatten` | `(784,)` | — | Converts 2D image into 1D vector |
| Hidden | `Dense` | `(128,)` | `relu` | Learns non-linear visual features |
| Regularization | `Dropout` | `(128,)` | — | Drops 20% of units to reduce overfitting |
| Output | `Dense` | `(10,)` | `softmax` | Outputs class probability distribution |

---

## 5. Training Process
- **Optimizer**: `Adam`
- **Loss Function**: `sparse_categorical_crossentropy`
- **Metrics**: `accuracy`
- **Epochs**: `10`
- **Batch Size**: `64`
- **Validation Split**: `0.2`

---

## 6. Results
Inside [`fashion_mnist.ipynb`](./fashion_mnist.ipynb), evaluation includes:
- **Test Accuracy**: **87.51%** (`Test Loss: 0.3514` across 10,000 test images)
- **Training vs. Validation Curves**: Loss and accuracy plotted over 10 epochs.
- **Classification Report & Confusion Matrix**: Detailed precision, recall, F1-score per apparel class, and a 10×10 confusion matrix heatmap (highlighting common confusions such as `Shirt` vs. `T-shirt/top` or `Coat`).
- **Sample Predictions**: Visual grid showing predicted vs. true labels with confidence percentages.

---

## 7. How to Run
```bash
# 1. Navigate to the project folder
cd Fashion-MNIST-Classification

# 2. Install required packages
pip install -r requirements.txt

# 3. Launch Jupyter Notebook
jupyter notebook fashion_mnist.ipynb
```
Run **Kernel → Restart & Run All** inside Jupyter. Fashion-MNIST downloads automatically via Keras on first run (no manual dataset download needed).
