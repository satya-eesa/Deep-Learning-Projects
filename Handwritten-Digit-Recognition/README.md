# Handwritten Digit Recognition (ANN vs. CNN)

## 1. Project Overview
Handwritten digit recognition is a classic computer vision benchmark that illustrates why **Convolutional Neural Networks (CNNs)** outperform standard **Artificial Neural Networks (ANNs)** on spatial image data. This project trains both a baseline flattened ANN and a 2D CNN on the MNIST dataset and compares their accuracy, training dynamics, and confusion matrices.

---

## 2. Dataset
- **Source**: Built-in `keras.datasets.mnist` (Modified NIST Handwritten Digits).
- **Size**: `70,000` grayscale images (`28 × 28` pixels):
  - **Training set**: `60,000` images (with `10%` validation split during training).
  - **Test set**: `10,000` images.
- **Classes (10)**: Digits `0` through `9`.
- **Preprocessing**:
  - Pixel values normalized from `[0, 255]` to `[0.0, 1.0]`.
  - Flattened to `(784,)` vectors for the ANN; reshaped to `(28, 28, 1)` inside the CNN.

---

## 3. Technologies Used
- **Python 3.10+**
- **TensorFlow / Keras** — ANN and CNN model construction and training
- **NumPy** — Array reshaping and normalization
- **Scikit-learn** — Accuracy, macro F1-score, classification report, and confusion matrix
- **Matplotlib & Seaborn** — Training curves, model comparison chart, and confusion matrix heatmaps

---

## 4. Model Architecture

### Baseline ANN
- `Input(shape=(784,))`
- `Dense(10, activation="sigmoid")`

### Convolutional Neural Network (CNN)
| Layer | Type | Configuration | Activation |
| :--- | :--- | :---: | :---: |
| Input | `Input` | `(28, 28)` | — |
| Channel Reshape | `Reshape` | `(28, 28, 1)` | — |
| Conv Block 1 | `Conv2D` + `MaxPooling2D` | `32` filters `(3×3)`, pool `(2×2)` | `relu` |
| Conv Block 2 | `Conv2D` + `MaxPooling2D` | `64` filters `(3×3)`, pool `(2×2)` | `relu` |
| Flatten | `Flatten` | — | — |
| Dense Hidden | `Dense` | `64` units | `relu` |
| Output | `Dense` | `10` units | `softmax` |

---

## 5. Training Process
- **Optimizer**: `Adam` (both models)
- **Loss Function**: `sparse_categorical_crossentropy` (both models)
- **Metrics**: `accuracy`
- **Epochs**: `5` (ANN) / `10` (CNN)
- **Validation Split**: `0.1`

---

## 6. Results
Inside [`handwritten_cnn.ipynb`](./handwritten_cnn.ipynb), evaluation covers:
- **Baseline ANN**: Test Accuracy **92.51%** (`Test Loss: 0.2684`, Macro F1: **0.9241**)
- **2D CNN**: Test Accuracy **98.97%** (`Test Loss: 0.0478`, Macro F1: **0.9896**) — a **+6.46%** accuracy gain over the flattened ANN
- **Visualizations**: Accuracy and loss curves comparing ANN vs. CNN, side-by-side confusion matrices, per-digit classification report, and sample test digit predictions.

---

## 7. How to Run
```bash
# 1. Navigate to the project folder
cd Handwritten-Digit-Recognition

# 2. Install required packages
pip install -r requirements.txt

# 3. Launch Jupyter Notebook
jupyter notebook handwritten_cnn.ipynb
```
Run **Kernel → Restart & Run All** inside Jupyter. MNIST downloads automatically via Keras on first run.
