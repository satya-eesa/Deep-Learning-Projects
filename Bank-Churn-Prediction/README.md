# Bank Churn Prediction (ANN)

## 1. Project Overview
Customer retention is critical for retail banking because acquiring new customers costs significantly more than retaining existing ones. This project builds an **Artificial Neural Network (ANN)** to predict whether a bank customer will leave the bank (**churn**, `Exited = 1`) or remain (**stay**, `Exited = 0`) based on demographic, account, and financial profile features.

---

## 2. Dataset
- **Source**: Bank Customer Churn Modeling dataset (`Churn_Modelling.csv`, originally hosted on Kaggle).
- **Size**: 10,000 customer records with 14 original columns (`11` engineered input features after preprocessing).
- **Target Variable**: `Exited` (`0` = Stayed, `1` = Churned).
- **Preprocessing**:
  - Dropped non-predictive identifier columns: `RowNumber`, `CustomerId`, `Surname`.
  - Binary-encoded `Gender` (`Male -> 1`, `Female -> 0`).
  - One-hot encoded `Geography` (`France`, `Germany`, `Spain`) with `drop_first=True`.
  - Performed a stratified 80/20 train/test split (`8,000` training samples, `2,000` test samples).
  - Standardized all numerical and encoded features with `StandardScaler` fit exclusively on the training set.

> **Note**: Place `Churn_Modelling.csv` in this directory (`Bank-Churn-Prediction/Churn_Modelling.csv`) before running the notebook.

---

## 3. Technologies Used
- **Python 3.10+**
- **TensorFlow / Keras** — Neural network construction and training
- **NumPy & Pandas** — Data manipulation and feature engineering
- **Scikit-learn** — Train/test splitting, feature scaling, and evaluation metrics
- **Matplotlib & Seaborn** — Training curve and confusion matrix visualization

---

## 4. Model Architecture
A compact feed-forward **Artificial Neural Network (ANN)** using `keras.Sequential`:

| Layer | Type | Units / Rate | Activation | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| Input | `Input` | `(11,)` | — | Accepts 11 scaled customer features |
| Hidden 1 | `Dense` | `16` | `relu` | Learns non-linear feature interactions |
| Regularization | `Dropout` | `0.2` | — | Reduces overfitting by dropping 20% of activations |
| Hidden 2 | `Dense` | `8` | `relu` | Compresses learned representation |
| Output | `Dense` | `1` | `sigmoid` | Outputs churn probability in `[0, 1]` |

---

## 5. Training Process
- **Optimizer**: `Adam`
- **Loss Function**: `binary_crossentropy`
- **Metrics**: `accuracy`
- **Epochs**: `50`
- **Batch Size**: `32`
- **Validation Split**: `0.2` (20% of training data held out for validation during training)

---

## 6. Results
Evaluation metrics and plots are generated directly inside [`bank_churn.ipynb`](./bank_churn.ipynb):
- **Test Accuracy**: **85.80%** (`0.8580`)
- **ROC-AUC Score**: **0.8597**
- **Visualizations & Analysis**: Accuracy and binary cross-entropy loss curves across all 50 epochs, classification report, confusion matrix heatmap, and single-customer churn probability prediction (`3.51%` — Will Stay).

---

## 7. How to Run
```bash
# 1. Navigate to the project folder
cd Bank-Churn-Prediction

# 2. Install required packages
pip install -r requirements.txt

# 3. Ensure Churn_Modelling.csv is in this folder, then launch Jupyter
jupyter notebook bank_churn.ipynb
```
Run **Kernel → Restart & Run All** inside Jupyter to reproduce all outputs and plots.
