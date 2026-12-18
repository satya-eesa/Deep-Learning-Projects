# Deep Learning Projects

A curated portfolio of deep learning projects built with **Python**, **TensorFlow / Keras**, **NumPy**, **Pandas**, and **Scikit-learn**. Each project is self-contained with a structured, fully executed Jupyter Notebook, documentation (`README.md`), and pinned dependencies (`requirements.txt`).

---

## Project Priority & Portfolio Overview

| Priority | Project | Model / Approach | Dataset | Test Accuracy | Why It Matters |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **1** | [Plant Leaf Disease Detection](./Plant-Leaf-Disease-Detection) | Transfer Learning (`MobileNetV2` + Fine-Tuning) | PlantVillage (Tomato, 3 classes, 1,118 images) | **91.96%** | Practical computer vision & two-stage fine-tuning workflow |
| **2** | [Handwritten Digit Recognition](./Handwritten-Digit-Recognition) | ANN vs. 2D CNN Comparison | MNIST (70,000 grayscale 28×28 images) | **98.97%** (CNN) vs. **92.51%** (ANN) | Demonstrates CNN spatial feature extraction fundamentals |
| **3** | [Fashion-MNIST Classification](./Fashion-MNIST-Classification) | Multi-Layer Neural Network (`Dense` + `Dropout`) | Fashion-MNIST (70,000 grayscale 28×28 images) | **87.51%** | Demonstrates multi-class image classification & regularization |
| **4** | [Bank Churn Prediction](./Bank-Churn-Prediction) | Tabular Artificial Neural Network (ANN) | Bank Customer Churn (`Churn_Modelling.csv`, 10,000 rows) | **85.80%** (ROC-AUC **0.860**) | Demonstrates neural network fundamentals on structured tabular data |

---

## Repository Structure

```text
Deep-Learning-Projects/
├── .gitignore
├── README.md
├── Bank-Churn-Prediction/
│   ├── bank_churn.ipynb
│   ├── README.md
│   └── requirements.txt
├── Fashion-MNIST-Classification/
│   ├── fashion_mnist.ipynb
│   ├── README.md
│   └── requirements.txt
├── Handwritten-Digit-Recognition/
│   ├── handwritten_cnn.ipynb
│   ├── README.md
│   └── requirements.txt
└── Plant-Leaf-Disease-Detection/
    ├── plant_disease.ipynb
    ├── README.md
    └── requirements.txt
```

---

## Quick Start

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd Deep-Learning-Projects
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Navigate to any project and install dependencies**
   ```bash
   cd Plant-Leaf-Disease-Detection
   pip install -r requirements.txt
   jupyter notebook plant_disease.ipynb
   ```

---

## Standards Applied Across All Projects

Every project in this repository follows consistent documentation and reproducibility practices:
- **7-part documentation structure** in both the notebook and `README.md`: Project Overview, Dataset, Technologies Used, Model Architecture, Training Process, Results, and How to Run.
- **Clean repository hygiene**: `.ipynb_checkpoints`, `.venv`, large image folders, and trained `.keras` weight files are excluded via `.gitignore`.
- **Executed notebooks**: All notebooks are restarted and run top-to-bottom so metrics, training curves, and confusion matrices match the code.
