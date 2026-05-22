# DecodeLabs Industrial Training Kit - Project 2
## Supervised Learning: Data Classification Using AI

Welcome to the implementation of **Project 2: Data Classification Using AI** for the DecodeLabs Industrial Training. This project steps into the role of an Artificial Intelligence Engineer to build, train, tune, and validate a supervised classification pipeline. 

While the conceptual benchmark from the training guidelines references the Iris dataset, this project implements the classification pipeline on the highly practical **Breast Cancer Wisconsin (Diagnostic) Dataset** (`data.csv`). The objective is to classify breast cancer tumor cell nuclei as **Malignant** (1) or **Benign** (0) based on 30 geometric and texture-based clinical measurements.

---

## 📐 Project Architecture (The IPO Framework)

Aligned with the master blueprint from the training kit, the project implements the **Input-Process-Output (IPO)** framework:

```
    [ INPUT ]                     [ PROCESS ]                       [ OUTPUT ]
+---------------+             +----------------+             +----------------------+
| Ingest Data   |             | 80/20 Shuffle  |             | Confusion Matrix     |
| Drop ID & SE  |  -------->  | Train/Test Split|  -------->  | Precision / Recall   |
| Scale Features|             | Tune K via KNN |             | F1-Score & Accuracy  |
+---------------+             +----------------+             +----------------------+
```

1. **INPUT**:
   - **Data Ingestion**: Loading and cleaning 569 patient samples.
   - **Feature Scaling**: Standardizing all 30 features using `StandardScaler` (Mean = 0, Variance = 1) to eliminate magnitude-based distance biases.
2. **PROCESS**:
   - **Structural Split**: Shuffling and dividing data into **80% training set** (for pattern recognition) and **20% testing set** (for validation) using stratified partitioning.
   - **KNN Ingestion**: Initializing the K-Nearest Neighbors (KNN) algorithm.
   - **Tuning the Engine**: Programmatically running grid search over $K \in [1, 25]$ to find the optimal $K$ value via the **Elbow Method**.
3. **OUTPUT**:
   - **Validation Report**: Evaluating True Positives, False Positives, False Negatives, and True Negatives.
   - **Balanced Evaluation**: Analyzing the Precision-Recall trade-off and F1-Score.

---

## 📁 Repository Structure

The workspace is organized as a modular, professional machine learning project:

```
├── Artificial intelligence P2.pdf    # Original training guidelines
├── data.csv                          # Ingested clinical diagnostic dataset
├── classification_pipeline.py        # Core processing, splitting, modeling & evaluation pipeline
├── visualize_results.py              # Visual script generating premium high-resolution plots
├── Project_2_Data_Classification.ipynb # Interactive, fully documented project notebook report
├── README.md                         # Detailed project documentation & instructions
│
# Auto-generated model & data artifacts (created by classification_pipeline.py)
├── model.pkl                         # Serialized trained KNN model
├── scaler.pkl                        # Serialized fitted StandardScaler
├── elbow_data.pkl                    # Data logs from the K tuning grid search
├── split_data.pkl                    # Preprocessed train/test scaled arrays
│
# Auto-generated evaluation figures (created by visualize_results.py)
├── elbow_curve.png                   # High-res curve showing error rate & F1 vs. K
├── confusion_matrix.png              # Styled diagnostic confusion matrix heatmap
└── decision_boundary.png             # 2D PCA projected classification boundary map
```

---

## 🚀 Execution Instructions

All required dependencies (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`) are configured. You can execute the pipeline in two quick steps:

### Step 1: Run the Preprocessing & Modeling Pipeline
Run the pipeline script to clean data, train models, tune $K$, and serialize model artifacts:
```powershell
python classification_pipeline.py
```

### Step 2: Generate High-Resolution Visual Reports
Run the visualization script to load model outputs and generate publication-quality figures:
```powershell
python visualize_results.py
```

### Step 3: Open the Interactive Notebook
To view the full step-by-step interactive report with code execution, theory, and inline plots, run:
```powershell
jupyter notebook Project_2_Data_Classification.ipynb
```
*(Or double-click the file inside VS Code/Jupyter Lab)*

---

## 📈 Model Performance & Validation Summary

Running the pipeline on the Breast Cancer Wisconsin dataset yields the following professional-grade performance:

* **Selected K-Neighbors ($K$)**: 11 (Tuned using the Elbow Method)
* **Accuracy Score**: **97.37%** (High overall correctly classified rate)
* **Precision (PPV)**: **97.67%** (Exceptional trustworthiness in predicting Malignant cases)
* **Recall (Sensitivity)**: **95.45%** (Extremely high success in capturing true positive cases)
* **F1-Score**: **96.55%** (Superb balanced harmonic mean of Precision and Recall)

### 🩺 Output Diagnostic Summary (Confusion Matrix)

* **True Negatives (Correctly Diagnosed Benign)**: 69
* **True Positives (Correctly Diagnosed Malignant)**: 42
* **False Alarms (Type I Error)**: 1 (Benign misclassified as Malignant)
* **Missed Detections (Type II Error)**: 2 (Malignant misclassified as Benign)

---

## 🖼️ Premium Visualizations Generated

The `visualize_results.py` script automatically outputs three key figures in high-definition (300 DPI):

1. **`elbow_curve.png`**: Plot of K-value tuning showing the balance of Test Error Rate and F1-Score, highlighting the programmatically selected optimal $K$.
2. **`confusion_matrix.png`**: A gorgeous diagnostic heatmap showing true positive, true negative, false positive, and false negative shares.
3. **`decision_boundary.png`**: A PCA-based 2D projection scatter plot overlaying training and testing datasets on the KNN classification decision boundary.
