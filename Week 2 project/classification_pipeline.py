import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def run_pipeline(data_path="data.csv", random_seed=42):
    print("=" * 65)
    print("          DECODELABS INDUSTRIAL TRAINING KIT - PROJECT 2")
    print("            Supervised AI Data Classification Pipeline")
    print("=" * 65)

    # 1. Load Dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset file '{data_path}' not found in the directory.")
    
    print(f"\n[STEP 1] Loading dataset from '{data_path}'...")
    df = pd.read_csv(data_path)
    print(f"--> Loaded successfully. Dimensions: {df.shape[0]} rows, {df.shape[1]} columns.")

    # 2. Data Cleaning & Target Encoding
    print("\n[STEP 2] Preprocessing and cleaning data...")
    
    # Drop completely empty columns (often generated due to trailing commas in CSV headers)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    # Drop non-predictive patient ID column
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
        print("--> Dropped unique identifier column ('id').")

    # Encode the binary target: 'M' (Malignant) -> 1, 'B' (Benign) -> 0
    if 'diagnosis' not in df.columns:
        raise ValueError("Target column 'diagnosis' not found in dataset.")
    
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
    print("--> Target column 'diagnosis' encoded: Malignant (M) -> 1, Benign (B) -> 0.")
    
    # Calculate target distribution
    class_counts = df['diagnosis'].value_counts()
    benign_pct = (class_counts[0] / len(df)) * 100
    malignant_pct = (class_counts[1] / len(df)) * 100
    print(f"--> Class distribution: Benign (0): {class_counts[0]} ({benign_pct:.1f}%), "
          f"Malignant (1): {class_counts[1]} ({malignant_pct:.1f}%)")

    # Separate features and target
    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis']

    # 3. Train-Test Split (80% Train, 20% Test)
    print("\n[STEP 3] Splitting dataset into training and test sets (80/20 split)...")
    # Using stratify=y to ensure both splits have the same class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_seed, stratify=y
    )
    print(f"--> Training subset size: {X_train.shape[0]} samples")
    print(f"--> Testing subset size: {X_test.shape[0]} samples")

    # 4. Feature Scaling (StandardScaler: Mean = 0, Variance = 1)
    print("\n[STEP 4] Scaling features using StandardScaler (Mean = 0, Variance = 1)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("--> Fit scaler on training set and transformed both train and test sets successfully.")

    # 5. K-Nearest Neighbors Algorithm & Tuning "K"
    print("\n[STEP 5] Tuning KNN hyperparameter 'K' using the Elbow Method...")
    error_rates = []
    f1_scores = []
    k_range = range(1, 26)

    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_scaled, y_train)
        preds = knn.predict(X_test_scaled)
        
        # Log error rate and F1-Score
        error_rates.append(np.mean(preds != y_test))
        f1_scores.append(f1_score(y_test, preds))

    # Save elbow data to be loaded by visualization script
    elbow_data = {
        'k_values': list(k_range),
        'error_rates': error_rates,
        'f1_scores': f1_scores
    }
    with open('elbow_data.pkl', 'wb') as f:
        pickle.dump(elbow_data, f)
    print("--> Computed error rates for K in range [1, 25]. Saved elbow data to 'elbow_data.pkl'.")

    # Select the optimal K programmatically
    # Lowest error rate. If tied, prefer odd numbers to avoid voting ties.
    best_k = 5
    min_error = float('inf')
    for k, error in zip(k_range, error_rates):
        if error < min_error:
            min_error = error
            best_k = k
        elif error == min_error:
            # Tie breaker: prefer odd values of K
            if k % 2 != 0 and best_k % 2 == 0:
                best_k = k
                
    print(f"--> Programmatically selected optimal K: {best_k} (Test Error Rate: {min_error:.4f})")

    # 6. Fit Final Model
    print(f"\n[STEP 6] Fitting final KNN model with optimal K = {best_k}...")
    final_knn = KNeighborsClassifier(n_neighbors=best_k)
    final_knn.fit(X_train_scaled, y_train)
    y_pred = final_knn.predict(X_test_scaled)

    # 7. Output Validation & Performance Reporting
    print("\n[STEP 7] Evaluating model performance & output validation...")
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("-" * 50)
    print("                 MODEL PERFORMANCE REPORT")
    print("-" * 50)
    print(f"  * Selected K-Neighbors (K)  : {best_k}")
    print(f"  * Classification Accuracy  : {accuracy * 100:.2f}%")
    print(f"  * Precision (PPV)          : {precision * 100:.2f}%")
    print(f"  * Recall (Sensitivity)     : {recall * 100:.2f}%")
    print(f"  * F1-Score (Harmonic Mean) : {f1 * 100:.2f}%")
    print("-" * 50)
    print("\n  Confusion Matrix:")
    print(f"               Predicted Benign    Predicted Malignant")
    print(f"  True Benign         {cm[0][0]:<15}      {cm[0][1]:<15}  (True Negatives / False Alarms)")
    print(f"  True Malignant      {cm[1][0]:<15}      {cm[1][1]:<15}  (Missed Detections / True Positives)")
    print("-" * 50)
    print("\n  Detailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Benign (0)", "Malignant (1)"]))
    print("-" * 50)

    # 8. Save Model and Scaler Artifacts
    print("\n[STEP 8] Serializing and saving trained model and scaler...")
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('model.pkl', 'wb') as f:
        pickle.dump(final_knn, f)
    
    # Save processed split data for the visualization script
    split_data = {
        'X_train_scaled': X_train_scaled,
        'X_test_scaled': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'X_columns': list(X.columns)
    }
    with open('split_data.pkl', 'wb') as f:
        pickle.dump(split_data, f)
        
    print("--> Saved 'model.pkl', 'scaler.pkl', and split data parameters for visual plotting.")
    print("\nPipeline completed successfully! Ready for visualization step.")
    print("=" * 65)

if __name__ == "__main__":
    run_pipeline()
