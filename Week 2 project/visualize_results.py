"""
DecodeLabs Industrial Training - Batch 2026
Project 2: Data Classification Using AI
Script: Premium Results Visualization

This script generates highly polished, professional visualizations for the breast cancer 
classification task:
1. Elbow Curve (Error Rate & F1-Score vs K)
2. Confusion Matrix Heatmap
3. 2D Decision Boundary projection using PCA and the trained 30D KNN model
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from matplotlib.colors import ListedColormap

# Setup global aesthetic styles for premium, presentation-ready look
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['text.color'] = '#2b2b2b'
plt.rcParams['axes.labelcolor'] = '#2b2b2b'
plt.rcParams['xtick.color'] = '#2b2b2b'
plt.rcParams['ytick.color'] = '#2b2b2b'

# Color Palette (curated HSL tailored colors)
PRIMARY_BLUE = '#1f77b4'  # Benign
VIBRANT_ORANGE = '#ff7f0e'  # Malignant
COOL_GREEN = '#2ca02c'
RED_MUTED = '#d62728'

def load_pkl(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Required artifact '{filename}' not found. Please run classification_pipeline.py first.")
    with open(filename, 'rb') as f:
        return pickle.load(f)

def plot_elbow_curve():
    print("[VISUALIZATION 1] Generating Elbow Curve (Error Rate & F1-Score)...")
    elbow_data = load_pkl('elbow_data.pkl')
    k_vals = elbow_data['k_values']
    errors = elbow_data['error_rates']
    f1s = elbow_data['f1_scores']
    
    # Load model to see what optimal K was chosen
    model = load_pkl('model.pkl')
    best_k = model.n_neighbors
    best_k_idx = k_vals.index(best_k)

    fig, ax1 = plt.subplots(figsize=(10, 6), dpi=300)

    # Plot Error Rate
    color = '#d62728'
    ax1.set_xlabel('K Value (Number of Neighbors)', fontsize=12, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Test Error Rate (Lower is Better)', color=color, fontsize=12, fontweight='bold', labelpad=10)
    line1 = ax1.plot(k_vals, errors, color=color, marker='o', linewidth=2.5, markersize=7, label='Error Rate', alpha=0.8)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Double Axis for F1-Score
    ax2 = ax1.twinx()  
    color = '#1f77b4'
    ax2.set_ylabel('F1-Score (Higher is Better)', color=color, fontsize=12, fontweight='bold', labelpad=10)
    line2 = ax2.plot(k_vals, f1s, color=color, marker='s', linewidth=2.5, markersize=7, label='F1-Score', alpha=0.8)
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.grid(False) # Prevent overlapping grid lines

    # Highlight best K
    ax1.axvline(x=best_k, color='#2ca02c', linestyle=':', linewidth=2, alpha=0.9)
    ax1.scatter([best_k], [errors[best_k_idx]], color='#2ca02c', s=180, zorder=5, edgecolors='black', label=f'Optimal K = {best_k}')
    
    # Combined Legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper center', frameon=True, facecolor='white', edgecolor='#e0e0e0', fontsize=10)

    plt.title('Tuning the Engine: Elbow Method (K Selection)', fontsize=14, fontweight='bold', pad=15, color='#1a1a1a')
    fig.tight_layout()
    
    output_path = 'elbow_curve.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"--> Saved: {output_path}")

def plot_confusion_matrix():
    print("[VISUALIZATION 2] Generating Confusion Matrix Heatmap...")
    model = load_pkl('model.pkl')
    split_data = load_pkl('split_data.pkl')
    
    X_test_scaled = split_data['X_test_scaled']
    y_test = split_data['y_test']
    
    y_pred = model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred)
    
    # Calculate percentages for annotations
    group_names = ['True Negatives\n(Benign)', 'False Alarms\n(Type I Error)', 'Missed Detections\n(Type II Error)', 'True Positives\n(Malignant)']
    group_counts = [f"{value:d}" for value in cm.flatten()]
    group_percentages = [f"{value:.1%}" for value in cm.flatten()/np.sum(cm)]
    labels = [f"{v1}\n\nCount: {v2}\nShare: {v3}" for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]
    labels = np.asarray(labels).reshape(2,2)

    plt.figure(figsize=(8, 7), dpi=300)
    
    # Use a custom premium teal/blue gradient
    sns.heatmap(
        cm, annot=labels, fmt="", cmap='crest', cbar=True,
        xticklabels=['Benign (0)', 'Malignant (1)'],
        yticklabels=['Benign (0)', 'Malignant (1)'],
        annot_kws={'fontsize': 10, 'fontweight': 'bold'},
        linewidths=2, linecolor='white'
    )

    plt.title('Diagnostic Output Validation: Confusion Matrix', fontsize=14, fontweight='bold', pad=20, color='#1a1a1a')
    plt.xlabel('Predicted Diagnosis', fontsize=12, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Diagnosis', fontsize=12, fontweight='bold', labelpad=15)
    
    output_path = 'confusion_matrix.png'
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"--> Saved: {output_path}")

def plot_decision_boundary():
    print("[VISUALIZATION 3] Projecting 30D Decision Boundary to 2D PCA Space...")
    model = load_pkl('model.pkl')
    split_data = load_pkl('split_data.pkl')
    
    X_train_scaled = split_data['X_train_scaled']
    X_test_scaled = split_data['X_test_scaled']
    y_train = np.array(split_data['y_train'])
    y_test = np.array(split_data['y_test'])

    # 1. Project to 2D using PCA
    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    # Explained Variance
    var_exp = pca.explained_variance_ratio_
    print(f"--> PCA Explained Variance Ratio: PC1={var_exp[0]:.2%}, PC2={var_exp[1]:.2%} (Total={sum(var_exp):.2%})")

    # 2. Build a high-resolution grid in 2D PCA space
    x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
    y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05), np.arange(y_min, y_max, 0.05))

    # 3. Mathematically Elegant Inverse PCA:
    # Project 2D grid coordinates back to the original 30D scaled space 
    # to feed directly into the already-trained 30D KNN model!
    grid_points_2d = np.c_[xx.ravel(), yy.ravel()]
    grid_points_30d = pca.inverse_transform(grid_points_2d)
    
    # Predict meshgrid classes using 30D model
    Z = model.predict(grid_points_30d)
    Z = Z.reshape(xx.shape)

    # 4. Render Plot
    plt.figure(figsize=(10, 8), dpi=300)
    
    # Soft background fills for classes
    cmap_light = ListedColormap(['#d9edfd', '#ffeacc'])  # Soft blue/orange tints
    cmap_bold = ListedColormap([PRIMARY_BLUE, VIBRANT_ORANGE])

    # Plot decision boundary region
    plt.pcolormesh(xx, yy, Z, cmap=cmap_light, shading='auto', alpha=0.8)
    
    # Plot decision boundary border line
    plt.contour(xx, yy, Z, colors='#4b5563', linewidths=1.5, linestyles='--')

    # Scatter plot train data points
    scatter_train_b = plt.scatter(X_train_pca[y_train == 0, 0], X_train_pca[y_train == 0, 1], 
                                  color=PRIMARY_BLUE, edgecolors='black', s=45, label='Benign (Train)', alpha=0.5, marker='o')
    scatter_train_m = plt.scatter(X_train_pca[y_train == 1, 0], X_train_pca[y_train == 1, 1], 
                                  color=VIBRANT_ORANGE, edgecolors='black', s=45, label='Malignant (Train)', alpha=0.5, marker='o')

    # Scatter plot test data points (make them pop to show validation)
    scatter_test_b = plt.scatter(X_test_pca[y_test == 0, 0], X_test_pca[y_test == 0, 1], 
                                 color=PRIMARY_BLUE, edgecolors='black', s=90, label='Benign (Test)', marker='^', zorder=5)
    scatter_test_m = plt.scatter(X_test_pca[y_test == 1, 0], X_test_pca[y_test == 1, 1], 
                                 color=VIBRANT_ORANGE, edgecolors='black', s=90, label='Malignant (Test)', marker='^', zorder=5)

    # Labels and Titles
    plt.title('High-Dimensional AI Decision Boundary (PCA 2D Projection)', fontsize=14, fontweight='bold', pad=15, color='#1a1a1a')
    plt.xlabel(f'Principal Component 1 ({var_exp[0]:.1%} Variance)', fontsize=12, fontweight='bold', labelpad=10)
    plt.ylabel(f'Principal Component 2 ({var_exp[1]:.1%} Variance)', fontsize=12, fontweight='bold', labelpad=10)
    
    # Premium Legend
    plt.legend(handles=[scatter_train_b, scatter_train_m, scatter_test_b, scatter_test_m], 
               loc='lower left', frameon=True, facecolor='white', edgecolor='#e0e0e0', fontsize=10)
    
    plt.grid(True, linestyle=':', alpha=0.6)
    
    output_path = 'decision_boundary.png'
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"--> Saved: {output_path}")

def main():
    print("=" * 65)
    print("          DECODELABS INDUSTRIAL TRAINING KIT - PROJECT 2")
    print("              Model Results Visualizations Generator")
    print("=" * 65)
    
    # Create the figures
    plot_elbow_curve()
    plot_confusion_matrix()
    plot_decision_boundary()
    
    print("\nAll premium figures generated successfully! Check your workspace folder.")
    print("=" * 65)

if __name__ == "__main__":
    main()
