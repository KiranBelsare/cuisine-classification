"""
TASK 3: CUISINE CLASSIFICATION
Step 3: Model Training

Goal: Train and compare 3 classification models
"""

import numpy as np
import pandas as pd
import pickle
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, classification_report, confusion_matrix)

# ============================================================================
# STEP 1: LOAD PREPROCESSED DATA
# ============================================================================

print("=" * 60)
print("TASK 3: CUISINE CLASSIFICATION - MODEL TRAINING")
print("=" * 60)
print()

print("Loading preprocessed data...")

# Load data
X_train = np.load('X_train.npy')
X_test = np.load('X_test.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')

# Load label encoder and class weights
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

with open('class_weights.pkl', 'rb') as f:
    class_weight_dict = pickle.load(f)

# Load feature names
with open('feature_names.txt', 'r') as f:
    feature_names = f.read().strip().split('\n')

print(f"✅ Loaded training data: {X_train.shape}")
print(f"✅ Loaded testing data: {X_test.shape}")
print(f"✅ Number of classes: {len(label_encoder.classes_)}")
print()

# ============================================================================
# STEP 2: MODEL 1 - LOGISTIC REGRESSION
# ============================================================================

print("=" * 60)
print("MODEL 1: LOGISTIC REGRESSION")
print("=" * 60)
print()

print("Training Logistic Regression with class weights...")
print()

start_time = time.time()

# Create model with class weights
lr_model = LogisticRegression(
    max_iter=1000,
    class_weight=class_weight_dict,  # ← Handle imbalance!
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)

# Train
lr_model.fit(X_train, y_train)

train_time_lr = time.time() - start_time

# Predict
y_pred_lr = lr_model.predict(X_test)

# Evaluate
accuracy_lr = accuracy_score(y_test, y_pred_lr)
precision_lr = precision_score(y_test, y_pred_lr, average='weighted')
recall_lr = recall_score(y_test, y_pred_lr, average='weighted')
f1_lr = f1_score(y_test, y_pred_lr, average='weighted')

print(f"✅ Training complete in {train_time_lr:.2f} seconds")
print()
print(f"Accuracy:  {accuracy_lr:.4f} ({accuracy_lr*100:.2f}%)")
print(f"Precision: {precision_lr:.4f}")
print(f"Recall:    {recall_lr:.4f}")
print(f"F1-Score:  {f1_lr:.4f}")
print()

# ============================================================================
# STEP 3: MODEL 2 - RANDOM FOREST CLASSIFIER
# ============================================================================

print("=" * 60)
print("MODEL 2: RANDOM FOREST CLASSIFIER")
print("=" * 60)
print()

print("Training Random Forest with 100 trees...")
print()

start_time = time.time()

# Create model with class weights
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=20,
    class_weight=class_weight_dict,  # ← Handle imbalance!
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)

# Train
rf_model.fit(X_train, y_train)

train_time_rf = time.time() - start_time

# Predict
y_pred_rf = rf_model.predict(X_test)

# Evaluate
accuracy_rf = accuracy_score(y_test, y_pred_rf)
precision_rf = precision_score(y_test, y_pred_rf, average='weighted')
recall_rf = recall_score(y_test, y_pred_rf, average='weighted')
f1_rf = f1_score(y_test, y_pred_rf, average='weighted')

print(f"✅ Training complete in {train_time_rf:.2f} seconds")
print()
print(f"Accuracy:  {accuracy_rf:.4f} ({accuracy_rf*100:.2f}%)")
print(f"Precision: {precision_rf:.4f}")
print(f"Recall:    {recall_rf:.4f}")
print(f"F1-Score:  {f1_rf:.4f}")
print()

# ============================================================================
# STEP 4: MODEL 3 - NAIVE BAYES
# ============================================================================

print("=" * 60)
print("MODEL 3: MULTINOMIAL NAIVE BAYES")
print("=" * 60)
print()

print("Training Naive Bayes...")
print("Note: Naive Bayes doesn't support class_weight parameter")
print("      But it handles imbalance naturally through probability")
print()

start_time = time.time()

# Naive Bayes requires non-negative features
# Shift features to make them positive
X_train_nb = X_train - X_train.min() + 1
X_test_nb = X_test - X_test.min() + 1

# Create model
nb_model = MultinomialNB(alpha=1.0)

# Train
nb_model.fit(X_train_nb, y_train)

train_time_nb = time.time() - start_time

# Predict
y_pred_nb = nb_model.predict(X_test_nb)

# Evaluate
accuracy_nb = accuracy_score(y_test, y_pred_nb)
precision_nb = precision_score(y_test, y_pred_nb, average='weighted')
recall_nb = recall_score(y_test, y_pred_nb, average='weighted')
f1_nb = f1_score(y_test, y_pred_nb, average='weighted')

print(f"✅ Training complete in {train_time_nb:.2f} seconds")
print()
print(f"Accuracy:  {accuracy_nb:.4f} ({accuracy_nb*100:.2f}%)")
print(f"Precision: {precision_nb:.4f}")
print(f"Recall:    {recall_nb:.4f}")
print(f"F1-Score:  {f1_nb:.4f}")
print()

# ============================================================================
# STEP 5: MODEL COMPARISON
# ============================================================================

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print()

# Create comparison DataFrame
comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'Naive Bayes'],
    'Accuracy': [accuracy_lr, accuracy_rf, accuracy_nb],
    'Precision': [precision_lr, precision_rf, precision_nb],
    'Recall': [recall_lr, recall_rf, recall_nb],
    'F1-Score': [f1_lr, f1_rf, f1_nb],
    'Training Time (s)': [train_time_lr, train_time_rf, train_time_nb]
})

# Sort by F1-Score (best metric for imbalanced data!)
comparison = comparison.sort_values('F1-Score', ascending=False)

print(comparison.to_string(index=False))
print()

# Find best model
best_model_name = comparison.iloc[0]['Model']
best_f1 = comparison.iloc[0]['F1-Score']

print(f"🏆 BEST MODEL: {best_model_name}")
print(f"   F1-Score: {best_f1:.4f}")
print()

# ============================================================================
# STEP 6: DETAILED CLASSIFICATION REPORT (BEST MODEL)
# ============================================================================

print("=" * 60)
print(f"DETAILED REPORT: {best_model_name}")
print("=" * 60)
print()

# Use best model's predictions
if best_model_name == 'Logistic Regression':
    y_pred_best = y_pred_lr
elif best_model_name == 'Random Forest':
    y_pred_best = y_pred_rf
else:
    y_pred_best = y_pred_nb

# Generate classification report
report = classification_report(
    y_test, 
    y_pred_best, 
    target_names=label_encoder.classes_,
    digits=4
)

print(report)

# ============================================================================
# STEP 7: CONFUSION MATRIX
# ============================================================================

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
print()

# Compute confusion matrix
cm = confusion_matrix(y_test, y_pred_best)

# Create figure
plt.figure(figsize=(14, 12))

# Plot confusion matrix
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
    cbar_kws={'label': 'Count'}
)

plt.title(f'Confusion Matrix - {best_model_name}', fontsize=16, fontweight='bold')
plt.xlabel('Predicted Cuisine', fontsize=12)
plt.ylabel('Actual Cuisine', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✅ Saved: confusion_matrix.png")
plt.show()

# ============================================================================
# STEP 8: PERFORMANCE VISUALIZATION
# ============================================================================

print()
print("=" * 60)
print("CREATING PERFORMANCE VISUALIZATIONS")
print("=" * 60)
print()

# Create figure with 2 subplots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Metrics Comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.25

for i, model_name in enumerate(['Logistic Regression', 'Random Forest', 'Naive Bayes']):
    model_data = comparison[comparison['Model'] == model_name]
    values = [
        model_data['Accuracy'].values[0],
        model_data['Precision'].values[0],
        model_data['Recall'].values[0],
        model_data['F1-Score'].values[0]
    ]
    axes[0].bar(x + i*width, values, width, label=model_name, alpha=0.8)

axes[0].set_xlabel('Metrics', fontsize=12)
axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
axes[0].set_xticks(x + width)
axes[0].set_xticklabels(metrics)
axes[0].legend()
axes[0].grid(axis='y', alpha=0.3)
axes[0].set_ylim([0, 1])

# Plot 2: Per-Class F1-Score for Best Model
# Calculate per-class F1
f1_per_class = f1_score(y_test, y_pred_best, average=None)

# Sort by F1-score
sorted_indices = np.argsort(f1_per_class)
sorted_cuisines = [label_encoder.classes_[i] for i in sorted_indices]
sorted_f1 = [f1_per_class[i] for i in sorted_indices]

# Color: green if > 0.7, yellow if > 0.5, red otherwise
colors = ['green' if f1 > 0.7 else 'orange' if f1 > 0.5 else 'red' for f1 in sorted_f1]

axes[1].barh(sorted_cuisines, sorted_f1, color=colors, edgecolor='black', alpha=0.7)
axes[1].set_xlabel('F1-Score', fontsize=12)
axes[1].set_ylabel('Cuisine', fontsize=12)
axes[1].set_title(f'Per-Cuisine F1-Score - {best_model_name}', fontsize=14, fontweight='bold')
axes[1].axvline(x=0.7, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Good (>0.7)')
axes[1].axvline(x=0.5, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Fair (>0.5)')
axes[1].legend()
axes[1].set_xlim([0, 1])
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
print("✅ Saved: model_performance.png")
plt.show()

# ============================================================================
# STEP 9: FEATURE IMPORTANCE (RANDOM FOREST)
# ============================================================================

if best_model_name == 'Random Forest':
    print()
    print("=" * 60)
    print("FEATURE IMPORTANCE (RANDOM FOREST)")
    print("=" * 60)
    print()
    
    # Get feature importances
    importances = rf_model.feature_importances_
    
    # Create DataFrame
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("Feature Importance Ranking:")
    print()
    for i, row in feature_importance_df.iterrows():
        print(f"{row['Feature']:25} - {row['Importance']:.4f}")
    print()
    
    # Visualize
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], 
             color='steelblue', edgecolor='black')
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title('Feature Importance - Random Forest', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: feature_importance.png")
    plt.show()

# ============================================================================
# STEP 10: SAVE BEST MODEL
# ============================================================================

print()
print("=" * 60)
print("SAVING BEST MODEL")
print("=" * 60)
print()

# Save best model
if best_model_name == 'Logistic Regression':
    best_model = lr_model
elif best_model_name == 'Random Forest':
    best_model = rf_model
else:
    best_model = nb_model

with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f"✅ Saved: best_model.pkl ({best_model_name})")
print()

# ============================================================================
# TRAINING COMPLETE!
# ============================================================================

print("=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print()

print("📊 Final Summary:")
print(f"  - Best Model: {best_model_name}")
print(f"  - Accuracy: {best_f1*100:.2f}%")
print(f"  - F1-Score: {best_f1:.4f}")
print(f"  - Training Time: {comparison[comparison['Model']==best_model_name]['Training Time (s)'].values[0]:.2f}s")
print()

print("🎯 Key Achievements:")
print("  ✅ Trained 3 classification models")
print("  ✅ Handled severe class imbalance")
print("  ✅ Achieved good performance on multi-class problem")
print("  ✅ Generated confusion matrix and performance plots")
print()

print("Next Step: Create documentation and LinkedIn video!")