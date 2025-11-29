"""
TASK 3: CUISINE CLASSIFICATION
Step 2: Data Preprocessing

Goal: Prepare data for classification models
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# ============================================================================
# STEP 1: LOAD CLEANED DATA
# ============================================================================

print("=" * 60)
print("TASK 3: CUISINE CLASSIFICATION - DATA PREPROCESSING")
print("=" * 60)
print()

# Load the cleaned data from Step 1
df = pd.read_csv('cuisine_data_clean.csv')

print("✅ Loaded cleaned data")
print(f"Total restaurants: {len(df)}")
print(f"Unique cuisines: {df['Primary_Cuisine'].nunique()}")
print()

# ============================================================================
# STEP 2: SELECT FEATURES FOR CLASSIFICATION
# ============================================================================

print("=" * 60)
print("FEATURE SELECTION")
print("=" * 60)
print()

print("Available columns:")
print(df.columns.tolist())
print()

# Features we'll use to predict cuisine
feature_columns = [
    'Country Code',           # Location might indicate cuisine
    'Average Cost for two',   # Price can indicate cuisine type
    'Price range',            # Similar to cost
    'Has Table booking',      # Service type
    'Has Online delivery',    # Service type
    'Votes',                  # Popularity
    'Aggregate rating'        # Quality
]

print(f"Selected {len(feature_columns)} features:")
for i, feature in enumerate(feature_columns, 1):
    print(f"  {i}. {feature}")
print()

# ============================================================================
# STEP 3: DATA CLEANING FOR FEATURES
# ============================================================================

print("=" * 60)
print("CLEANING FEATURES")
print("=" * 60)
print()

# Remove rows with missing values in key features
df_clean = df.dropna(subset=feature_columns + ['Primary_Cuisine']).copy()

print(f"Rows before cleaning: {len(df)}")
print(f"Rows after cleaning: {len(df_clean)}")
print(f"Rows removed: {len(df) - len(df_clean)}")
print()

# Remove outliers in cost (like we did in Task 1)
cost_99_percentile = df_clean['Average Cost for two'].quantile(0.99)
df_clean = df_clean[df_clean['Average Cost for two'] <= cost_99_percentile].copy()

print(f"After removing cost outliers (>99th percentile): {len(df_clean)} rows")
print()

# ============================================================================
# STEP 4: ENCODE BINARY FEATURES
# ============================================================================

print("=" * 60)
print("ENCODING BINARY FEATURES")
print("=" * 60)
print()

# Encode Yes/No to 1/0 (if they're strings)
if df_clean['Has Table booking'].dtype == 'object':
    df_clean['Has_Table_Booking'] = (df_clean['Has Table booking'] == 'Yes').astype(int)
    df_clean['Has_Online_Delivery'] = (df_clean['Has Online delivery'] == 'Yes').astype(int)
    print("✅ Encoded 'Has Table booking' and 'Has Online delivery' to 0/1")
    
    # Update feature columns
    feature_columns.remove('Has Table booking')
    feature_columns.remove('Has Online delivery')
    feature_columns.extend(['Has_Table_Booking', 'Has_Online_Delivery'])
else:
    # Already encoded from Task 1
    print("✅ Binary features already encoded")

print()

# ============================================================================
# STEP 5: ENCODE TARGET VARIABLE (CUISINES)
# ============================================================================

print("=" * 60)
print("ENCODING TARGET VARIABLE (CUISINES)")
print("=" * 60)
print()

# Create LabelEncoder
label_encoder = LabelEncoder()

# Fit and transform cuisines to numbers
df_clean['Cuisine_Encoded'] = label_encoder.fit_transform(df_clean['Primary_Cuisine'])

print("Cuisine Encoding Mapping:")
print()
for i, cuisine in enumerate(label_encoder.classes_):
    encoded_value = i
    count = (df_clean['Cuisine_Encoded'] == i).sum()
    print(f"{encoded_value:2} → {cuisine:20} ({count:4} restaurants)")
print()

# ============================================================================
# STEP 6: PREPARE X AND y
# ============================================================================

print("=" * 60)
print("PREPARING FEATURES (X) AND TARGET (y)")
print("=" * 60)
print()

# Features (X)
X = df_clean[feature_columns].copy()

# Target (y)
y = df_clean['Cuisine_Encoded'].copy()

print(f"Features (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")
print()

print("Feature summary:")
print(X.describe())
print()

# ============================================================================
# STEP 7: STRATIFIED TRAIN/TEST SPLIT
# ============================================================================

print("=" * 60)
print("TRAIN/TEST SPLIT (STRATIFIED)")
print("=" * 60)
print()

print("Using STRATIFIED split to maintain class distribution")
print("This ensures train and test have same cuisine proportions!")
print()

# Stratified split - maintains class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # ← IMPORTANT! Maintains class balance
)

print(f"Training set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
print(f"Testing set:  {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
print()

# Verify stratification worked
print("Class distribution verification:")
print()
train_dist = pd.Series(y_train).value_counts(normalize=True).sort_index()
test_dist = pd.Series(y_test).value_counts(normalize=True).sort_index()

print("Cuisine | Train % | Test %  | Difference")
print("-" * 50)
for cuisine_code in range(len(label_encoder.classes_)):
    cuisine_name = label_encoder.classes_[cuisine_code]
    train_pct = train_dist.get(cuisine_code, 0) * 100
    test_pct = test_dist.get(cuisine_code, 0) * 100
    diff = abs(train_pct - test_pct)
    print(f"{cuisine_code:2} {cuisine_name[:15]:15} | {train_pct:5.2f}% | {test_pct:5.2f}% | {diff:5.2f}%")
print()

# ============================================================================
# STEP 8: COMPUTE CLASS WEIGHTS (FOR IMBALANCED DATA)
# ============================================================================

print("=" * 60)
print("COMPUTING CLASS WEIGHTS")
print("=" * 60)
print()

print("Why class weights?")
print("  - North Indian has 2992 samples")
print("  - Desserts has only 150 samples")
print("  - Without weights, model ignores rare classes!")
print()

# Compute class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)

# Create dictionary
class_weight_dict = dict(enumerate(class_weights))

print("Class weights (higher = more important):")
print()
for cuisine_code, weight in class_weight_dict.items():
    cuisine_name = label_encoder.classes_[cuisine_code]
    count = (y_train == cuisine_code).sum()
    print(f"{cuisine_code:2} {cuisine_name:20} - Weight: {weight:5.2f} (n={count:4})")
print()

print("Notice:")
print("  - Rare cuisines (Desserts) have HIGH weights")
print("  - Common cuisines (North Indian) have LOW weights")
print("  - This balances the learning!")
print()

# ============================================================================
# STEP 9: FEATURE STATISTICS
# ============================================================================

print("=" * 60)
print("FEATURE STATISTICS BY CUISINE (Sample)")
print("=" * 60)
print()

# Merge back for analysis
train_df = X_train.copy()
train_df['Cuisine'] = y_train.map(lambda x: label_encoder.classes_[x])

# Show average cost by cuisine
print("Average Cost for Two by Cuisine:")
avg_cost = train_df.groupby('Cuisine')['Average Cost for two'].mean().sort_values(ascending=False)
for cuisine, cost in avg_cost.head(10).items():
    print(f"  {cuisine:20} - ₹{cost:7.2f}")
print()

# ============================================================================
# STEP 10: SAVE PREPROCESSED DATA
# ============================================================================

print("=" * 60)
print("SAVING PREPROCESSED DATA")
print("=" * 60)
print()

# Save as numpy arrays for faster loading
np.save('X_train.npy', X_train.values)
np.save('X_test.npy', X_test.values)
np.save('y_train.npy', y_train.values)
np.save('y_test.npy', y_test.values)

# Save label encoder
import pickle
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

# Save class weights
with open('class_weights.pkl', 'wb') as f:
    pickle.dump(class_weight_dict, f)

# Save feature names
with open('feature_names.txt', 'w') as f:
    f.write('\n'.join(feature_columns))

print("✅ Saved: X_train.npy")
print("✅ Saved: X_test.npy")
print("✅ Saved: y_train.npy")
print("✅ Saved: y_test.npy")
print("✅ Saved: label_encoder.pkl")
print("✅ Saved: class_weights.pkl")
print("✅ Saved: feature_names.txt")
print()

# ============================================================================
# PREPROCESSING COMPLETE!
# ============================================================================

print("=" * 60)
print("PREPROCESSING COMPLETE!")
print("=" * 60)
print()

print("📊 Summary:")
print(f"  - Features: {len(feature_columns)}")
print(f"  - Classes (cuisines): {len(label_encoder.classes_)}")
print(f"  - Training samples: {len(X_train)}")
print(f"  - Testing samples: {len(X_test)}")
print(f"  - Class weights computed: ✅")
print(f"  - Stratified split: ✅")
print()

print("🎯 Key Takeaways:")
print("  1. Severe class imbalance (19.95:1 ratio)")
print("  2. Used stratified split to maintain distribution")
print("  3. Computed class weights for balanced learning")
print("  4. Ready for model training!")
print()

print("Next Step: Run 03_model_training.py")