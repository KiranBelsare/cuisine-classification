"""
TASK 3: CUISINE CLASSIFICATION
Step 1: Data Exploration

Goal: Understand the Cuisines column and prepare for classification
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("=" * 60)
print("TASK 3: CUISINE CLASSIFICATION - DATA EXPLORATION")
print("=" * 60)
print()

# Load the dataset
df = pd.read_csv('data/restaurant_data.csv')

print("Dataset loaded successfully!")
print(f"Total restaurants: {len(df)}")
print()

# ============================================================================
# STEP 2: EXPLORE CUISINES COLUMN
# ============================================================================

print("=" * 60)
print("CUISINES COLUMN ANALYSIS")
print("=" * 60)
print()

# Check for missing values
missing_cuisines = df['Cuisines'].isnull().sum()
print(f"Missing values in Cuisines: {missing_cuisines} ({(missing_cuisines/len(df)*100):.2f}%)")
print()

# Show sample cuisines
print("Sample Cuisines:")
print(df['Cuisines'].head(10))
print()

# ============================================================================
# STEP 3: THE CHALLENGE - MULTIPLE CUISINES!
# ============================================================================

print("=" * 60)
print("THE CHALLENGE: MULTIPLE CUISINES PER RESTAURANT")
print("=" * 60)
print()

# Example: "Italian, Pizza, Pasta" - 3 cuisines in one cell!
multi_cuisine_examples = df[df['Cuisines'].notna()]['Cuisines'].head(10)
print("Notice how restaurants have MULTIPLE cuisines:")
for i, cuisine in enumerate(multi_cuisine_examples, 1):
    print(f"{i}. {cuisine}")
print()

# ============================================================================
# STEP 4: STRATEGY - USE PRIMARY CUISINE
# ============================================================================

print("=" * 60)
print("OUR STRATEGY: EXTRACT PRIMARY (FIRST) CUISINE")
print("=" * 60)
print()

print("Strategy: Use the FIRST cuisine listed as the primary cuisine")
print()
print("Examples:")
print("  'Italian, Pizza, Pasta' → 'Italian'")
print("  'Chinese, Asian' → 'Chinese'")
print("  'North Indian, Mughlai' → 'North Indian'")
print()

# Extract primary cuisine (first one before comma)
df['Primary_Cuisine'] = df['Cuisines'].str.split(',').str[0].str.strip()

# Show transformation
print("Transformation examples:")
sample_df = df[df['Cuisines'].notna()][['Cuisines', 'Primary_Cuisine']].head(10)
print(sample_df.to_string(index=False))
print()

# ============================================================================
# STEP 5: ANALYZE PRIMARY CUISINE DISTRIBUTION
# ============================================================================

print("=" * 60)
print("PRIMARY CUISINE DISTRIBUTION")
print("=" * 60)
print()

# Remove missing values
df_clean = df[df['Primary_Cuisine'].notna()].copy()

# Count cuisines
cuisine_counts = df_clean['Primary_Cuisine'].value_counts()

print(f"Total unique cuisines: {len(cuisine_counts)}")
print()

print("Top 20 Most Common Cuisines:")
print(cuisine_counts.head(20))
print()

# ============================================================================
# STEP 6: THE PROBLEM - TOO MANY RARE CUISINES!
# ============================================================================

print("=" * 60)
print("THE PROBLEM: LONG TAIL DISTRIBUTION")
print("=" * 60)
print()

# Check distribution
cuisines_with_1_restaurant = (cuisine_counts == 1).sum()
cuisines_with_less_than_10 = (cuisine_counts < 10).sum()

print(f"Cuisines with only 1 restaurant: {cuisines_with_1_restaurant}")
print(f"Cuisines with less than 10 restaurants: {cuisines_with_less_than_10}")
print(f"Total unique cuisines: {len(cuisine_counts)}")
print()

print("Problem: Too many rare cuisines makes classification hard!")
print("Solution: Focus on TOP cuisines with enough samples")
print()

# ============================================================================
# STEP 7: FILTER TO TOP CUISINES
# ============================================================================

print("=" * 60)
print("SOLUTION: FOCUS ON TOP 15 CUISINES")
print("=" * 60)
print()

# Keep only top 15 cuisines
top_n = 15
top_cuisines = cuisine_counts.head(top_n).index.tolist()

print(f"Selected top {top_n} cuisines:")
for i, cuisine in enumerate(top_cuisines, 1):
    count = cuisine_counts[cuisine]
    percentage = (count / len(df_clean)) * 100
    print(f"{i:2}. {cuisine:25} - {count:4} restaurants ({percentage:5.2f}%)")
print()

# Filter dataset
df_filtered = df_clean[df_clean['Primary_Cuisine'].isin(top_cuisines)].copy()

print(f"Original dataset: {len(df)} restaurants")
print(f"After removing missing cuisines: {len(df_clean)} restaurants")
print(f"After filtering to top {top_n}: {len(df_filtered)} restaurants")
print(f"Retained: {(len(df_filtered)/len(df)*100):.1f}% of original data")
print()

# ============================================================================
# STEP 8: CLASS BALANCE ANALYSIS
# ============================================================================

print("=" * 60)
print("CLASS BALANCE ANALYSIS")
print("=" * 60)
print()

filtered_counts = df_filtered['Primary_Cuisine'].value_counts()

print("Class distribution:")
for cuisine in top_cuisines:
    count = filtered_counts[cuisine]
    percentage = (count / len(df_filtered)) * 100
    bar = '█' * int(percentage)
    print(f"{cuisine:25} {bar} {count:4} ({percentage:5.2f}%)")
print()

# Check if imbalanced
max_count = filtered_counts.max()
min_count = filtered_counts.min()
imbalance_ratio = max_count / min_count

print(f"Imbalance Ratio: {imbalance_ratio:.2f}")
if imbalance_ratio > 3:
    print("⚠️  Classes are IMBALANCED! We'll need to handle this.")
else:
    print("✅ Classes are reasonably balanced.")
print()

# ============================================================================
# STEP 9: VISUALIZATIONS
# ============================================================================

print("=" * 60)
print("CREATING VISUALIZATIONS")
print("=" * 60)
print()

# Create figure with 2 subplots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Top 15 Cuisines Bar Chart
axes[0].barh(filtered_counts.index, filtered_counts.values, color='steelblue', edgecolor='black')
axes[0].set_xlabel('Number of Restaurants', fontsize=12)
axes[0].set_ylabel('Cuisine Type', fontsize=12)
axes[0].set_title(f'Top {top_n} Cuisines Distribution', fontsize=14, fontweight='bold')
axes[0].invert_yaxis()  # Highest at top

# Add value labels
for i, (cuisine, count) in enumerate(filtered_counts.items()):
    axes[0].text(count + 5, i, str(count), va='center', fontsize=10)

# Plot 2: All Cuisines Long Tail
all_cuisine_counts = df_clean['Primary_Cuisine'].value_counts()
axes[1].plot(range(1, len(all_cuisine_counts) + 1), all_cuisine_counts.values, 
             color='darkred', linewidth=2)
axes[1].axvline(x=top_n, color='green', linestyle='--', linewidth=2, 
                label=f'Top {top_n} cutoff')
axes[1].set_xlabel('Cuisine Rank', fontsize=12)
axes[1].set_ylabel('Number of Restaurants', fontsize=12)
axes[1].set_title('Long Tail Distribution (All Cuisines)', fontsize=14, fontweight='bold')
axes[1].set_yscale('log')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('cuisine_distribution.png', dpi=300, bbox_inches='tight')
print("✅ Saved: cuisine_distribution.png")
plt.show()

# ============================================================================
# STEP 10: SAVE CLEANED DATA
# ============================================================================

print()
print("=" * 60)
print("SAVING CLEANED DATA")
print("=" * 60)
print()

# Save filtered dataset for next step
df_filtered.to_csv('cuisine_data_clean.csv', index=False)
print("✅ Saved: cuisine_data_clean.csv")
print()

print("=" * 60)
print("EXPLORATION COMPLETE!")
print("=" * 60)
print()

print("📊 Summary:")
print(f"  - Total unique cuisines: {len(all_cuisine_counts)}")
print(f"  - Selected top cuisines: {top_n}")
print(f"  - Final dataset size: {len(df_filtered)} restaurants")
print(f"  - Ready for classification!")
print()

print("Next Step: Run 02_data_preprocessing.py")