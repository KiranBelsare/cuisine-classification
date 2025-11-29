# Cuisine Classification - A Learning Project

Machine Learning project classifying restaurant cuisine types - **demonstrating the critical importance of feature selection**.

## 🎯 Project Overview

Built and compared three ML classification models (Logistic Regression, Random Forest, Naive Bayes) to predict restaurant cuisine types using operational features. **Achieved 21% accuracy with Random Forest**, revealing that operational features (price, ratings, votes) are insufficient for cuisine classification.

## 📊 Dataset

- **Original Records:** 9,551 restaurants
- **After Cleaning:** 7,943 restaurants
- **Features:** 7 operational features
- **Target:** 15 cuisine types (North Indian, Chinese, Italian, etc.)
- **Challenge:** Severe class imbalance (37% North Indian, 2% Desserts)

## 🏆 Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** | **21.02%** | **0.3496** | **0.2102** | **0.2044** |
| Logistic Regression | 14.98% | 0.3153 | 0.1498 | 0.1191 |
| Naive Bayes | 12.27% | 0.2087 | 0.1227 | 0.1247 |

## 🔍 Key Findings & Learnings

### Why 21% Accuracy?

**Root Cause:** Operational features don't capture cuisine identity.

#### Features Used (Insufficient):
- ❌ Average Cost for Two (30% importance)
- ❌ Votes (28% importance)  
- ❌ Aggregate rating (21% importance)
- ❌ Price range, Country Code, Services

**Problem:** You can't tell if a restaurant is Italian or Chinese from its price alone!

#### Per-Cuisine Performance:
```
Best Predicted:
- American: 40% precision (expensive → distinctive)
- Continental: 19% precision
- Pizza: 25% precision

Worst Predicted:
- Chinese: 6% F1-score (overlaps with others)
- Mughlai: 11% F1-score
- Fast Food: 12% F1-score
```

### What Would Improve This?

**Features Needed (Not Used):**
1. ✅ **Restaurant Name** - "Pizza Hut" clearly indicates Pizza
2. ✅ **Menu Items** - "Biryani, Tandoori" → North Indian
3. ✅ **Location Keywords** - "Chinatown" → Chinese
4. ✅ **Review Text** - Customer mentions of cuisine

**Expected Improvement:** 60-80% accuracy with text features

## 🛠️ Technical Implementation

### Challenges Addressed:
1. **Severe Class Imbalance (19.95:1 ratio)**
   - Solution: Computed class weights (Desserts: 3.56x, North Indian: 0.18x)
   - Result: Model attempted all classes, not just majority

2. **Multi-class Classification (15 classes)**
   - Solution: Used stratified train/test split
   - Result: Maintained distribution across splits

3. **Multiple Cuisines per Restaurant**
   - Solution: Extracted primary (first) cuisine
   - Result: Clean single-label classification

## 🎓 Learning Outcomes

### What This Project Demonstrated:

1. **Feature Selection is Critical**
   - Wrong features → Poor performance, regardless of model complexity
   - Domain knowledge > Model sophistication

2. **Class Imbalance Handling**
   - Successfully implemented class weights
   - Prevented majority-class bias

3. **Model Comparison**
   - Random Forest outperformed despite low absolute accuracy
   - Ensemble methods still superior for complex patterns

4. **Evaluation Beyond Accuracy**
   - Used F1-score for imbalanced data
   - Per-class metrics revealed model behavior

## 🚀 Tech Stack

- **Python 3.x**
- **Libraries:** pandas, numpy, scikit-learn, matplotlib, seaborn

## 📁 Project Structure
```
cuisine-classification/
├── README.md
├── requirements.txt
├── data/
│   └── restaurant_data.csv
├── src/
│   ├── 01_data_exploration.py
│   ├── 02_data_preprocessing.py
│   └── 03_model_training.py
└── visualizations/
    ├── cuisine_distribution.png
    ├── confusion_matrix.png
    ├── model_performance.png
    └── feature_importance.png
```

## 💡 Future Improvements

### To Reach 70-80% Accuracy:

1. **Add Text Features:**
   ```python
   # Restaurant name encoding
   from sklearn.feature_extraction.text import TfidfVectorizer
   
   # Extract keywords like "Pizza", "Chinese", "Cafe"
   tfidf = TfidfVectorizer(max_features=100)
   name_features = tfidf.fit_transform(df['Restaurant Name'])
   ```

2. **Location Features:**
   - City encoding (Delhi → North Indian likely)
   - Neighborhood analysis

3. **Advanced Models:**
   - XGBoost with text + numerical features
   - Neural networks with embeddings

## 🎯 Key Takeaway

> "This project taught me that in machine learning, **choosing the right features matters more than choosing the right algorithm**. Operational features achieved only 21% accuracy because they don't capture what makes cuisines distinct. A real solution would require text analysis of names, menus, and reviews - demonstrating why feature engineering and domain knowledge are critical ML skills."

## 👨‍💻 Author

**Kiran Belsare**
- Email: kirabel.998@gmail.com
- LinkedIn: www.linkedin.com/in/kiran-belsare-a6b46128b
- GitHub: https://github.com/KiranBelsare

## 📄 License

MIT License

## 🙏 Acknowledgments

- Cognifyz Technologies - Internship opportunity
- Learning that failure teaches more than success!