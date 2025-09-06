**Name:** Ahsen  
**Surname:** Çakır  
**Email:** ahsencakir@hotmail.com

# Pusula Data Science Case Study - Medical Data Classification

## 📋 Project Overview

This project presents a comprehensive machine learning analysis of medical data for patient classification. The study focuses on predicting patient age categories based on various medical features including demographics, medical history, treatments, and clinical information.

## 📊 Dataset Description

The dataset contains **2,235 medical records** with the following features:
- **HastaNo**: Patient ID
- **Yas**: Age
- **Cinsiyet**: Gender
- **KanGrubu**: Blood Type
- **Uyruk**: Nationality
- **KronikHastalik**: Chronic Disease
- **Bolum**: Department
- **Alerji**: Allergy
- **Tanilar**: Diagnoses
- **TedaviAdi**: Treatment Name
- **TedaviSuresi**: Treatment Duration
- **UygulamaYerleri**: Application Locations
- **UygulamaSuresi**: Application Duration

## 🔬 Methodology

### 1. Data Preprocessing
- **Data Cleaning**: Removed 928 duplicate records, reducing dataset to 1,307 records
- **Missing Value Handling**: Applied appropriate imputation strategies for different data types
- **Feature Engineering**: Created age categories (0-18, 19-35, 36-50, 51-65, 66+)
- **Categorical Encoding**: Used LabelEncoder for all categorical variables
- **Data Normalization**: Applied MinMaxScaler for feature scaling

### 2. Feature Selection
Implemented three different feature selection methods:
- **SelectKBest**: Statistical feature selection using f_classif
- **RFE (Recursive Feature Elimination)**: Wrapper method with Logistic Regression
- **Mutual Information**: Information-theoretic feature selection

**Selected Features (Top 5):**
1. Yas (Age) - Most important feature
2. Bolum (Department)
3. Uyruk (Nationality)
4. UygulamaYerleri (Application Locations)
5. Tanilar (Diagnoses)

### 3. Model Training & Evaluation
Trained and compared four different machine learning algorithms:
- **Logistic Regression**: Linear classification with balanced class weights
- **Decision Tree**: Non-parametric tree-based classification
- **Random Forest**: Ensemble method with 100 trees
- **SVM (Support Vector Machine)**: RBF kernel with balanced class weights

### 4. Cross-Validation & Overfitting Analysis
- Applied 5-fold cross-validation to all models
- Conducted comprehensive overfitting analysis
- Selected best model based on CV performance and overfitting metrics

## 📈 Results

### Best Performing Model
**SVM with SelectKBest feature selection**
- **Cross-Validation Score**: 87.46%
- **CV Standard Deviation**: 1.53%
- **Overfitting Level**: Mild (1/4 criteria)
- **AUC Score**: 99.59%

### Model Performance Comparison
| Model | CV Score | CV Std | Overfitting | AUC | Precision | Recall | F1-Score |
|-------|----------|--------|-------------|-----|-----------|--------|----------|
| **SVM** | **87.46%** | **1.53%** | **Mild** | **99.59%** | **90.31%** | **89.57%** | **89.65%** |
| Logistic Regression | 74.74% | 4.98% | None | 95.41% | 80.60% | 77.99% | 78.35% |
| Decision Tree | 100.00% | 0.00% | Severe | 100.00% | 100.00% | 100.00% | 100.00% |
| Random Forest | 99.90% | 0.19% | Severe | 100.00% | 100.00% | 100.00% | 100.00% |

### Key Findings
1. **Age is the most predictive feature** for patient classification
2. **SVM model provides the best balance** between performance and generalization
3. **Tree-based models show severe overfitting** despite perfect training scores
4. **Feature selection significantly improves** model interpretability

## 📁 Project Structure

```
PusulaCASE/
├── README.md                           # This file
├── pusula_case_study.ipynb            # Main analysis notebook
├── requirements.txt                    # Python dependencies
├── model/
│   └── model_SVM_SelectKBest_BEST_CV.pkl  # Trained best model
├── Talent_Academy_Case_DT_2025.xlsx   # Original dataset
└── Pusula_Intern_Data_Science_2025.pdf # Project requirements
```

## 🚀 Installation & Usage

### Prerequisites
- Python 3.7+
- Jupyter Notebook
- Required Python packages (see requirements.txt)

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ahsencakir/Pusula_Ahsen_Çakır.git
   cd Pusula_Ahsen_Çakır
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the analysis:**
   ```bash
   jupyter notebook pusula_case_study.ipynb
   ```

4. **Load the trained model:**
   ```python
   import pickle
   
   with open('model/model_SVM_SelectKBest_BEST_CV.pkl', 'rb') as f:
       model_data = pickle.load(f)
   
   model = model_data['model']
   feature_names = model_data['feature_names']
   ```

## 💻 Model Usage Example

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import pickle

# Load the trained model
with open('model/model_SVM_SelectKBest_BEST_CV.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
feature_names = model_data['feature_names']

# Prepare new data (example)
new_data = pd.DataFrame({
    'Yas': [45],
    'Bolum': [2],
    'Uyruk': [1],
    'UygulamaYerleri': [3],
    'Tanilar': [5]
})

# Make prediction
prediction = model.predict(new_data[feature_names])
print(f"Predicted age category: {prediction[0]}")
```

## 🔧 Technical Details

### Data Preprocessing Pipeline
1. **Duplicate Removal**: 928 duplicates identified and removed
2. **Missing Value Imputation**: 
   - Numerical: Median imputation
   - Categorical: Mode imputation
3. **Feature Encoding**: LabelEncoder for all categorical variables
4. **Normalization**: MinMaxScaler (0-1 range)

### Model Configuration
- **Train-Test Split**: 80-20 split with random_state=42
- **Cross-Validation**: 5-fold CV for robust evaluation
- **Class Balancing**: Applied to handle imbalanced classes
- **Feature Scaling**: MinMax normalization for all features

### Performance Metrics
- **Accuracy**: Overall classification accuracy
- **Precision**: Weighted average precision
- **Recall**: Weighted average recall
- **F1-Score**: Weighted average F1-score
- **AUC**: Area Under the ROC Curve
- **Cross-Validation**: 5-fold CV for generalization assessment

## 📊 Detailed Analysis Results

### Feature Selection Analysis
Three feature selection methods were evaluated:

#### SelectKBest (Statistical Method)
**Top 5 Features by F-Score:**
1. Yas (Age): 2460.70
2. Bolum (Department): 18.78
3. Uyruk (Nationality): 11.56
4. UygulamaYerleri (Application Locations): 11.46
5. Tanilar (Diagnoses): 5.65

#### RFE (Recursive Feature Elimination)
**Top 5 Features by Ranking:**
1. Yas (Age): Ranking 1
2. Uyruk (Nationality): Ranking 1
3. Bolum (Department): Ranking 1
4. TedaviAdi (Treatment Name): Ranking 1
5. UygulamaYerleri (Application Locations): Ranking 1

#### Mutual Information
**Top 5 Features by MI Score:**
1. Yas (Age): 1.37
2. Tanilar (Diagnoses): 0.44
3. TedaviAdi (Treatment Name): 0.39
4. KronikHastalik (Chronic Disease): 0.38
5. UygulamaYerleri (Application Locations): 0.12

### Overfitting Analysis
- **Severe Overfitting Models**: Decision Tree and Random Forest (100% training accuracy)
- **Optimal Model**: SVM selected due to high performance (87.46%) with minimal overfitting
- **Risk Factors**: CV score > 95%, CV std < 0.01, minimal min-max difference

## 🎯 Business Implications

### Clinical Decision Support
1. **Age-Based Risk Stratification**: Model can assist in patient risk assessment
2. **Resource Allocation**: Department-based predictions for resource planning
3. **Treatment Planning**: Nationality and location factors for personalized care

### Model Interpretability
1. **Feature Importance**: Age is the primary predictor
2. **Clinical Relevance**: Department and diagnosis factors align with medical practice
3. **Actionable Insights**: Clear feature rankings for clinical decision-making

## ⚠️ Limitations & Challenges

### Data Limitations
1. **Missing Data**: Significant missing values in key features (26.4% in KronikHastalik)
2. **Data Quality**: Some inconsistencies in categorical encoding
3. **Sample Size**: Reduced from 2,235 to 1,307 after cleaning

### Model Limitations
1. **Overfitting Risk**: Tree-based models show severe overfitting
2. **Feature Dependencies**: Some features may be correlated
3. **Temporal Aspects**: No time-series analysis included

## 🔮 Future Work

1. **Feature Engineering**: Explore additional derived features
2. **Model Ensemble**: Combine multiple models for improved performance
3. **Hyperparameter Tuning**: Optimize model parameters using grid search
4. **Real-time Prediction**: Develop API for real-time patient classification
5. **Interpretability**: Implement SHAP values for model explainability

## 📋 Requirements

### Python Dependencies
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
openpyxl>=3.0.0
```

## 🏆 Conclusions

This study successfully demonstrates the application of machine learning techniques to medical data classification. The SVM model with SelectKBest feature selection provides the optimal balance between performance and generalization, achieving 87.46% cross-validation accuracy with minimal overfitting.

The analysis reveals that age is the most predictive feature for patient classification, followed by department, nationality, application locations, and diagnoses. This finding has practical implications for medical decision-making and patient care optimization.

### Key Achievements
- **Robust Model**: SVM provides reliable predictions with 87.46% accuracy
- **Feature Insights**: Age is the primary predictor across all methods
- **Clinical Relevance**: Results align with medical practice expectations
- **Technical Excellence**: Comprehensive evaluation methodology with overfitting analysis

### Impact
The developed model can significantly improve clinical decision-making by providing data-driven insights for patient classification and risk assessment. The clear feature importance rankings offer actionable insights for healthcare professionals.

---

**Contact Information:**
- **Name:** Ahsen
- **Surname:** Çakır  
- **Email:** ahsencakir@hotmail.com
- **GitHub Repository:** `Pusula_Ahsen_Çakır`

*This project was completed as part of the Pusula Data Science Internship Program 2025.*
