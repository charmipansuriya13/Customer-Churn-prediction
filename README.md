# 📊 Customer Churn Prediction Using Machine Learning

## 📌 Project Overview

Customer Churn Prediction is a Machine Learning classification project that predicts whether a telecom customer is likely to leave or continue using the company's services.

The project analyses customer demographics, telecom partners, service usage behaviour, registration details and other customer-related attributes to identify potential churn patterns.

Multiple Machine Learning algorithms are implemented, evaluated and compared to identify the most suitable model for predicting customer churn.

The final selected model is **Tuned Logistic Regression**, which is saved and integrated into a Streamlit web application for customer churn prediction.

## 🎯 Project Objectives

- Analyse customer information and telecom usage behaviour.
- Identify factors influencing customer churn.
- Predict whether a customer will stay or leave.
- Handle missing values, negative values and categorical features.
- Perform Exploratory Data Analysis (EDA).
- Implement and compare multiple classification algorithms.
- Handle class imbalance using SMOTE.
- Optimize model performance using hyperparameter tuning.
- Develop an interactive web application for churn prediction.

## 📂 Dataset Information

The project uses a telecom customer churn dataset containing customer information and service usage details.

| Dataset Details | Information |
|---|---|
| Total Records | 243,553 |
| Total Original Features | 14 |
| Target Variable | Churn |
| Learning Type | Supervised Learning |
| Problem Type | Binary Classification |

### Target Variable Distribution

| Customer Status | Records | Percentage |
|---|---:|---:|
| No Churn (0) | 194,726 | 79.95% |
| Churn (1) | 48,827 | 20.05% |
| **Total** | **243,553** | **100%** |

### Important Features

- Customer ID
- Telecom Partner
- Gender
- Age
- State and City
- Number of Dependents
- Estimated Salary
- Calls Made
- SMS Sent
- Data Used
- Date of Registration
- Churn Status

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- XGBoost
- Joblib
- Streamlit
- MySQL

## 🔄 Project Workflow

### 1. Data Collection
- Connected to the MySQL database.
- Retrieved telecom customer information.
- Exported the dataset into Excel format for analysis.

### 2. Data Understanding
- Analysed dataset dimensions and data types.
- Checked missing values and duplicate records.
- Examined numerical and categorical features.
- Analysed the distribution of the target variable.

### 3. Data Preprocessing
- Checked missing values and duplicate records.
- Removed unnecessary columns such as customer ID and pincode.
- Removed unreliable geographical features such as state and city.
- Replaced negative usage values with NaN.
- Filled invalid usage values using median imputation.
- Converted registration dates into datetime format.
- Applied categorical encoding.

### 4. Feature Engineering
Created useful features from the registration date:
- Registration Year
- Registration Month
- Registration Quarter

Removed the original registration date and unnecessary registration day feature.

### 5. Exploratory Data Analysis (EDA)

Performed three types of analysis:

**Univariate Analysis**
- Analysed individual feature distributions.
- Examined customer age, salary and usage patterns.
- Identified the churn percentage.

**Bivariate Analysis**
- Compared numerical features with churn status.
- Analysed gender-wise and telecom partner-wise churn.
- Studied relationships between customer attributes and churn.

**Multivariate Analysis**
- Analysed relationships between multiple customer features.
- Examined age groups, calls, SMS, data usage and churn behaviour.

### 6. Feature Encoding
- Applied binary mapping for gender.
- Used One-Hot Encoding for telecom partners.

### 7. Train-Test Split
- Training Data: 80%
- Testing Data: 20%
- Random State: 42
- Stratified sampling to maintain class distribution.

### 8. Feature Scaling
Applied StandardScaler to numerical features to bring them onto a comparable scale.

### 9. Class Imbalance Handling
Applied **SMOTE (Synthetic Minority Over-sampling Technique)** to balance the training dataset.

The testing dataset was kept unchanged to ensure proper model evaluation.

### 10. Model Building

Implemented six Machine Learning algorithms:

1. Logistic Regression
2. K-Nearest Neighbours (KNN)
3. Support Vector Machine (SVM)
4. Decision Tree Classifier
5. Random Forest Classifier
6. XGBoost Classifier

### 11. Model Evaluation

Evaluated the models using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

### 12. Hyperparameter Tuning

Applied RandomizedSearchCV with 3-fold cross-validation to optimize:

- Logistic Regression
- Support Vector Machine (SVM)

The F1-score was used as the primary optimization metric.

### 13. Model Selection

Selected Tuned Logistic Regression as the final model because:

- Its performance was almost identical to SVM.
- It supports probability predictions using `predict_proba()`.
- It is suitable for displaying customer churn probabilities in the web application.

### 14. Model Deployment

Saved the following files using Joblib:

- `churn_model.pkl` – Trained Logistic Regression model.
- `churn_scaler.pkl` – StandardScaler object.
- `churn_features.pkl` – Feature names and scaling information.

Developed a Streamlit application for customer churn prediction.

## 📈 Model Performance Comparison

### Initial Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 56.02% | 20.19% | 40.41% | 0.2692 |
| SVM | 56.02% | 20.18% | 40.41% | 0.2692 |
| KNN | 54.44% | 19.66% | 41.22% | 0.2662 |
| Random Forest | 68.87% | 20.51% | 19.22% | 0.1984 |
| Decision Tree | 79.84% | 17.86% | 0.15% | 0.0030 |
| XGBoost | 79.95% | 0.00% | 0.00% | 0.0000 |

### Tuned Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 51.05% | 20.35% | 49.46% | 0.2883 |
| SVM | 51.05% | 20.35% | 49.47% | 0.2884 |

**Final Model: Tuned Logistic Regression**

The tuned Logistic Regression model achieved an F1-score of approximately 0.2883.

Although the model's predictive performance is limited, it provides probability predictions and was selected for deployment.

## ⚠️ Challenges Faced

1. **Class Imbalance:** The dataset contained approximately 80% non-churn and 20% churn customers. SMOTE was applied to balance the training data.

2. **Weak Feature Relationships:** EDA showed that most customer features had weak relationships with churn.

3. **Low Predictive Performance:** Several algorithms achieved high accuracy but failed to identify churn customers effectively.

4. **Dataset Quality:** The dataset appeared to contain randomly generated information, limiting the ability of models to learn meaningful churn patterns.

5. **Model Selection:** F1-score and recall were considered instead of relying only on accuracy.

## 🖥️ Web Application

The project includes a Streamlit-based web application for customer churn prediction.

**Main Features:**
- Enter customer information.
- Predict customer churn behaviour.
- Display churn prediction results.
- Estimate churn probability using the trained model.

## 🚀 How to Run the Project

### Step 1: Clone Repository

```bash
git clone https://github.com/charmipansuriya13/Customer-Churn-Prediction.git
```

### Step 2: Open Project Folder

```bash
cd Customer-Churn-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib streamlit openpyxl
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

### Step 5: Make Predictions

Open the Streamlit application in your browser, enter customer details and view the predicted churn status.

## 🔮 Future Improvements

- Use a larger and more realistic telecom customer dataset.
- Identify stronger customer behaviour patterns.
- Improve churn prediction performance.
- Apply advanced feature selection techniques.
- Experiment with ensemble learning algorithms.
- Improve churn probability estimation.
- Deploy the application on a cloud platform.

## 👩‍💻 Author

**Charmi Pansuriya**

GitHub: [@charmipansuriya13](https://github.com/charmipansuriya13)

## ⭐ Conclusion

This project demonstrates the application of Machine Learning in predicting customer churn in the telecommunication industry.

Six classification algorithms were implemented and compared. Hyperparameter tuning was performed on Logistic Regression and SVM to improve their performance.

Tuned Logistic Regression was selected as the final model and integrated into a Streamlit application.

The project also highlights the importance of dataset quality, class imbalance handling and appropriate evaluation metrics in developing reliable Machine Learning models.
