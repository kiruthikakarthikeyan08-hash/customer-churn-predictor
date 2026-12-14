# Customer Churn Predictor (Internship ML Project)

An end-to-end tabular machine learning project built with `pandas`, `scikit-learn`, `joblib`, and `Streamlit` on the Kaggle Customer Churn dataset.

## Concepts Practiced
1. **Exploratory Data Analysis (EDA):** Inspecting missing values, target balance, ID columns (`CustomerID`), and churn drivers.
2. **Leak-Free Preprocessing (`Pipeline` + `ColumnTransformer`):** Splitting data before fitting `SimpleImputer`, `StandardScaler`, and `OneHotEncoder`.
3. **Baseline Modeling & Beyond-Accuracy Metrics:** Evaluating Logistic Regression with Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
4. **Model Comparison, Overfitting & Cross-Validation:** Comparing Logistic Regression, Decision Trees, Random Forest, and HistGradientBoosting with 3-fold Stratified CV and feature importance.
5. **Model Serving & Distribution Shift Awareness:** Exporting the full pipeline with `joblib` and serving predictions in a Streamlit UI, while documenting train-to-test distribution shift.

## Project Structure
```text
AI project/
├── app.py                     # Interactive Streamlit web app
├── requirements.txt           # Python dependencies
├── artifacts/
│   ├── churn_pipeline.joblib  # Saved preprocessing + HistGradientBoosting pipeline
│   └── model_metadata.json    # Validation, test, and feature-importance metrics
├── data/
│   ├── customer_churn_dataset-training-master.csv
│   └── customer_churn_dataset-testing-master.csv
└── src/
    ├── step1_eda.py
    ├── step2_preprocess.py
    ├── step3_baseline.py
    ├── step4_compare_models.py
    └── step5_save_model.py
```

## How to Run
```powershell
pip install -r requirements.txt
python src/step1_eda.py
python src/step2_preprocess.py
python src/step3_baseline.py
python src/step4_compare_models.py
python src/step5_save_model.py
streamlit run app.py
```

## Verified Results Summary
* **Validation Split (88,167 rows):**
  * Logistic Regression: `89.34%` Accuracy (`0.9590` ROC-AUC)
  * Random Forest (`max_depth=14`): `99.54%` Accuracy (`1.0000` ROC-AUC)
  * HistGradientBoosting: `99.97%` Accuracy (`1.0000` ROC-AUC, `1.0000` 3-fold CV ROC-AUC)
* **Top Churn Drivers (Random Forest):** `Support Calls`, `Total Spend`, `Payment Delay`, `Age`, `Contract Length (Monthly)`.
* **Separate Kaggle Test File (64,374 rows):** `50.35%` Accuracy, `0.7330` ROC-AUC, `99.88%` Recall, `48.82%` Precision — highlighting **distribution shift** between the Kaggle train and test splits.
