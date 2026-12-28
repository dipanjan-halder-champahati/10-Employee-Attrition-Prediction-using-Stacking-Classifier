# Employee Attrition Prediction Using Ensemble Techniques

## Project Overview
Employee turnover incurs significant costs related to recruitment, onboarding, and loss of institutional knowledge. This project frames **Employee Attrition Prediction** as a supervised binary classification problem (`Attrition`: `Yes` = 1, `No` = 0) using tree-based ensemble methods to help organizations identify high-risk employees early and implement targeted retention strategies.

## Objectives
- Perform Exploratory Data Analysis (EDA) across demographic, workplace/tenure, satisfaction, and compensation attributes.
- Preprocess data cleanly without data leakage (drop static/identifier columns, encode categorical features, stratify train/test split, and fit `StandardScaler` only on the training set).
- Train and benchmark **GradientBoostingClassifier** alongside **RandomForestClassifier**, **AdaBoostClassifier**, and **XGBClassifier**.
- Evaluate all models using **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.

## Dataset Description
- **Source:** `dataset/HR_Employee_Attrition.csv`
- **Size:** 1,470 rows × 35 columns (0 missing values, 0 duplicate rows)
- **Target Variable:** `Attrition` (`Yes` / `No`, ~16.1% positive class)
- **Feature Groups:**
  - **Demographics:** `Age`, `Gender`, `MaritalStatus`, `Education`, `EducationField`, `DistanceFromHome`
  - **Workplace & Tenure:** `Department`, `JobRole`, `JobLevel`, `JobInvolvement`, `OverTime`, `BusinessTravel`, `TotalWorkingYears`, `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`, `YearsWithCurrManager`, `NumCompaniesWorked`
  - **Satisfaction Ratings:** `EnvironmentSatisfaction`, `JobSatisfaction`, `RelationshipSatisfaction`, `WorkLifeBalance`
  - **Financials & Compensation:** `MonthlyIncome`, `DailyRate`, `HourlyRate`, `MonthlyRate`, `PercentSalaryHike`, `PerformanceRating`, `StockOptionLevel`
  - **Static Identifiers (Dropped):** `EmployeeCount`, `EmployeeNumber`, `StandardHours`, `Over18`

## Repository Structure
```text
employee-attrition-prediction/
├── dataset/
│   └── HR_Employee_Attrition.csv
├── employee_attrition_prediction.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation & Usage
1. Navigate to the project directory:
   ```bash
   cd employee-attrition-prediction
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run `employee_attrition_prediction.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.

## Actual Results (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | 0.8469 | 0.5714 | 0.1702 | 0.2623 | **0.8096** |
| **Random Forest** | 0.8299 | 0.3636 | 0.0851 | 0.1379 | 0.8075 |
| **Gradient Boosting** | **0.8503** | **0.5882** | 0.2128 | 0.3125 | 0.8044 |
| **AdaBoost** | **0.8503** | 0.5789 | **0.2340** | **0.3333** | 0.7960 |

## Conclusion
- **XGBoost** achieved the highest **ROC-AUC (0.8096)**, while **Gradient Boosting** and **AdaBoost** tied for the highest **Accuracy (0.8503)**, with **Gradient Boosting** leading in **Precision (0.5882)** and **AdaBoost** leading in **Recall (0.2340)** and **F1-Score (0.3333)**.
- Key attrition drivers include **OverTime**, **MonthlyIncome**, **Age**, **YearsAtCompany**, and **StockOptionLevel**.
- Because the dataset is imbalanced (~16.1% attrition), threshold tuning or class-weighting can be applied in future work to further improve Recall for high-risk employee identification.
