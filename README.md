# EmployeeTurnover

Supervised Machine Learning project predicting employee attrition for **TalentCore Pvt. Ltd.** using Logistic Regression, feature standardization, and L1/L2 regularization in Python and Scikit-Learn.

---

## Problem Statement

**TalentCore Pvt. Ltd.**, a multinational company, has been experiencing a rising number of employee resignations—leading to increased recruitment costs, project delays, and loss of skilled talent.

The HR department needs an intelligent ML system capable of predicting whether an employee is likely to leave the company based on job satisfaction, compensation, age, work-life balance, training hours, bonuses, and related workplace factors.

### Project Objectives
1. Build a baseline **Logistic Regression** classification model.
2. Improve model generalization and handle correlated engineered features using **L1 (Lasso)** and **L2 (Ridge)** regularization.
3. Compare model performances across key classification metrics and recommend the best model for deployment.

---

## Dataset Overview

The dataset captures corporate employee metrics across **15 input features** and **1 binary target variable** (`Employee_Turnover`):

| Feature | Description |
| :--- | :--- |
| `Job_Satisfaction` | Level of satisfaction with the job |
| `Performance_Rating` | Employee performance evaluation score |
| `Years_At_Company` | Total tenure at the company (in years) |
| `Work_Life_Balance` | Score measuring balance between work and personal life |
| `Distance_From_Home` | Distance between residence and workplace |
| `Monthly_Income` | Monthly salary |
| `Education_Level` | Qualification level |
| `Age` | Age of the employee |
| `Num_Companies_Worked` | Number of previous employers |
| `Employee_Role` | Encoded job role |
| `Annual_Bonus` | Annual bonus received |
| `Training_Hours` | Total training hours attended |
| `Department` | Encoded department |
| `Annual_Bonus_Squared` | Engineered polynomial feature ($\text{Annual\_Bonus}^2$) |
| `Annual_Bonus_Training_Hours_Interaction` | Interaction term ($\text{Annual\_Bonus} \times \text{Training\_Hours}$) |
| **`Employee_Turnover` (Target)** | **`1` = Employee Left, `0` = Stayed** |

---

## Methodology & Workflow

1. **Exploratory Data Analysis & Validation:** Inspected data types, distributions, and missing values (`0` null entries across all columns).
2. **Train-Test Split:** Partitioned data into training (`80%`) and testing (`20%`) sets.
3. **Feature Standardization:** Applied `StandardScaler` (fitted strictly on `X_train` to prevent data leakage) so features with large magnitudes (such as `Monthly_Income` and `Annual_Bonus_Squared`) are on the same scale prior to regularization.
4. **Modeling & Regularization:**
   * **Baseline Logistic Regression**
   * **Ridge Logistic Regression (L2 Penalty, `l1_ratio=0`):** Shrinks weights smoothly across correlated features.
   * **Lasso Logistic Regression (L1 Penalty, `l1_ratio=1`):** Performs embedded feature selection by driving redundant weights to zero.

---

## Results & Recommendation

* **Baseline / Ridge Performance:** Achieved **85.8% Accuracy** and **87.2% Precision** on unseen test data.
* **Recommended Model — Lasso (L1) Logistic Regression:** Selected as the best model due to higher overall **accuracy** and **precision**, effectively mitigating multicollinearity introduced by the engineered polynomial and interaction terms (`Annual_Bonus_Squared` and `Annual_Bonus_Training_Hours_Interaction`).

---

## Tech Stack & Setup

* **Language:** Python 3
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `seaborn`
* **Environment:** JupyterLab

### How to Run Locally
```bash
git clone [https://github.com/Rupayan24/EmployeeTurnover.git](https://github.com/Rupayan24/EmployeeTurnover.git)
cd EmployeeTurnover
jupyter lab
