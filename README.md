# 🏥 Medical Insurance Cost Prediction

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![Machine Learning](https://img.shields.io/badge/Model-Regression-green)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle-blueviolet)

An end-to-end Machine Learning solution and interactive web dashboard for predicting personal annual medical insurance charges (`charges`) based on individual demographic, health, and lifestyle attributes. Built with **Streamlit** and **scikit-learn**.

---

## 📌 Problem Statement

Medical insurance costs vary significantly across individuals based on demographic characteristics and lifestyle choices. Healthcare providers and insurance carriers need to understand **what factors drive these costs** to set accurate premiums, establish risk pools, design preventive wellness programs, and inform healthcare policy decisions.

This project builds and evaluates **4 regression models** — **Linear Regression**, **Polynomial Regression**, **Decision Tree**, and **Random Forest** — to predict annual medical insurance costs while quantifying the precise impact of each predictor (especially smoking status and BMI interaction).

---

## 📁 Project Structure

```text
Medical Insurance Cost Prediction/
├── Dataset/
│   └── insurance.csv                        # Raw dataset (1,338 records)
├── Notebook/
│   └── medical_insurance_cost_prediction.ipynb  # Full EDA and model training notebook
├── saved_models/
│   ├── linear_regression.pkl                # Trained Linear Regression model
│   ├── random_forest.pkl                    # Trained Random Forest model
│   ├── polynomial_regression.pkl            # Trained Polynomial Regression model
│   ├── decision_tree.pkl                    # Trained Decision Tree model
│   ├── scaler.pkl                           # Fitted StandardScaler
│   ├── feature_cols.pkl                     # Saved feature column ordering
│   └── metrics.pkl                          # Model evaluation metrics cache
├── .streamlit/
│   └── config.toml                          # Streamlit theme & server config
├── .gitignore                               # Git ignore configuration
├── streamlit_app.py                         # Streamlit web application
├── CODE_EXPLANATION.md                      # In-depth technical code explanation document
├── generate_notebook.py                     # Automated notebook generation script
└── README.md                                # Project documentation (this file)
```

---

## 📊 Dataset Overview

**Source:** [Kaggle - Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) by Miri Choi

| Feature | Data Type | Description |
|---|---|---|
| `age` | `int64` | Primary beneficiary age |
| `sex` | `object` | Insurance contractor gender (`male`, `female`) |
| `bmi` | `float64` | Body Mass Index ($kg/m^2$) |
| `children` | `int64` | Number of dependents covered by insurance |
| `smoker` | `object` | Smoking status (`yes`, `no`) |
| `region` | `object` | US geographic region (`northwest`, `southeast`, `southwest`, `northeast`) |
| `charges` | `float64` | Annual medical insurance charges (USD) — **Target Variable** |

* **Total Records:** 1,338
* **Data Hygiene:** 1 duplicate entry removed; 0 missing values across all columns.
* **Engineered Features:** One-hot encoding for categorical variables (`sex`, `smoker`, `region`), BMI categorization (`underweight`, `normal`, `overweight`, `obese`), and `smoker_bmi_interaction`.

---

## ⚙️ Methodology & Modeling

### 1. Data Preprocessing & Feature Engineering
- **Categorical Standardization:** Converted all string categoricals to lowercase and trimmed whitespace.
- **One-Hot Encoding:** Encoded nominal features (`sex`, `smoker`, `region`) using binary flags with `drop_first=True`.
- **BMI Categorization:** Stratified BMI into standard clinical ranges (<18.5, 18.5–25, 25–30, $\ge$30).
- **Interaction Effects:** Formulated `smoker_bmi_interaction = smoker_yes × bmi` to capture compounding non-linear cost escalation.
- **Feature Scaling:** Applied `StandardScaler` to ensure zero mean and unit variance for distance-sensitive linear models.

### 2. Evaluated Models
1. **Linear Regression (Baseline):** Interpretable ordinary least squares model with standardized features.
2. **Random Forest Regressor:** Ensemble of 100 decision trees (`max_depth=10`).
3. **Polynomial Regression (Degree=2):** Captures second-order feature interactions.
4. **Decision Tree Regressor:** Non-parametric tree model constrained with `max_depth=5`.

---

## 📈 Evaluation Metrics & Performance

Evaluated on an 80/20 train-test split (`random_state=42`):

| Model | $R^2$ Score | MAE ($) | RMSE ($) |
|---|---|---|---|
| **Random Forest** | **0.9267** | **$2,093.83** | **$3,619.40** |
| Polynomial Regression (Deg 2) | 0.8812 | $2,786.72 | $4,672.93 |
| Linear Regression | 0.8868 | $2,813.07 | $4,560.55 |
| Decision Tree | 0.8659 | $2,709.68 | $4,965.73 |

> 🏆 **Best Model:** **Random Forest** achieves the highest $R^2$ (0.9267) and lowest error metrics, making it the most accurate predictor for this dataset.

---

## 🔍 Key Insights & Business Impact

1. **Smoking is the Primary Cost Driver:** Smoking status accounts for the vast majority of variance in predicted annual charges. The `smoker_yes` feature has the largest coefficient across all models.
2. **Compounding BMI × Smoker Risk:** Non-smokers experience slight charge increases with higher BMI, whereas smokers experience exponential cost acceleration as BMI rises.
3. **Age & Family Size:** Charges scale steadily with age (~$250/year increase). Additional dependents modestly raise baseline coverage cost.
4. **Actionable Recommendations for Insurers:**
   - Offer targeted smoking cessation incentives coupled with weight management programs.
   - Restructure risk tiering based on interaction effects rather than treating smoking and BMI in isolation.

---

## 🖥️ Web Dashboard Application (`streamlit_app.py`)

The project features a full **Streamlit** web application that serves as an interactive prediction portal and analytical workspace.

### Key Web App Features
- **Real-Time Cost Calculator:** Enter age, BMI, sex, smoker status, dependents, and region to get instant prediction estimates across all 4 models.
- **Model Comparison:** Side-by-side comparison of R², MAE, and RMSE metrics with best-model highlighting.
- **Interactive Analytics:** View EDA visualizations (distribution charts, smoker impact, regional variations, correlation heatmaps) and model performance plots directly in the browser.
- **4 Tabbed Layout:**
  - 🏠 **Predictor** — Input form + metrics dashboard
  - 📊 **EDA** — 6 exploratory data analysis plots
  - 📈 **Model Performance** — 5 performance comparison charts with stat summaries
  - ℹ️ **About** — Project info, methodology, tech stack

### Screenshots

| Predictor Tab | EDA Tab | Performance Tab |
|---|---|---|
| Form inputs, model selector, live prediction, and metrics table | 6 distribution & relationship plots | 5 model comparison charts with stat cards |

---

## 🚀 Getting Started & Installation

### Prerequisites
* Python 3.9 or higher (Python 3.12 recommended)
* `pip` package manager

### 1. Clone Repository & Setup Environment
```bash
# Clone the repository
git clone <repository-url>
cd "Medical Insurnace cost prediction"

# Create a virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
```

### 2. Install Required Packages
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Web Application
```bash
streamlit run streamlit_app.py
```
Your browser will open automatically. If not, navigate to:
```text
http://localhost:8501
```

### 4. Run the Jupyter Notebook
```bash
jupyter notebook Notebook/medical_insurance_cost_prediction.ipynb
```

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push this repository to **GitHub**
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Click **"Deploy an app"** → connect your GitHub repo
4. Set **Main file path** to `streamlit_app.py`
5. Click **Deploy** 🚀

Streamlit Cloud automatically installs dependencies from `requirements.txt` and serves your app at a public URL.

---

## 📄 License & Attribution

* **Dataset:** Kaggle Medical Cost Personal Dataset by [Miri Choi](https://www.kaggle.com/datasets/mirichoi0218/insurance)
* **License:** MIT License
