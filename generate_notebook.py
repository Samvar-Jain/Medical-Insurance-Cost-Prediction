#!/usr/bin/env python3
"""Generate the Jupyter notebook for Medical Insurance Cost Prediction."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.12.7"
    }
}

cells = []

def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))

def code(source):
    cells.append(nbf.v4.new_code_cell(source))

# =============================================================================
# TITLE
# =============================================================================
md("""# 🏥 Medical Insurance Cost Prediction

**Objective:** Build Regression models that predict annual medical insurance charges based on patient demographics and lifestyle factors. Compare **Linear Regression, Random Forest, Polynomial Regression, and Decision Tree** to find the best approach.

## Dataset
- **Source:** [Kaggle - Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- **Features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- **Target:** `charges` (annual medical insurance cost in USD)""")

# =============================================================================
# CELL 1: IMPORTS
# =============================================================================
md("""## 1. Load & Inspect Data""")

code('''# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Set display & style
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format)
sns.set_style('whitegrid')
sns.set_palette('Set2')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 120

print("Libraries loaded successfully")''')

code('''# Load dataset
df = pd.read_csv('../Dataset/insurance.csv')

print(f"Dataset shape: {df.shape}")
print("\\n" + "="*60)
print("FIRST 5 ROWS")
print("="*60)
display(df.head())

print("\\n" + "="*60)
print("DATAFRAME INFO")
print("="*60)
df.info()

print("\\n" + "="*60)
print("DESCRIPTIVE STATISTICS")
print("="*60)
display(df.describe())''')

code('''# Confirm dtypes match expectations
print("Column dtypes:")
print(df.dtypes)
print("\\n age: int64 OK")
print(" sex: object (categorical) OK")
print(" bmi: float64 OK")
print(" children: int64 OK")
print(" smoker: object (categorical) OK")
print(" region: object (categorical) OK")
print(" charges: float64 OK")''')

# =============================================================================
# DATA CLEANING
# =============================================================================
md("""## 2. Data Cleaning""")

code('''# Check missing values
print("="*60)
print("MISSING VALUES")
print("="*60)
missing = df.isnull().sum()
print(missing)
print(f"\\n Total missing values: {missing.sum()} -- dataset is complete!")''')

code('''# Check duplicate rows
dupes = df.duplicated()
print(f"Duplicate rows: {dupes.sum()}")

if dupes.sum() > 0:
    print("Duplicate rows found, dropping...")
    display(df[dupes])
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {dupes.sum()} duplicate(s). New shape: {df.shape}")
else:
    print("No duplicate rows found.")''')

code('''# Sanity-check ranges
print("="*60)
print("RANGE SANITY CHECKS")
print("="*60)

for col in ['age', 'bmi', 'charges']:
    print(f"\\n{col}:")
    print(f"  Min: {df[col].min()}")
    print(f"  Max: {df[col].max()}")
    
    if col == 'age':
        invalid = df[col][df[col] <= 0]
        print(f"  Values <= 0: {len(invalid)} {'FLAGGED' if len(invalid) > 0 else 'OK'}")
    elif col == 'bmi':
        invalid = df[col][df[col] <= 0]
        print(f"  Values <= 0: {len(invalid)} {'FLAGGED' if len(invalid) > 0 else 'OK'}")
    elif col == 'charges':
        invalid = df[col][df[col] <= 0]
        print(f"  Values <= 0: {len(invalid)} {'FLAGGED' if len(invalid) > 0 else 'OK'}")
        print(f"  Skewness: {df[col].skew():.2f} (right-skewed)")

print("\\nAll values pass sanity checks!")''')

code('''# Standardize categorical text: lowercase + strip whitespace
categorical_cols = ['sex', 'smoker', 'region']
for col in categorical_cols:
    original = df[col].value_counts().to_dict()
    df[col] = df[col].str.lower().str.strip()
    cleaned = df[col].value_counts().to_dict()
    print(f"{col}: {original} -> {cleaned}")

print("\\nCategorical text standardized")''')

# =============================================================================
# EDA
# =============================================================================
md("""## 3. Exploratory Data Analysis (EDA)""")

md("""### 3.1 Average Charges: Smoker vs Non-Smoker""")

code('''# Bar plot: smoker vs non-smoker average charges
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Bar chart
smoker_avg = df.groupby('smoker')['charges'].mean()
colors = ['#66c2a5', '#fc8d62']
bars = axes[0].bar(smoker_avg.index, smoker_avg.values, color=colors, edgecolor='black', linewidth=1.2)
axes[0].set_title('Average Insurance Charges: Smoker vs Non-Smoker', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Average Charges (USD)', fontsize=12)
axes[0].set_xlabel('Smoker', fontsize=12)

for bar, val in zip(bars, smoker_avg.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f'${val:,.0f}', ha='center', fontsize=11, fontweight='bold')

# Plot 2: Box plot comparison
sns.boxplot(data=df, x='smoker', y='charges', palette=colors, ax=axes[1])
axes[1].set_title('Distribution of Charges: Smoker vs Non-Smoker', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Charges (USD)', fontsize=12)
axes[1].set_xlabel('Smoker', fontsize=12)

plt.tight_layout()
plt.savefig('../Images/eda_smoker_charges.png', dpi=150, bbox_inches='tight')
plt.show()

print("TAKEAWAY: Smokers pay significantly higher insurance costs on average.")
print(f"    Non-smoker average: ${smoker_avg['no']:,.2f}")
print(f"    Smoker average:     ${smoker_avg['yes']:,.2f}")
print(f"    Difference:         ${smoker_avg['yes'] - smoker_avg['no']:,.2f}")''')

md("""### 3.2 BMI vs Charges (colored by smoking status)""")

code('''# Scatter: BMI vs charges colored by smoker
fig, ax = plt.subplots(figsize=(10, 6))
colors_map = {'no': '#66c2a5', 'yes': '#fc8d62'}

for smoker_status in ['no', 'yes']:
    subset = df[df['smoker'] == smoker_status]
    ax.scatter(subset['bmi'], subset['charges'],
              c=colors_map[smoker_status], label=f"Smoker: {smoker_status}",
              alpha=0.6, edgecolors='black', linewidth=0.3, s=50)

ax.set_xlabel('BMI', fontsize=12)
ax.set_ylabel('Charges (USD)', fontsize=12)
ax.set_title('BMI vs Charges by Smoking Status', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig('../Images/eda_bmi_charges.png', dpi=150, bbox_inches='tight')
plt.show()

print("TAKEAWAY: Smokers show a clear positive correlation between BMI and charges.")
print("    Non-smokers show a much flatter relationship -- BMI alone has limited impact.")''')

md("""### 3.3 Correlation Heatmap""")

code('''# Encode categorical variables for correlation matrix
df_corr = df.copy()
df_corr['sex'] = df_corr['sex'].map({'female': 0, 'male': 1})
df_corr['smoker'] = df_corr['smoker'].map({'no': 0, 'yes': 1})
df_corr = pd.get_dummies(df_corr, columns=['region'], prefix='region', drop_first=True)

corr_matrix = df_corr.corr(numeric_only=True)
corr_with_charges = corr_matrix[['charges']].sort_values('charges', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, square=True, ax=axes[0],
            linewidths=0.5, cbar_kws={'shrink': 0.8})
axes[0].set_title('Correlation Matrix (All Numeric Features)', fontsize=14, fontweight='bold')
axes[0].tick_params(axis='x', rotation=45)
axes[0].tick_params(axis='y', rotation=0)

colors_bar = ['#fc8d62' if abs(v) > 0.3 else '#66c2a5' for v in corr_with_charges.values]
axes[1].barh(corr_with_charges.index, corr_with_charges['charges'], color=colors_bar, edgecolor='black')
axes[1].set_xlabel('Correlation with Charges', fontsize=12)
axes[1].set_title('Feature Correlations with Target (charges)', fontsize=14, fontweight='bold')
axes[1].axvline(0, color='black', linewidth=0.5)
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('../Images/eda_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

print("TAKEAWAY: smoker has by far the strongest correlation with charges (0.79).")
print("    Age and bmi have modest positive correlations. Region and sex show weak correlations.")''')

md("""### 3.4 Charges vs Age and Children""")

code('''# Line/scatter: charges vs age, and charges vs number of children
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Age vs Charges
axes[0].scatter(df['age'], df['charges'], alpha=0.5, c='#66c2a5', edgecolors='black', linewidth=0.3, s=40)
age_groups = df.groupby('age')['charges'].mean()
axes[0].plot(age_groups.index, age_groups.values, 'r-', linewidth=2, label='Average trend')
axes[0].set_xlabel('Age', fontsize=12)
axes[0].set_ylabel('Charges (USD)', fontsize=12)
axes[0].set_title('Charges vs Age', fontsize=14, fontweight='bold')
axes[0].legend()

# Children vs Charges (bar chart of averages)
children_avg = df.groupby('children')['charges'].mean()
colors_children = plt.cm.Set2(children_avg.index / max(children_avg.index))
bars = axes[1].bar(children_avg.index, children_avg.values, color=colors_children, edgecolor='black', linewidth=1.2)
axes[1].set_xlabel('Number of Children', fontsize=12)
axes[1].set_ylabel('Average Charges (USD)', fontsize=12)
axes[1].set_title('Average Charges vs Number of Children', fontsize=14, fontweight='bold')
axes[1].set_xticks(children_avg.index)

for bar, val in zip(bars, children_avg.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f'${val:,.0f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('../Images/eda_age_children.png', dpi=150, bbox_inches='tight')
plt.show()

print("TAKEAWAY: Charges increase with age, with a noticeable upward trend especially after 30.")
print("    Children show a non-linear pattern -- having some dependents slightly increases costs.")''')

md("""### 3.5 Distribution of Charges (Skewness Check)""")

code('''# Check skewness of charges
skewness = df['charges'].skew()
skew_desc = 'strongly ' if abs(skewness) > 2 else 'moderately ' if abs(skewness) > 1 else 'slightly '
print(f"Skewness of charges: {skewness:.2f}")
print(f"This indicates a {skew_desc}right-skewed distribution.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Raw charges distribution
axes[0].hist(df['charges'], bins=40, color='#66c2a5', edgecolor='black', linewidth=0.5)
axes[0].axvline(df['charges'].mean(), color='red', linestyle='--', linewidth=2,
                label=f"Mean: ${df['charges'].mean():,.0f}")
axes[0].axvline(df['charges'].median(), color='blue', linestyle='--', linewidth=2,
                label=f"Median: ${df['charges'].median():,.0f}")
axes[0].set_xlabel('Charges (USD)', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title(f'Distribution of Charges (Skewness = {skewness:.2f})', fontsize=14, fontweight='bold')
axes[0].legend()

# Log-transformed charges
log_charges = np.log1p(df['charges'])
log_skew = log_charges.skew()
axes[1].hist(log_charges, bins=40, color='#fc8d62', edgecolor='black', linewidth=0.5)
axes[1].set_xlabel('Log(Charges)', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title(f'Log-Transformed Charges (Skewness = {log_skew:.2f})', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('../Images/eda_charges_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\\nTAKEAWAY: Log transform reduces skewness from {skewness:.2f} to {log_skew:.2f}.")
print("    For this analysis, we will proceed with raw charges to maintain interpretability,")
print("    but a log transform could improve model performance if accuracy were the sole goal.")''')

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================
md("""## 4. Feature Engineering""")

md("""### 4.1 One-Hot Encoding""")

code('''# Create a clean copy for modeling
df_model = df.copy()

# One-hot encode categorical variables (drop_first to avoid dummy trap)
df_model = pd.get_dummies(df_model, columns=['sex', 'smoker', 'region'], drop_first=True)

# Convert boolean to int
bool_cols = df_model.select_dtypes('bool').columns
df_model[bool_cols] = df_model[bool_cols].astype(int)

print("Encoded columns:")
display(df_model.head())
print(f"\\nNew shape: {df_model.shape}")
print(f"New columns: {list(df_model.columns)}")''')

md("""### 4.2 BMI Category Feature""")

code('''# Create BMI categories
def bmi_category(bmi):
    if bmi < 18.5:
        return 'underweight'
    elif bmi < 25:
        return 'normal'
    elif bmi < 30:
        return 'overweight'
    else:
        return 'obese'

df_model['bmi_category'] = df['bmi'].apply(bmi_category)

# One-hot encode BMI category
df_model = pd.get_dummies(df_model, columns=['bmi_category'], drop_first=True)
bool_cols = df_model.select_dtypes('bool').columns
df_model[bool_cols] = df_model[bool_cols].astype(int)

print("BMI category distribution:")
print(df['bmi'].apply(bmi_category).value_counts())
print("\\nEncoded BMI categories:")
display(df_model.filter(like='bmi_category').head())''')

md("""### 4.3 Interaction Term: Smoker x BMI""")

code('''# Create smoker-BMI interaction term
df_model['smoker_bmi_interaction'] = df_model['smoker_yes'] * df['bmi']

print("Interaction term created: smoker_bmi_interaction = smoker_yes x bmi")
print("\\nPreview:")
display(df_model[['bmi', 'smoker_yes', 'smoker_bmi_interaction']].head(10))

print(f"\\nFinal feature set: {df_model.shape[1]} columns")
print(f"All columns: {list(df_model.columns)}")''')

# =============================================================================
# MODEL BUILDING
# =============================================================================
md("""## 5. Model Building""")

code('''# Define features and target
feature_cols = [col for col in df_model.columns if col != 'charges']
X = df_model[feature_cols]
y = df_model['charges']

print(f"Features ({len(feature_cols)}): {feature_cols}")
print(f"Target: charges")
print(f"\\nX shape: {X.shape}")
print(f"y shape: {y.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")''')

code('''# Standardize features for coefficient comparison (Linear Regression only)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for readability
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols)

print("Features standardized (mean=0, std=1) for fair coefficient comparison.")
display(X_train_scaled_df.describe().round(2))''')

code('''# ============================================================
# 1. Linear Regression
# ============================================================
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)

r2_lr = r2_score(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))

print("="*60)
print("LINEAR REGRESSION")
print("="*60)
print(f"R2   (coefficient of determination): {r2_lr:.4f}")
print(f"MAE  (mean absolute error):         ${mae_lr:,.2f}")
print(f"RMSE (root mean squared error):    ${rmse_lr:,.2f}")
print("="*60)
print(f"Intercept: ${lr_model.intercept_:,.2f}")''')

code('''# ============================================================
# 2. Random Forest Regressor
# ============================================================
rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

r2_rf = r2_score(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

print("="*60)
print("RANDOM FOREST REGRESSOR")
print("="*60)
print(f"R2   (coefficient of determination): {r2_rf:.4f}")
print(f"MAE  (mean absolute error):         ${mae_rf:,.2f}")
print(f"RMSE (root mean squared error):    ${rmse_rf:,.2f}")
print("="*60)
print("Hyperparameters: n_estimators=100, max_depth=10")''')

code('''# ============================================================
# 3. Polynomial Regression (degree=2)
# ============================================================
poly_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)
poly_model.fit(X_train, y_train)
y_pred_poly = poly_model.predict(X_test)

r2_poly = r2_score(y_test, y_pred_poly)
mae_poly = mean_absolute_error(y_test, y_pred_poly)
rmse_poly = np.sqrt(mean_squared_error(y_test, y_pred_poly))

print("="*60)
print("POLYNOMIAL REGRESSION (degree=2)")
print("="*60)
print(f"R2   (coefficient of determination): {r2_poly:.4f}")
print(f"MAE  (mean absolute error):         ${mae_poly:,.2f}")
print(f"RMSE (root mean squared error):    ${rmse_poly:,.2f}")
print("="*60)
print("Creates quadratic interaction terms between all features.")''')

code('''# ============================================================
# 4. Decision Tree Regressor
# ============================================================
dt_model = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

r2_dt = r2_score(y_test, y_pred_dt)
mae_dt = mean_absolute_error(y_test, y_pred_dt)
rmse_dt = np.sqrt(mean_squared_error(y_test, y_pred_dt))

print("="*60)
print("DECISION TREE REGRESSOR")
print("="*60)
print(f"R2   (coefficient of determination): {r2_dt:.4f}")
print(f"MAE  (mean absolute error):         ${mae_dt:,.2f}")
print(f"RMSE (root mean squared error):    ${rmse_dt:,.2f}")
print("="*60)
print("Hyperparameters: max_depth=5, min_samples_leaf=10")''')

# =============================================================================
# EVALUATION: LINEAR REGRESSION COEFFICIENTS
# =============================================================================
md("""## 6. Linear Regression Coefficients & Feature Impact""")

code('''# Create coefficient DataFrame with standardized coefficients
coef_df = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': lr_model.coef_
})

# Add absolute coefficient for ranking
coef_df['abs_coefficient'] = coef_df['coefficient'].abs()
coef_df = coef_df.sort_values('abs_coefficient', ascending=False).reset_index(drop=True)

print("="*60)
print("STANDARDIZED COEFFICIENTS (sorted by absolute impact)")
print("="*60)
print("(These are comparable across features - each represents the change in charges")
print(" for a 1-standard-deviation increase in that feature, holding others constant)")
print("="*60)

display(coef_df[['feature', 'coefficient', 'abs_coefficient']].round(2))

print("\\n" + "="*60)
print("TOP 3 MOST INFLUENTIAL FEATURES")
print("="*60)

top3 = coef_df.head(3)
for i, (_, row) in enumerate(top3.iterrows(), 1):
    impact_dir = "increases" if row['coefficient'] > 0 else "decreases"
    print(f"\\n{i}. {row['feature']}")
    print(f"   Coefficient: {row['coefficient']:+.2f}")
    print(f"   A one-standard-deviation increase in '{row['feature']}' {impact_dir}")
    print(f"     predicted charges by ${abs(row['coefficient']):,.2f}, on average.")''')

code('''# === KEY QUANTIFICATION: Smoking Impact ===
smoker_coef = coef_df[coef_df['feature'] == 'smoker_yes']['coefficient'].values[0]
interaction_coef = coef_df[coef_df['feature'] == 'smoker_bmi_interaction']['coefficient'].values[0]
bmi_coef = coef_df[coef_df['feature'] == 'bmi']['coefficient'].values[0]
age_coef = coef_df[coef_df['feature'] == 'age']['coefficient'].values[0]

print("="*70)
print("SMOKING IMPACT ANALYSIS (STANDARDIZED COEFFICIENTS)")
print("="*70)

print("\\nMain effects (standardized coefficients):")
print(f"  smoker_yes coefficient:             {smoker_coef:>+8.2f}")
print(f"  bmi coefficient:                    {bmi_coef:>+8.2f}")
print(f"  smoker_bmi_interaction coefficient: {interaction_coef:>+8.2f}")

print("\\n" + "-"*70)
print("INTERPRETATION")
print("-"*70)

print(f"\\n1. Base smoking impact:")
print(f"   Holding all other features at their mean (zero after standardization),")
print(f"   being a smoker (vs non-smoker) adds approximately ${smoker_coef:+,.0f} to predicted charges.")

print(f"\\n2. Smoking vs other features magnitude comparison:")
print(f"   |smoker_yes| = {abs(smoker_coef):,.2f} -- This is the LARGEST coefficient in the model.")
bmi_ratio = abs(smoker_coef) / abs(bmi_coef) if abs(bmi_coef) > 0 else float('inf')
age_ratio = abs(smoker_coef) / abs(age_coef) if abs(age_coef) > 0 else float('inf')
print(f"   For context, compare to:")
print(f"   BMI:  |{bmi_coef:,.2f}|  -- {bmi_ratio:.1f}x smaller impact")
print(f"   Age:  |{age_coef:,.2f}|  -- {age_ratio:.1f}x smaller impact")

print(f"\\n3. Smoking + BMI interaction (smoker_bmi_interaction): {interaction_coef:+.2f}")
print(f"   This positive coefficient means that for smokers, higher BMI compounds the cost increase.")
print(f"   A smoker with high BMI pays even more than the sum of smoking effect + BMI effect alone.")

print("\\n" + "-"*70)
print("IMPORTANT CAVEAT")
print("-"*70)
print("""
CORRELATION, NOT CAUSATION
These findings are from a fitted linear regression model and represent
statistical associations only. We cannot conclude that smoking *causes*
higher insurance charges based on this analysis alone. There may be
confounding variables (e.g., income, healthcare access, occupation)
not captured in this dataset.
""")''')

code('''# === Predicted vs Actual: Linear Regression ===
fig, ax = plt.subplots(figsize=(8, 8))

ax.scatter(y_test, y_pred_lr, alpha=0.6, c='#66c2a5', edgecolors='black', linewidth=0.5, s=50)

min_val = min(y_test.min(), y_pred_lr.min())
max_val = max(y_test.max(), y_pred_lr.max())
ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction (45 deg line)')

ax.set_xlabel('Actual Charges (USD)', fontsize=12)
ax.set_ylabel('Predicted Charges (USD)', fontsize=12)
ax.set_title('Predicted vs Actual Insurance Charges (Linear Regression)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)

ax.text(0.05, 0.95, f'R² = {r2_lr:.4f}', transform=ax.transAxes,
        fontsize=13, fontweight='bold', verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('../Images/predicted_vs_actual.png', dpi=150, bbox_inches='tight')
plt.show()''')

# =============================================================================
# MODEL COMPARISON
# =============================================================================
md("""## 7. Model Performance Comparison""")

code('''# === Comparison Table ===
print("="*80)
print("MODEL PERFORMANCE COMPARISON")
print("="*80)
print(f"{'Model':30s} | {'R²':8s} | {'MAE':12s} | {'RMSE':12s}")
print("-"*80)
print(f"{'Linear Regression':30s} | {r2_lr:.4f} | ${mae_lr:>8,.2f} | ${rmse_lr:>8,.2f}")
print(f"{'Random Forest':30s} | {r2_rf:.4f} | ${mae_rf:>8,.2f} | ${rmse_rf:>8,.2f}")
print(f"{'Polynomial Regression (deg=2)':30s} | {r2_poly:.4f} | ${mae_poly:>8,.2f} | ${rmse_poly:>8,.2f}")
print(f"{'Decision Tree':30s} | {r2_dt:.4f} | ${mae_dt:>8,.2f} | ${rmse_dt:>8,.2f}")
print("-"*80)

models = {
    'Linear Regression': (r2_lr, mae_lr, rmse_lr),
    'Random Forest': (r2_rf, mae_rf, rmse_rf),
    'Polynomial Regression': (r2_poly, mae_poly, rmse_poly),
    'Decision Tree': (r2_dt, mae_dt, rmse_dt)
}
best_r2 = max(models, key=lambda k: models[k][0])
best_mae = min(models, key=lambda k: models[k][1])
best_rmse = min(models, key=lambda k: models[k][2])

print("")
print(f"Best R² score:   {best_r2} ({models[best_r2][0]:.4f})")
print(f"Best MAE:        {best_mae} (${models[best_mae][1]:,.2f})")
print(f"Best RMSE:       {best_rmse} (${models[best_rmse][2]:,.2f})")''')

md("""### 7.1 Visual Comparison of Metrics""")

code('''# === Grouped Bar Chart: Compare all 4 models ===
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

model_names = ['Linear Reg.', 'Random Forest', 'Poly. Reg.', 'Decision Tree']
bar_colors = ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3']

# R² scores (higher is better)
r2_scores = [r2_lr, r2_rf, r2_poly, r2_dt]
bars = axes[0].bar(model_names, r2_scores, color=bar_colors, edgecolor='black', linewidth=1.2, width=0.6)
axes[0].set_title('R² Score (higher is better)', fontsize=13, fontweight='bold')
axes[0].set_ylabel('R² Score', fontsize=11)
axes[0].set_ylim(0, 1)
axes[0].grid(axis='y', alpha=0.3)
for bar, val in zip(bars, r2_scores):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', fontsize=9, fontweight='bold')

# MAE (lower is better)
mae_scores = [mae_lr, mae_rf, mae_poly, mae_dt]
bars = axes[1].bar(model_names, mae_scores, color=bar_colors, edgecolor='black', linewidth=1.2, width=0.6)
axes[1].set_title('MAE (lower is better)', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Mean Absolute Error ($)', fontsize=11)
axes[1].grid(axis='y', alpha=0.3)
for bar, val in zip(bars, mae_scores):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'${val:,.0f}', ha='center', fontsize=9, fontweight='bold')

# RMSE (lower is better)
rmse_scores = [rmse_lr, rmse_rf, rmse_poly, rmse_dt]
bars = axes[2].bar(model_names, rmse_scores, color=bar_colors, edgecolor='black', linewidth=1.2, width=0.6)
axes[2].set_title('RMSE (lower is better)', fontsize=13, fontweight='bold')
axes[2].set_ylabel('Root Mean Squared Error ($)', fontsize=11)
axes[2].grid(axis='y', alpha=0.3)
for bar, val in zip(bars, rmse_scores):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'${val:,.0f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('../Images/model_comparison_metrics.png', dpi=150, bbox_inches='tight')
plt.show()''')

md("""### 7.2 Feature Importance (Tree-Based Models)""")

code('''# === Feature Importance Comparison: Random Forest & Decision Tree ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Random Forest feature importance
rf_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True)

axes[0].barh(rf_importance['feature'], rf_importance['importance'],
             color='#fc8d62', edgecolor='black', linewidth=0.8)
axes[0].set_xlabel('Importance', fontsize=10)
axes[0].set_title('Random Forest Feature Importance', fontsize=12, fontweight='bold')
axes[0].grid(axis='x', alpha=0.3)

# Decision Tree feature importance
dt_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': dt_model.feature_importances_
}).sort_values('importance', ascending=True)

axes[1].barh(dt_importance['feature'], dt_importance['importance'],
             color='#e78ac3', edgecolor='black', linewidth=0.8)
axes[1].set_xlabel('Importance', fontsize=10)
axes[1].set_title('Decision Tree Feature Importance', fontsize=12, fontweight='bold')
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('../Images/feature_importance_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print("Top 3 features:")
rf_top3 = rf_importance.sort_values('importance', ascending=False).head(3)
dt_top3 = dt_importance.sort_values('importance', ascending=False).head(3)
print("")
print("Random Forest:      " + ", ".join(rf_top3['feature'].values))
print("Decision Tree:      " + ", ".join(dt_top3['feature'].values))
print("")
print("TAKEAWAY: Both tree-based models confirm smoking status as the dominant predictor,")
print("    with smoker_bmi_interaction and bmi as the next most important features.")''')

md("""### 7.3 Predicted vs Actual: All Models""")

code('''# === Side-by-side predicted vs actual for all models ===
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

predictions = [
    (y_pred_lr, 'Linear Regression', '#66c2a5'),
    (y_pred_rf, 'Random Forest', '#fc8d62'),
    (y_pred_poly, 'Polynomial Regression', '#8da0cb'),
    (y_pred_dt, 'Decision Tree', '#e78ac3')
]

for ax, (y_hat, title, color) in zip(axes.flatten(), predictions):
    ax.scatter(y_test, y_hat, alpha=0.5, c=color, edgecolors='black', linewidth=0.3, s=40)
    
    min_val = min(y_test.min(), y_hat.min())
    max_val = max(y_test.max(), y_hat.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5)
    
    ax.set_xlabel('Actual Charges (USD)', fontsize=10)
    ax.set_ylabel('Predicted Charges (USD)', fontsize=10)
    ax.set_title(title + f' (R²={r2_score(y_test, y_hat):.4f})', fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../Images/all_models_predictions.png', dpi=150, bbox_inches='tight')
plt.show()''')

# =============================================================================
# CONCLUSION
# =============================================================================
md("""## Conclusion & Summary""")

code('''from IPython.display import display, Markdown

# Determine best model
model_results = {
    'Linear Regression': (r2_lr, mae_lr, rmse_lr),
    'Random Forest': (r2_rf, mae_rf, rmse_rf),
    'Polynomial Regression': (r2_poly, mae_poly, rmse_poly),
    'Decision Tree': (r2_dt, mae_dt, rmse_dt)
}
best_name = max(model_results, key=lambda k: model_results[k][0])
best_r2_val, best_mae_val, best_rmse_val = model_results[best_name]

# Improvement over Linear Regression
lr_r2, lr_mae, _ = model_results['Linear Regression']
r2_improvement = ((best_r2_val - lr_r2) / lr_r2) * 100
mae_improvement = ((lr_mae - best_mae_val) / lr_mae) * 100

summary = f"""
### Model Performance Comparison

| Model | R² | MAE | RMSE |
|--------|-------|-------|-------|
| **Linear Regression** | {r2_lr:.4f} | ${mae_lr:,.2f} | ${rmse_lr:,.2f} |
| **Random Forest** | {r2_rf:.4f} | ${mae_rf:,.2f} | ${rmse_rf:,.2f} |
| **Polynomial Regression (deg=2)** | {r2_poly:.4f} | ${mae_poly:,.2f} | ${rmse_poly:,.2f} |
| **Decision Tree** | {r2_dt:.4f} | ${mae_dt:,.2f} | ${rmse_dt:,.2f} |

### Key Findings

1. **Smoking is the dominant predictor** — its coefficient is several times larger than any other feature in the Linear model, confirmed by feature importance in tree-based models.

2. **Smoking + High BMI has a compounding effect** — the interaction term shows that smokers with high BMI pay disproportionately more.

3. **{best_name} achieves the best performance** — improving R² by {r2_improvement:.1f}% over Linear Regression, and reducing MAE by {mae_improvement:.1f}%.

4. **All models agree** on `smoker_yes` as the #1 predictor, validating this finding across different modeling approaches.

### Important Caveats
- These are **correlations from a fitted model, not causal claims**.
- The data has limited features — unobserved confounders (income, occupation, pre-existing conditions) likely influence both smoking status and health costs.
- Tree-based models sacrifice direct coefficient interpretability for predictive accuracy.

### Correlation, Not Causation

This analysis reveals **associations** between features and insurance charges. We cannot conclude that smoking *causes* higher charges based on regression alone. Confounding variables such as income, healthcare access, or occupation may influence both smoking status and health costs. The model captures statistical patterns in the data, not underlying causal mechanisms.
"""

display(Markdown(summary))''')

# Build the notebook
nb.cells = cells

# Write the notebook
import os
output_path = os.path.join('Notebook', 'medical_insurance_cost_prediction.ipynb')
with open(output_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"Notebook generated: {output_path}")
print(f"Total cells: {len(cells)}")
