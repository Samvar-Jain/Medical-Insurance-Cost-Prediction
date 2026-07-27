#!/usr/bin/env python3
"""Medical Insurance Cost Prediction - Web Interface"""

import os
import pickle
import shutil
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, url_for
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)

MODELS = {}
SCALER = None
FEATURE_COLS = None
MODEL_METRICS = {}

# ── Data paths ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Dataset', 'insurance.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')
os.makedirs(MODELS_DIR, exist_ok=True)

STATIC_DIR = os.path.join(BASE_DIR, 'static')
PLOTS_DIR = os.path.join(STATIC_DIR, 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

# Style settings for plots
sns.set_style('whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
COLORS = ['#2563eb', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#06b6d4']


def load_and_prepare_data():
    global FEATURE_COLS, SCALER

    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)

    # Clean categoricals
    for col in ['sex', 'smoker', 'region']:
        df[col] = df[col].str.lower().str.strip()

    # One-hot encode
    df_model = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
    bool_cols = df_model.select_dtypes('bool').columns
    df_model[bool_cols] = df_model[bool_cols].astype(int)

    # BMI categories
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
    df_model = pd.get_dummies(df_model, columns=['bmi_category'], drop_first=True)
    bool_cols = df_model.select_dtypes('bool').columns
    df_model[bool_cols] = df_model[bool_cols].astype(int)

    # Interaction term
    df_model['smoker_bmi_interaction'] = df_model['smoker_yes'] * df['bmi']

    # Features & target
    FEATURE_COLS = [col for col in df_model.columns if col != 'charges']
    X = df_model[FEATURE_COLS]
    y = df_model['charges']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scaler for Linear Regression
    SCALER = StandardScaler()
    X_train_scaled = SCALER.fit_transform(X_train)
    X_test_scaled = SCALER.transform(X_test)

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled


def train_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled):
    """Train all 4 models and compute metrics."""
    results = {}

    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)
    results['Linear Regression'] = {
        'model': lr,
        'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'needs_scaler': True
    }

    # 2. Random Forest
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    results['Random Forest'] = {
        'model': rf,
        'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'needs_scaler': False
    }

    # 3. Polynomial Regression (degree=2)
    poly = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression()
    )
    poly.fit(X_train, y_train)
    y_pred = poly.predict(X_test)
    results['Polynomial Regression'] = {
        'model': poly,
        'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'needs_scaler': False
    }

    # 4. Decision Tree
    dt = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=42)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    results['Decision Tree'] = {
        'model': dt,
        'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'needs_scaler': False
    }

    return results


def save_models(results):
    """Save trained models to disk."""
    for name, data in results.items():
        safe_name = name.lower().replace(' ', '_')
        path = os.path.join(MODELS_DIR, f'{safe_name}.pkl')
        with open(path, 'wb') as f:
            pickle.dump(data['model'], f)

    # Save scaler
    with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'wb') as f:
        pickle.dump(SCALER, f)

    print("Models and scaler saved successfully!")



def save_metadata():
    """Save feature columns and other metadata to disk."""
    with open(os.path.join(MODELS_DIR, 'feature_cols.pkl'), 'wb') as f:
        pickle.dump(FEATURE_COLS, f)
    with open(os.path.join(MODELS_DIR, 'metrics.pkl'), 'wb') as f:
        pickle.dump(MODEL_METRICS, f)


# ── Plot Generation ──────────────────────────────────────────────────────────

def generate_eda_plots():
    """Generate EDA (Exploratory Data Analysis) plots and save to static/plots/."""
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    for col in ['sex', 'smoker', 'region']:
        df[col] = df[col].str.lower().str.strip()

    print("Generating EDA plots...")

    # 1. Distribution of Insurance Charges
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df['charges'], bins=40, kde=True, color=COLORS[0], alpha=0.7, ax=ax)
    ax.set_title('Distribution of Insurance Charges', fontweight='bold')
    ax.set_xlabel('Annual Charges (USD)')
    ax.set_ylabel('Frequency')
    ax.axvline(df['charges'].median(), color=COLORS[2], linestyle='--', linewidth=2, label=f"Median: ${df['charges'].median():,.0f}")
    ax.axvline(df['charges'].mean(), color=COLORS[3], linestyle=':', linewidth=2, label=f"Mean: ${df['charges'].mean():,.0f}")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'charges_distribution.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    # 2. Charges by Smoking Status
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # Boxplot
    sns.boxplot(x='smoker', y='charges', data=df, hue='smoker', palette=[COLORS[0], COLORS[3]], ax=axes[0], legend=False)
    axes[0].set_title('Charges by Smoking Status', fontweight='bold')
    axes[0].set_xlabel('Smoker')
    axes[0].set_ylabel('Annual Charges (USD)')
    # Violin plot
    sns.violinplot(x='smoker', y='charges', data=df, hue='smoker', palette=[COLORS[0], COLORS[3]], ax=axes[1], inner='quartile', legend=False)
    axes[1].set_title('Charges Distribution by Smoking Status', fontweight='bold')
    axes[1].set_xlabel('Smoker')
    axes[1].set_ylabel('Annual Charges (USD)')
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'charges_by_smoker.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    # 3. Charges by Region
    fig, ax = plt.subplots(figsize=(9, 5))
    region_order = df.groupby('region')['charges'].median().sort_values(ascending=False).index
    sns.boxplot(x='region', y='charges', data=df, order=region_order, hue='region', palette='Blues', ax=ax, legend=False)
    ax.set_title('Charges by Region', fontweight='bold')
    ax.set_xlabel('Region')
    ax.set_ylabel('Annual Charges (USD)')
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'charges_by_region.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    # 4. Correlation Heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    # Also add encoded categoricals for richer correlations
    df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
    bool_cols = df_encoded.select_dtypes('bool').columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)
    corr = df_encoded.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.75},
                annot=True, fmt='.2f', annot_kws={'fontsize': 8}, ax=ax)
    ax.set_title('Feature Correlation Heatmap', fontweight='bold', fontsize=16)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'correlation_heatmap.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    # 5. Charges vs Age (colored by smoker)
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(df['age'], df['charges'], c=df['smoker'].map({'yes': 1, 'no': 0}),
                         cmap='RdYlBu_r', alpha=0.6, s=50, edgecolors='w', linewidth=0.5)
    ax.set_title('Charges vs Age (colored by Smoking Status)', fontweight='bold')
    ax.set_xlabel('Age')
    ax.set_ylabel('Annual Charges (USD)')
    cbar = plt.colorbar(scatter, ax=ax, ticks=[0, 1])
    cbar.set_ticklabels(['Non-Smoker', 'Smoker'])
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'charges_vs_age.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    # 6. BMI vs Charges (colored by smoker)
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(df['bmi'], df['charges'], c=df['smoker'].map({'yes': 1, 'no': 0}),
                         cmap='RdYlBu_r', alpha=0.6, s=50, edgecolors='w', linewidth=0.5)
    ax.set_title('BMI vs Charges (colored by Smoking Status)', fontweight='bold')
    ax.set_xlabel('BMI (Body Mass Index)')
    ax.set_ylabel('Annual Charges (USD)')
    cbar = plt.colorbar(scatter, ax=ax, ticks=[0, 1])
    cbar.set_ticklabels(['Non-Smoker', 'Smoker'])
    # Add BMI category guidelines
    for bmi_thresh, label, color in [(18.5, 'Underweight', '#f59e0b'), (25, 'Normal', '#10b981'), (30, 'Overweight', '#f59e0b'), (30, 'Obese', '#ef4444')]:
        if bmi_thresh == 30:
            ax.axvline(x=30, color=COLORS[3], linestyle='--', alpha=0.5, label='Obese threshold')
        elif bmi_thresh == 25:
            ax.axvline(x=25, color=COLORS[2], linestyle='--', alpha=0.5, label='Overweight threshold')
        elif bmi_thresh == 18.5:
            ax.axvline(x=18.5, color=COLORS[1], linestyle='--', alpha=0.5, label='Underweight threshold')
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'bmi_vs_charges.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    print("EDA plots generated!")


def generate_model_performance_plots(models_data):
    """Generate model performance comparison plots."""
    print("Generating model performance plots...")

    names = list(models_data.keys())
    r2_scores = [models_data[n]['r2'] for n in names]
    mae_scores = [models_data[n]['mae'] for n in names]
    rmse_scores = [models_data[n]['rmse'] for n in names]

    # 1. R² Score Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, r2_scores, color=COLORS[:len(names)], alpha=0.85, edgecolor='white', linewidth=1.2)
    ax.set_title('Model Comparison — R² Score (higher is better)', fontweight='bold')
    ax.set_ylabel('R² Score')
    ax.set_ylim(0, 1)
    for bar, score in zip(bars, r2_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'r2_comparison.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    # 2. MAE Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, mae_scores, color=COLORS[:len(names)], alpha=0.85, edgecolor='white', linewidth=1.2)
    ax.set_title('Model Comparison — Mean Absolute Error (lower is better)', fontweight='bold')
    ax.set_ylabel('MAE (USD)')
    for bar, score in zip(bars, mae_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'${score:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'mae_comparison.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    # 3. RMSE Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, rmse_scores, color=COLORS[:len(names)], alpha=0.85, edgecolor='white', linewidth=1.2)
    ax.set_title('Model Comparison — Root Mean Squared Error (lower is better)', fontweight='bold')
    ax.set_ylabel('RMSE (USD)')
    for bar, score in zip(bars, rmse_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'${score:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'rmse_comparison.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)

    # 4. Actual vs Predicted (for best model - Random Forest)
    best_model_name = max(models_data, key=lambda k: models_data[k]['r2'])
    # We need to recompute predictions using the loaded data
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    for col in ['sex', 'smoker', 'region']:
        df[col] = df[col].str.lower().str.strip()

    # Rebuild features the same way
    df_model = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
    bool_cols = df_model.select_dtypes('bool').columns
    df_model[bool_cols] = df_model[bool_cols].astype(int)

    def bmi_category(bmi):
        if bmi < 18.5: return 'underweight'
        elif bmi < 25: return 'normal'
        elif bmi < 30: return 'overweight'
        else: return 'obese'

    df_model['bmi_category'] = df['bmi'].apply(bmi_category)
    df_model = pd.get_dummies(df_model, columns=['bmi_category'], drop_first=True)
    bool_cols = df_model.select_dtypes('bool').columns
    df_model[bool_cols] = df_model[bool_cols].astype(int)
    df_model['smoker_bmi_interaction'] = df_model['smoker_yes'] * df['bmi']

    feature_cols = [col for col in df_model.columns if col != 'charges']
    X = df_model[feature_cols]
    y = df['charges']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    best_model_info = MODELS.get(best_model_name)
    if best_model_info:
        model = best_model_info['model']
        if best_model_info['needs_scaler']:
            global SCALER
            X_test_scaled = SCALER.transform(X_test)  # Use the trained scaler
            y_pred = model.predict(X_test_scaled)
        else:
            y_pred = model.predict(X_test)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(y_test, y_pred, alpha=0.5, color=COLORS[0], s=40, edgecolors='w', linewidth=0.5)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.7, label='Perfect Prediction')
        ax.set_title(f'Actual vs Predicted Charges\n({best_model_name})', fontweight='bold')
        ax.set_xlabel('Actual Charges (USD)')
        ax.set_ylabel('Predicted Charges (USD)')
        ax.legend()
        # Add R² annotation
        r2 = r2_score(y_test, y_pred)
        ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        plt.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, 'actual_vs_predicted.png'), dpi=120, bbox_inches='tight')
        plt.close(fig)

    # 5. Feature Importance (from Random Forest)
    rf_model = MODELS.get('Random Forest', {}).get('model')
    if rf_model and hasattr(rf_model, 'feature_importances_'):
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1][:12]  # Top 12 features
        fig, ax = plt.subplots(figsize=(9, 6))
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(indices)))
        bars = ax.barh(range(len(indices)), importances[indices][::-1], color=colors[::-1], edgecolor='white')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_cols[i] for i in indices[::-1]])
        ax.set_title('Feature Importance (Random Forest)', fontweight='bold')
        ax.set_xlabel('Relative Importance')
        for bar, imp in zip(bars, importances[indices][::-1]):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f'{imp:.3f}', ha='left', va='center', fontsize=9)
        plt.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, 'feature_importance.png'), dpi=120, bbox_inches='tight')
        plt.close(fig)

    print("Model performance plots generated!")


def load_models():
    """Load models from disk if they exist."""
    global MODELS, MODEL_METRICS
    global SCALER, FEATURE_COLS

    # Check that all required model files exist
    model_files = {
        'Linear Regression': 'linear_regression.pkl',
        'Random Forest': 'random_forest.pkl',
        'Polynomial Regression': 'polynomial_regression.pkl',
        'Decision Tree': 'decision_tree.pkl'
    }

    required_files = list(model_files.values()) + ['scaler.pkl', 'feature_cols.pkl']
    if not all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required_files):
        return False

    for name, filename in model_files.items():
        path = os.path.join(MODELS_DIR, filename)
        with open(path, 'rb') as f:
            MODELS[name] = {
                'model': pickle.load(f),
                'needs_scaler': (name == 'Linear Regression')
            }

    with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'rb') as f:
        SCALER = pickle.load(f)

    # Load metadata
    with open(os.path.join(MODELS_DIR, 'feature_cols.pkl'), 'rb') as f:
        FEATURE_COLS = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'metrics.pkl'), 'rb') as f:
        MODEL_METRICS = pickle.load(f)

    return True


def compute_feature_vector(age, sex, bmi, children, smoker, region):
    """Convert user input into the feature vector the models expect."""
    data = {
        'age': age,
        'bmi': bmi,
        'children': children,
        'sex_male': 1 if sex == 'male' else 0,
        'smoker_yes': 1 if smoker == 'yes' else 0,
        'region_northwest': 1 if region == 'northwest' else 0,
        'region_southeast': 1 if region == 'southeast' else 0,
        'region_southwest': 1 if region == 'southwest' else 0,
        'bmi_category_overweight': 1 if 25 <= bmi < 30 else 0,
        'bmi_category_obese': 1 if bmi >= 30 else 0,
        'bmi_category_underweight': 1 if bmi < 18.5 else 0,
        'smoker_bmi_interaction': (1 if smoker == 'yes' else 0) * bmi
    }

    df = pd.DataFrame([data])

    # Ensure all feature columns are present (in case some region not selected, etc.)
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0

    return df[FEATURE_COLS]


# ── Initialize on startup ────────────────────────────────────────────────────
if not os.listdir(MODELS_DIR):
    print("Training models for the first time...")
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = load_and_prepare_data()
    results = train_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled)

    # Store metrics
    MODEL_METRICS = {
        name: {'r2': data['r2'], 'mae': data['mae'], 'rmse': data['rmse']}
        for name, data in results.items()
    }

    MODELS = {
        name: {'model': data['model'], 'needs_scaler': data['needs_scaler']}
        for name, data in results.items()
    }
    save_models(results)
    save_metadata()
    print("Training complete!")
else:
    print("Loading saved models...")
    if not load_models():
        print("Saved models not found or incomplete. Retraining...")
        shutil.rmtree(MODELS_DIR)
        os.makedirs(MODELS_DIR, exist_ok=True)
        X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = load_and_prepare_data()
        results = train_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled)
        MODEL_METRICS = {
            name: {'r2': data['r2'], 'mae': data['mae'], 'rmse': data['rmse']}
            for name, data in results.items()
        }
        MODELS = {
            name: {'model': data['model'], 'needs_scaler': data['needs_scaler']}
            for name, data in results.items()
        }
        save_models(results)
        save_metadata()

print(f"Loaded {len(MODELS)} models: {list(MODELS.keys())}")

# ── Generate plots (after models are ready) ───────────────────────────────
plot_files = []
eda_plot_files = []
perf_plot_files = []
try:
    generate_eda_plots()
    eda_plot_files = [
        'charges_distribution.png', 'charges_by_smoker.png', 'charges_by_region.png',
        'correlation_heatmap.png', 'charges_vs_age.png', 'bmi_vs_charges.png'
    ]
    for f in eda_plot_files:
        if os.path.exists(os.path.join(PLOTS_DIR, f)):
            plot_files.append(f)
    print("EDA plots ready!")
except Exception as e:
    print(f"Warning: Could not generate EDA plots: {e}")

try:
    generate_model_performance_plots(MODEL_METRICS)
    perf_plot_files = [
        'r2_comparison.png', 'mae_comparison.png', 'rmse_comparison.png',
        'actual_vs_predicted.png', 'feature_importance.png'
    ]
    for f in perf_plot_files:
        if os.path.exists(os.path.join(PLOTS_DIR, f)):
            plot_files.append(f)
    print("Performance plots ready!")
except Exception as e:
    print(f"Warning: Could not generate performance plots: {e}")

print(f"Total plots available: {len(plot_files)}")


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html',
                           model_metrics=MODEL_METRICS,
                           eda_plots=['charges_distribution.png', 'charges_by_smoker.png', 'charges_by_region.png',
                                      'correlation_heatmap.png', 'charges_vs_age.png', 'bmi_vs_charges.png'],
                           perf_plots=['r2_comparison.png', 'mae_comparison.png', 'rmse_comparison.png',
                                       'actual_vs_predicted.png', 'feature_importance.png'])


@app.route('/api/models', methods=['GET'])
def get_models():
    return jsonify({
        name: {
            'r2': round(metrics['r2'], 4),
            'mae': round(metrics['mae'], 2),
            'rmse': round(metrics['rmse'], 2)
        }
        for name, metrics in MODEL_METRICS.items()
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()

    if not data:
        return jsonify({'error': 'No data provided'}), 400

    model_name = data.get('model', 'Linear Regression')
    if model_name not in MODELS:
        return jsonify({'error': f'Unknown model: {model_name}. Choose from {list(MODELS.keys())}'}), 400

    try:
        age = float(data['age'])
        sex = data['sex'].lower().strip()
        bmi = float(data['bmi'])
        children = int(data['children'])
        smoker = data['smoker'].lower().strip()
        region = data['region'].lower().strip()

        features = compute_feature_vector(age, sex, bmi, children, smoker, region)
        model_info = MODELS[model_name]

        if model_info['needs_scaler']:
            features_scaled = SCALER.transform(features)
            prediction = model_info['model'].predict(features_scaled)[0]
        else:
            prediction = model_info['model'].predict(features)[0]

        return jsonify({
            'model': model_name,
            'predicted_charge': round(prediction, 2),
            'formatted_charge': f'${prediction:,.2f}'
        })

    except (ValueError, KeyError) as e:
        return jsonify({'error': f'Invalid input: {str(e)}'}), 400


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
