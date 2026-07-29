#!/usr/bin/env python3
"""Medical Insurance Cost Prediction - Streamlit App for deployment on Streamlit Cloud."""

import os
import pickle
import shutil
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

# ── Page configuration (MUST be the first Streamlit command) ───────────
st.set_page_config(
    page_title='Medical Insurance Cost Predictor',
    page_icon='🏥',
    layout='wide',
    initial_sidebar_state='collapsed'
)

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Dataset', 'insurance.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')
os.makedirs(MODELS_DIR, exist_ok=True)

STATIC_DIR = os.path.join(BASE_DIR, 'static')
PLOTS_DIR = os.path.join(STATIC_DIR, 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Plot style ─────────────────────────────────────────────────────────
sns.set_style('whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
COLORS = ['#2563eb', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#06b6d4']

# ═══════════════════════════════════════════════════════════════════════
#  ML FUNCTIONS (kept from Flask app)
# ═══════════════════════════════════════════════════════════════════════

def load_and_prepare_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    for col in ['sex', 'smoker', 'region']:
        df[col] = df[col].str.lower().str.strip()

    df_model = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
    bool_cols = df_model.select_dtypes('bool').columns
    df_model[bool_cols] = df_model[bool_cols].astype(int)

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
    df_model['smoker_bmi_interaction'] = df_model['smoker_yes'] * df['bmi']

    feature_cols = [col for col in df_model.columns if col != 'charges']
    X = df_model[feature_cols]
    y = df_model['charges']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (X_train, X_test, y_train, y_test,
            X_train_scaled, X_test_scaled, feature_cols, scaler)


def train_models(X_train, X_test, y_train, y_test,
                 X_train_scaled, X_test_scaled):
    results = {}
    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)
    results['Linear Regression'] = {
        'model': lr, 'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'needs_scaler': True
    }
    # 2. Random Forest
    rf = RandomForestRegressor(n_estimators=100, max_depth=10,
                               random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    results['Random Forest'] = {
        'model': rf, 'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'needs_scaler': False
    }
    # 3. Polynomial Regression
    poly = make_pipeline(PolynomialFeatures(degree=2, include_bias=False),
                         LinearRegression())
    poly.fit(X_train, y_train)
    y_pred = poly.predict(X_test)
    results['Polynomial Regression'] = {
        'model': poly, 'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'needs_scaler': False
    }
    # 4. Decision Tree
    dt = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10,
                               random_state=42)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    results['Decision Tree'] = {
        'model': dt, 'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'needs_scaler': False
    }
    return results


def compute_feature_vector(age, sex, bmi, children, smoker, region,
                           feature_cols):
    data = {
        'age': age, 'bmi': bmi, 'children': children,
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
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    return df[feature_cols]


def save_models_to_disk(results, scaler):
    for name, data in results.items():
        safe_name = name.lower().replace(' ', '_')
        path = os.path.join(MODELS_DIR, f'{safe_name}.pkl')
        with open(path, 'wb') as f:
            pickle.dump(data['model'], f)
    with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)


# ═══════════════════════════════════════════════════════════════════════
#  CACHED INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner='Training models...')
def init_models_and_data():
    """Train or load models once, return everything needed."""
    if not os.listdir(MODELS_DIR):
        (X_train, X_test, y_train, y_test,
         X_train_scaled, X_test_scaled,
         feature_cols, scaler) = load_and_prepare_data()
        results = train_models(X_train, X_test, y_train, y_test,
                               X_train_scaled, X_test_scaled)
        save_models_to_disk(results, scaler)
        with open(os.path.join(MODELS_DIR, 'feature_cols.pkl'), 'wb') as f:
            pickle.dump(feature_cols, f)
        with open(os.path.join(MODELS_DIR, 'metrics.pkl'), 'wb') as f:
            pickle.dump(
                {name: {'r2': d['r2'], 'mae': d['mae'], 'rmse': d['rmse']}
                 for name, d in results.items()}, f)
    else:
        load_ok = True
        model_files = {
            'Linear Regression': 'linear_regression.pkl',
            'Random Forest': 'random_forest.pkl',
            'Polynomial Regression': 'polynomial_regression.pkl',
            'Decision Tree': 'decision_tree.pkl'
        }
        required = list(model_files.values()) + ['scaler.pkl', 'feature_cols.pkl']
        if not all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required):
            load_ok = False

        if not load_ok:
            shutil.rmtree(MODELS_DIR)
            os.makedirs(MODELS_DIR, exist_ok=True)
            return init_models_and_data()

        results = {}
        for name, filename in model_files.items():
            path = os.path.join(MODELS_DIR, filename)
            with open(path, 'rb') as f:
                results[name] = {
                    'model': pickle.load(f),
                    'needs_scaler': (name == 'Linear Regression')
                }

        with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'feature_cols.pkl'), 'rb') as f:
            feature_cols = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'metrics.pkl'), 'rb') as f:
            metrics = pickle.load(f)

        for name in results:
            results[name]['r2'] = metrics[name]['r2']
            results[name]['mae'] = metrics[name]['mae']
            results[name]['rmse'] = metrics[name]['rmse']

    # Load metrics dict for display
    metrics_dict = {
        name: {'r2': d['r2'], 'mae': d['mae'], 'rmse': d['rmse']}
        for name, d in results.items()
    }
    return results, scaler, feature_cols, metrics_dict


@st.cache_resource(show_spinner='Generating EDA plots...')
def generate_eda_plots():
    """Generate EDA plots only."""
    plots = {}
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    for col in ['sex', 'smoker', 'region']:
        df[col] = df[col].str.lower().str.strip()

    # 1. Distribution of Insurance Charges
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df['charges'], bins=40, kde=True, color=COLORS[0],
                 alpha=0.7, ax=ax)
    ax.set_title('Distribution of Insurance Charges', fontweight='bold')
    ax.set_xlabel('Annual Charges (USD)')
    ax.set_ylabel('Frequency')
    ax.axvline(df['charges'].median(), color=COLORS[2], linestyle='--',
               linewidth=2,
               label=f"Median: ${df['charges'].median():,.0f}")
    ax.axvline(df['charges'].mean(), color=COLORS[3], linestyle=':',
               linewidth=2,
               label=f"Mean: ${df['charges'].mean():,.0f}")
    ax.legend()
    plt.tight_layout()
    plots['charges_distribution'] = fig
    plt.close(fig)

    # 2. Charges by Smoking Status
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(x='smoker', y='charges', data=df, hue='smoker',
                palette=[COLORS[0], COLORS[3]], ax=axes[0], legend=False)
    axes[0].set_title('Charges by Smoking Status', fontweight='bold')
    axes[0].set_xlabel('Smoker')
    axes[0].set_ylabel('Annual Charges (USD)')

    sns.violinplot(x='smoker', y='charges', data=df, hue='smoker',
                   palette=[COLORS[0], COLORS[3]], ax=axes[1],
                   inner='quartile', legend=False)
    axes[1].set_title('Charges Distribution by Smoking Status',
                      fontweight='bold')
    axes[1].set_xlabel('Smoker')
    axes[1].set_ylabel('Annual Charges (USD)')
    plt.tight_layout()
    plots['charges_by_smoker'] = fig
    plt.close(fig)

    # 3. Charges by Region
    fig, ax = plt.subplots(figsize=(9, 5))
    region_order = df.groupby('region')['charges'].median().sort_values(
        ascending=False).index
    sns.boxplot(x='region', y='charges', data=df, order=region_order,
                hue='region', palette='Blues', ax=ax, legend=False)
    ax.set_title('Charges by Region', fontweight='bold')
    ax.set_xlabel('Region')
    ax.set_ylabel('Annual Charges (USD)')
    plt.tight_layout()
    plots['charges_by_region'] = fig
    plt.close(fig)

    # 4. Correlation Heatmap
    df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'region'],
                                drop_first=True)
    bool_cols = df_encoded.select_dtypes('bool').columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)
    corr = df_encoded.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.5,
                cbar_kws={'shrink': 0.75},
                annot=True, fmt='.2f', annot_kws={'fontsize': 8}, ax=ax)
    ax.set_title('Feature Correlation Heatmap', fontweight='bold',
                 fontsize=16)
    plt.tight_layout()
    plots['correlation_heatmap'] = fig
    plt.close(fig)

    # 5. Charges vs Age
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        df['age'], df['charges'],
        c=df['smoker'].map({'yes': 1, 'no': 0}),
        cmap='RdYlBu_r', alpha=0.6, s=50, edgecolors='w', linewidth=0.5)
    ax.set_title('Charges vs Age (colored by Smoking Status)',
                 fontweight='bold')
    ax.set_xlabel('Age')
    ax.set_ylabel('Annual Charges (USD)')
    cbar = plt.colorbar(scatter, ax=ax, ticks=[0, 1])
    cbar.set_ticklabels(['Non-Smoker', 'Smoker'])
    plt.tight_layout()
    plots['charges_vs_age'] = fig
    plt.close(fig)

    # 6. BMI vs Charges
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        df['bmi'], df['charges'],
        c=df['smoker'].map({'yes': 1, 'no': 0}),
        cmap='RdYlBu_r', alpha=0.6, s=50, edgecolors='w', linewidth=0.5)
    ax.set_title('BMI vs Charges (colored by Smoking Status)',
                 fontweight='bold')
    ax.set_xlabel('BMI (Body Mass Index)')
    ax.set_ylabel('Annual Charges (USD)')
    cbar = plt.colorbar(scatter, ax=ax, ticks=[0, 1])
    cbar.set_ticklabels(['Non-Smoker', 'Smoker'])
    ax.axvline(x=30, color=COLORS[3], linestyle='--', alpha=0.5,
               label='Obese')
    ax.axvline(x=25, color=COLORS[2], linestyle='--', alpha=0.5,
               label='Overweight')
    ax.axvline(x=18.5, color=COLORS[1], linestyle='--', alpha=0.5,
               label='Underweight')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plots['bmi_vs_charges'] = fig
    plt.close(fig)

    return plots


@st.cache_resource(show_spinner='Generating performance plots...')
def generate_perf_plots(_results, _scaler):
    """Generate model performance plots only."""
    plots = {}
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    for col in ['sex', 'smoker', 'region']:
        df[col] = df[col].str.lower().str.strip()

    names = list(_results.keys())
    r2_scores = [_results[n]['r2'] for n in names]
    mae_scores = [_results[n]['mae'] for n in names]
    rmse_scores = [_results[n]['rmse'] for n in names]

    # 7. R² Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, r2_scores, color=COLORS[:len(names)],
                  alpha=0.85, edgecolor='white', linewidth=1.2)
    ax.set_title('Model Comparison — R² Score (higher is better)',
                 fontweight='bold')
    ax.set_ylabel('R² Score')
    ax.set_ylim(0, 1)
    for bar, score in zip(bars, r2_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{score:.4f}', ha='center', va='bottom',
                fontweight='bold', fontsize=10)
    plt.tight_layout()
    plots['r2_comparison'] = fig
    plt.close(fig)

    # 8. MAE Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, mae_scores, color=COLORS[:len(names)],
                  alpha=0.85, edgecolor='white', linewidth=1.2)
    ax.set_title('Model Comparison — Mean Absolute Error (lower is better)',
                 fontweight='bold')
    ax.set_ylabel('MAE (USD)')
    for bar, score in zip(bars, mae_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'${score:,.0f}', ha='center', va='bottom',
                fontweight='bold', fontsize=10)
    plt.tight_layout()
    plots['mae_comparison'] = fig
    plt.close(fig)

    # 9. RMSE Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, rmse_scores, color=COLORS[:len(names)],
                  alpha=0.85, edgecolor='white', linewidth=1.2)
    ax.set_title('Model Comparison — Root Mean Squared Error '
                 '(lower is better)', fontweight='bold')
    ax.set_ylabel('RMSE (USD)')
    for bar, score in zip(bars, rmse_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'${score:,.0f}', ha='center', va='bottom',
                fontweight='bold', fontsize=10)
    plt.tight_layout()
    plots['rmse_comparison'] = fig
    plt.close(fig)

    # 10. Actual vs Predicted (best model)
    best_name = max(_results, key=lambda k: _results[k]['r2'])
    df_model = pd.get_dummies(
        df, columns=['sex', 'smoker', 'region'], drop_first=True)
    bool_cols = df_model.select_dtypes('bool').columns
    df_model[bool_cols] = df_model[bool_cols].astype(int)

    def bmi_cat(bmi):
        if bmi < 18.5:
            return 'underweight'
        elif bmi < 25:
            return 'normal'
        elif bmi < 30:
            return 'overweight'
        return 'obese'

    df_model['bmi_category'] = df['bmi'].apply(bmi_cat)
    df_model = pd.get_dummies(df_model, columns=['bmi_category'],
                              drop_first=True)
    bool_cols = df_model.select_dtypes('bool').columns
    df_model[bool_cols] = df_model[bool_cols].astype(int)
    df_model['smoker_bmi_interaction'] = df_model['smoker_yes'] * df['bmi']

    fcols = [c for c in df_model.columns if c != 'charges']
    X_all = df_model[fcols]
    y_all = df['charges']
    _, X_test, _, y_test = train_test_split(X_all, y_all, test_size=0.2,
                                            random_state=42)

    model_info = _results[best_name]
    if model_info['needs_scaler']:
        X_test_s = _scaler.transform(X_test)
        y_pred = model_info['model'].predict(X_test_s)
    else:
        y_pred = model_info['model'].predict(X_test)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.5, color=COLORS[0],
               s=40, edgecolors='w', linewidth=0.5)
    min_v = min(y_test.min(), y_pred.min())
    max_v = max(y_test.max(), y_pred.max())
    ax.plot([min_v, max_v], [min_v, max_v], 'r--', linewidth=2, alpha=0.7,
            label='Perfect Prediction')
    ax.set_title(f'Actual vs Predicted Charges\n({best_name})',
                 fontweight='bold')
    ax.set_xlabel('Actual Charges (USD)')
    ax.set_ylabel('Predicted Charges (USD)')
    ax.legend()
    r2 = r2_score(y_test, y_pred)
    ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      alpha=0.8))
    plt.tight_layout()
    plots['actual_vs_predicted'] = fig
    plt.close(fig)

    # 11. Feature Importance
    rf_model = _results.get('Random Forest', {}).get('model')
    if rf_model and hasattr(rf_model, 'feature_importances_'):
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1][:12]
        fig, ax = plt.subplots(figsize=(9, 6))
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(indices)))
        bars = ax.barh(range(len(indices)),
                       importances[indices][::-1],
                       color=colors[::-1], edgecolor='white')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([fcols[i] for i in indices[::-1]])
        ax.set_title('Feature Importance (Random Forest)',
                     fontweight='bold')
        ax.set_xlabel('Relative Importance')
        for bar, imp in zip(bars, importances[indices][::-1]):
            ax.text(bar.get_width() + 0.002,
                    bar.get_y() + bar.get_height() / 2,
                    f'{imp:.3f}', ha='left', va='center', fontsize=9)
        plt.tight_layout()
        plots['feature_importance'] = fig
        plt.close(fig)

    return plots


# ═══════════════════════════════════════════════════════════════════════
#  INIT (runs once, cached)
# ═══════════════════════════════════════════════════════════════════════

models_dict, scaler, feature_cols, metrics = init_models_and_data()

# Best model name
best_model_name = max(metrics, key=lambda k: metrics[k]['r2'])

# ═══════════════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ═══════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    /* ── Base ─────────────────────────────────────────── */
    .stApp {
        background: linear-gradient(135deg, #eef2ff 0%, #e0f2fe 50%, #f0fdf4 100%);
    }

    /* ── Header Banner ────────────────────────────────── */
    .app-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        padding: 28px 24px 22px;
        border-radius: 0 0 20px 20px;
        text-align: center;
        color: white;
        margin: -4.5rem 0 1.5rem 0;
        position: relative;
        left: -3.5rem;
        width: calc(100% + 7rem);
        position: relative;
        overflow: hidden;
    }
    .app-header::before {
        content: '';
        position: absolute;
        inset: 0;
        background: radial-gradient(circle at 20% 50%, rgba(37,99,235,0.15) 0%, transparent 50%),
                    radial-gradient(circle at 80% 50%, rgba(6,182,212,0.1) 0%, transparent 50%);
        pointer-events: none;
    }
    .app-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0 0 4px;
        letter-spacing: -0.02em;
        position: relative;
    }
    .app-header h1 .hl {
        background: linear-gradient(135deg, #60a5fa, #22d3ee);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .app-header p {
        color: #94a3b8;
        font-size: 1rem;
        margin: 0;
        position: relative;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255,255,255,0.1);
        backdrop-filter: blur(8px);
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
        color: #cbd5e1;
        margin-bottom: 10px;
        border: 1px solid rgba(255,255,255,0.1);
        position: relative;
    }
    .badge .dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10b981;
        display: inline-block;
        animation: pulse 2s ease-in-out infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }

    /* ── Cards ────────────────────────────────────────── */
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    div[data-testid="stMetric"] > div:first-child {
        font-size: 0.8rem;
        color: #64748b;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    div[data-testid="stMetric"] > div:nth-child(2) {
        font-size: 1.6rem !important;
        font-weight: 800 !important;
        color: #0f172a !important;
    }

    /* ── Dataframes ───────────────────────────────────── */
    [data-testid="stDataFrame"] {
        background: white;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        overflow: hidden;
    }

    /* ── Tabs ─────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: white;
        padding: 4px 8px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
        margin: 0 0 16px 0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 6px 18px;
        font-size: 0.88rem;
        font-weight: 500;
        color: #64748b;
        transition: all 0.2s;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #f1f5f9;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background: #dbeafe !important;
        color: #2563eb !important;
        font-weight: 600;
    }

    /* ── Buttons ──────────────────────────────────────── */
    .stButton button {
        width: 100%;
        background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 8px 24px !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.2s !important;
    }
    .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37,99,235,0.4) !important;
    }
    .stButton button:active {
        transform: translateY(0);
    }

    /* ── Selects / Inputs ─────────────────────────────── */
    div[data-baseweb="select"] > div {
        border-radius: 9px !important;
        border: 1.5px solid #e2e8f0 !important;
    }
    div[data-baseweb="select"] > div:focus-within {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px #dbeafe !important;
    }
    input[type="number"] {
        border-radius: 9px !important;
        border: 1.5px solid #e2e8f0 !important;
    }
    input[type="number"]:focus {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px #dbeafe !important;
    }

    /* ── Result card ──────────────────────────────────── */
    .result-card {
        background: linear-gradient(135deg, #f0f9ff, #eff6ff);
        border: 1px solid #bfdbfe;
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        margin-top: 8px;
        animation: fadeIn 0.4s ease;
    }
    .result-card .label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 4px;
    }
    .result-card .amount {
        font-size: 2.8rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .result-card .amount .currency {
        font-size: 1.6rem;
        color: #94a3b8;
    }
    .result-card .model-name {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: 4px;
    }
    .result-card .model-name strong {
        color: #475569;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* ── Insight box ──────────────────────────────────── */
    .insight-box {
        background: linear-gradient(135deg, #f0f9ff, #e0f2fe);
        border: 1px solid #bae6fd;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 20px;
    }
    .insight-box .title {
        font-weight: 700;
        color: #0369a1;
        font-size: 0.9rem;
        display: flex;
        align-items: center;
        gap: 6px;
        margin-bottom: 4px;
    }
    .insight-box p {
        font-size: 0.9rem;
        color: #0c4a6e;
        margin: 0;
        line-height: 1.6;
    }

    /* ── About cards ──────────────────────────────────── */
    .about-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 22px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        height: 100%;
        transition: box-shadow 0.2s;
    }
    .about-card:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .about-card .icon {
        font-size: 2rem;
        margin-bottom: 8px;
    }
    .about-card h3 {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 8px;
    }
    .about-card p, .about-card li {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.7;
    }
    .about-card ul {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    .about-card ul li {
        padding: 3px 0 3px 18px;
        position: relative;
    }
    .about-card ul li::before {
        content: '▸';
        position: absolute;
        left: 0;
        color: #2563eb;
        font-weight: 700;
    }

    /* ── Footer ───────────────────────────────────────── */
    .app-footer {
        text-align: center;
        padding: 20px;
        color: #94a3b8;
        font-size: 0.82rem;
        margin-top: 20px;
    }
    .app-footer a {
        color: #64748b;
        text-decoration: none;
    }
    .app-footer a:hover {
        color: #334155;
        text-decoration: underline;
    }

    /* ── Plot captions ────────────────────────────────── */
    .plot-label {
        font-weight: 600;
        font-size: 0.9rem;
        color: #1e293b;
        margin: 4px 0 2px;
    }
    .plot-desc {
        font-size: 0.8rem;
        color: #64748b;
        margin: 0 0 16px;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="app-header">
    <div class="badge">
        <span class="dot"></span>
        ML Model Demo · scikit-learn
    </div>
    <h1>🏥 Medical Insurance <span class="hl">Cost Predictor</span></h1>
    <p>Compare 4 regression models side-by-side to estimate annual insurance charges</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════════════════

tab_home, tab_eda, tab_perf, tab_about = st.tabs(
    ['🏠  Predictor', '📊  EDA', '📈  Model Performance', 'ℹ️  About']
)

# ════════════════════════════════════════════════════════════════════════
#  TAB 1 — HOME / PREDICTOR
# ════════════════════════════════════════════════════════════════════════

with tab_home:
    col_form, col_side = st.columns([1.3, 1], gap='large')

    with col_form:
        st.markdown('<div class="card-title">📋 Patient Information</div>',
                    unsafe_allow_html=True)

        model_name = st.selectbox(
            'Select Model',
            options=list(models_dict.keys()),
            index=list(models_dict.keys()).index(best_model_name)
        )

        row1 = st.columns(2)
        with row1[0]:
            age = st.number_input('Age', min_value=18, max_value=100,
                                  value=35, step=1)
        with row1[1]:
            bmi = st.number_input('BMI', min_value=10.0, max_value=60.0,
                                  value=28.5, step=0.1, format='%.1f')

        row2 = st.columns(2)
        with row2[0]:
            children = st.number_input('Children', min_value=0, max_value=10,
                                       value=1, step=1)
        with row2[1]:
            sex = st.selectbox('Sex', options=['male', 'female'])

        row3 = st.columns(2)
        with row3[0]:
            smoker = st.selectbox('Smoker', options=['no', 'yes'])
        with row3[1]:
            region = st.selectbox('Region',
                                  options=['northeast', 'northwest',
                                           'southeast', 'southwest'])

        predict_clicked = st.button('💰 Predict Insurance Cost',
                                    type='primary', use_container_width=True)

        # ── Prediction result ──────────────────────────────────────
        if predict_clicked:
            with st.spinner('Calculating...'):
                features = compute_feature_vector(
                    age, sex, bmi, children, smoker, region, feature_cols)
                info = models_dict[model_name]
                if info['needs_scaler']:
                    feat_scaled = scaler.transform(features)
                    pred = info['model'].predict(feat_scaled)[0]
                else:
                    pred = info['model'].predict(features)[0]

            st.markdown(f"""
            <div class="result-card">
                <div class="label">Predicted Annual Insurance Cost</div>
                <div class="amount">
                    <span class="currency">$</span>{pred:,.2f}
                </div>
                <div class="model-name">
                    Model: <strong>{model_name}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── RIGHT COLUMN: Metrics + Dataset Info ──────────────────────
    with col_side:
        st.markdown('### 📊 Model Performance')

        # Metric cards in a grid
        best_r2 = max(metrics.values(), key=lambda m: m['r2'])['r2']
        best_r2_name = max(metrics, key=lambda k: metrics[k]['r2'])
        best_mae = min(metrics.values(), key=lambda m: m['mae'])['mae']
        best_mae_name = min(metrics, key=lambda k: metrics[k]['mae'])
        best_rmse = min(metrics.values(), key=lambda m: m['rmse'])['rmse']
        best_rmse_name = min(metrics, key=lambda k: metrics[k]['rmse'])

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric('Best R²', f'{best_r2:.4f}', best_r2_name)
        mc2.metric('Best MAE', f'${best_mae:,.0f}', best_mae_name)
        mc3.metric('Best RMSE', f'${best_rmse:,.0f}', best_rmse_name)

        # Metrics table
        df_metrics = pd.DataFrame([
            {
                'Model': name,
                'R²': f'{m["r2"]:.4f}',
                'MAE': f'${m["mae"]:,.0f}',
                'RMSE': f'${m["rmse"]:,.0f}',
                'Best': '🏆' if name == best_model_name else ''
            }
            for name, m in metrics.items()
        ])
        st.dataframe(df_metrics.set_index('Model'), use_container_width=True,
                     hide_index=False)

        st.markdown("""
        <div style="font-size:0.8rem; color:#94a3b8; text-align:center; margin-top:4px;">
            <strong style="color:#64748b;">Methodology:</strong>
            80/20 train-test split · 12 engineered features · 4 regression models
        </div>
        """, unsafe_allow_html=True)

        # Feature tags
        st.markdown("""
        <div style="display:flex; flex-wrap:wrap; gap:4px; margin-top:10px;">
            <span style="background:#f1f5f9;padding:3px 10px;border-radius:6px;font-size:0.75rem;color:#475569;">
                <span style="color:#94a3b8;">Features:</span> Age
            </span>
            <span style="background:#f1f5f9;padding:3px 10px;border-radius:6px;font-size:0.75rem;color:#475569;">BMI</span>
            <span style="background:#f1f5f9;padding:3px 10px;border-radius:6px;font-size:0.75rem;color:#475569;">Children</span>
            <span style="background:#f1f5f9;padding:3px 10px;border-radius:6px;font-size:0.75rem;color:#475569;">Sex</span>
            <span style="background:#f1f5f9;padding:3px 10px;border-radius:6px;font-size:0.75rem;color:#475569;">Smoker</span>
            <span style="background:#f1f5f9;padding:3px 10px;border-radius:6px;font-size:0.75rem;color:#475569;">Region</span>
            <span style="background:#f1f5f9;padding:3px 10px;border-radius:6px;font-size:0.75rem;color:#475569;">BMI Category</span>
            <span style="background:#f1f5f9;padding:3px 10px;border-radius:6px;font-size:0.75rem;color:#475569;">Smoker×BMI</span>
        </div>
        """, unsafe_allow_html=True)

        # Dataset info card
        st.markdown("""
        <div style="margin-top:20px;">
            <h4 style="font-size:1rem; margin-bottom:8px;">📂 Dataset</h4>
            <table style="width:100%; font-size:0.85rem; border-collapse:collapse;">
                <tr><td style="font-weight:600; padding:6px 10px; border-bottom:1px solid #f1f5f9;">Source</td>
                    <td style="padding:6px 10px; border-bottom:1px solid #f1f5f9;">Kaggle Medical Cost</td></tr>
                <tr><td style="font-weight:600; padding:6px 10px; border-bottom:1px solid #f1f5f9;">Records</td>
                    <td style="padding:6px 10px; border-bottom:1px solid #f1f5f9;">1,337 (after cleaning)</td></tr>
                <tr><td style="font-weight:600; padding:6px 10px; border-bottom:1px solid #f1f5f9;">Target</td>
                    <td style="padding:6px 10px; border-bottom:1px solid #f1f5f9;">Annual charges (USD)</td></tr>
                <tr><td style="font-weight:600; padding:6px 10px;">Features</td>
                    <td style="padding:6px 10px;">6 raw → 12 engineered</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════
#  TAB 2 — EDA
# ════════════════════════════════════════════════════════════════════════

with tab_eda:
    st.markdown("""
    <div style="text-align:center; margin-bottom:16px;">
        <div style="font-size:2.2rem; margin-bottom:4px;">📊</div>
        <h2 style="font-size:1.8rem; font-weight:800; color:#0f172a; margin:0;">Exploratory Data Analysis</h2>
        <p style="color:#64748b; font-size:1rem; max-width:650px; margin:4px auto 0;">
            Visual exploration of the insurance dataset to understand patterns, distributions, and relationships
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Generate EDA plots on first visit to this tab
    all_plots = generate_eda_plots()

    eda_plots = [
        ('charges_distribution', '📈', 'Distribution of Insurance Charges',
         'Right-skewed distribution with most charges clustered below $15,000 '
         'and a long tail up to $63,000. Median is ~$9,382, mean is ~$13,270.'),
        ('charges_by_smoker', '🚬', 'Charges by Smoking Status',
         'Smokers have significantly higher and more variable charges '
         '(mean ~$32,000) compared to non-smokers (mean ~$8,400). '
         'Clear evidence that smoking is the #1 cost driver.'),
        ('charges_by_region', '🗺️', 'Charges by Region',
         'The Southeast region shows slightly higher median charges and more '
         'outliers. Regional differences are relatively small compared to the smoker effect.'),
        ('correlation_heatmap', '🔗', 'Feature Correlation Heatmap',
         'Smoker status has the strongest positive correlation with charges (r ≈ 0.79). '
         'Age and BMI show moderate correlations. The smoker×BMI interaction term captures combined effects.'),
        ('charges_vs_age', '📅', 'Charges vs Age (by Smoking Status)',
         'Non-smokers have low, slowly increasing charges with age. Smokers show much '
         'higher charges with age and a wider spread — the gap widens as people get older.'),
        ('bmi_vs_charges', '⚖️', 'BMI vs Charges (by Smoking Status)',
         'For non-smokers, BMI has little effect on charges. For smokers, higher BMI '
         'amplifies costs dramatically — justifying the smoker×BMI interaction feature.'),
    ]

    st.markdown("""
    <div class="insight-box">
        <div class="title">💡 Key Insights</div>
        <p>The dataset contains <strong>1,337 records</strong> of medical insurance beneficiaries.
        Smoking status is the <strong>strongest predictor</strong> of charges — smokers pay 3-4× more
        on average. The distribution of charges is <strong>right-skewed</strong>, with most people
        having lower costs and a tail of very high-cost individuals.</p>
    </div>
    """, unsafe_allow_html=True)

    # 2x3 grid of plots
    for i in range(0, len(eda_plots), 2):
        row = st.columns(2)
        for j in range(2):
            if i + j < len(eda_plots):
                key, emoji, title, desc = eda_plots[i + j]
                with row[j]:
                    if key in all_plots:
                        st.pyplot(all_plots[key], use_container_width=True)
                    st.markdown(
                        f'<div class="plot-label">{emoji} {title}</div>',
                        unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="plot-desc">{desc}</div>',
                        unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════
#  TAB 3 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════

with tab_perf:
    st.markdown("""
    <div style="text-align:center; margin-bottom:16px;">
        <div style="font-size:2.2rem; margin-bottom:4px;">📈</div>
        <h2 style="font-size:1.8rem; font-weight:800; color:#0f172a; margin:0;">Model Performance Comparison</h2>
        <p style="color:#64748b; font-size:1rem; max-width:650px; margin:4px auto 0;">
            Detailed evaluation of 4 regression models using R², MAE, and RMSE metrics
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Generate performance plots on first visit to this tab
    all_plots = generate_perf_plots(models_dict, scaler)

    # Summary stats
    perf_cols = st.columns(4)
    for i, (name, m) in enumerate(metrics.items()):
        is_best = (name == best_model_name)
        with perf_cols[i]:
            st.markdown(
                f'<div style="background:{"#eff6ff" if is_best else "white"};'
                f'border:1px solid {"#93c5fd" if is_best else "#e2e8f0"};'
                f'border-radius:12px;padding:16px;text-align:center;'
                f'box-shadow:0 1px 3px rgba(0,0,0,0.05);">'
                f'<div style="font-size:1.8rem;font-weight:800;color:{"#2563eb" if is_best else "#0f172a"};">'
                f'{m["r2"]:.4f}</div>'
                f'<div style="font-size:0.78rem;color:#64748b;font-weight:500;">R² Score</div>'
                f'<div style="font-size:0.75rem;color:#94a3b8;margin-top:4px;">'
                f'{name}{" 🏆" if is_best else ""}</div></div>',
                unsafe_allow_html=True)

    st.markdown(f"""
    <div class="insight-box">
        <div class="title">💡 Key Findings</div>
        <p><strong>Random Forest</strong> achieves the highest R²
        ({metrics["Random Forest"]["r2"]:.4f}), making it the best model
        for this dataset. Polynomial Regression (degree 2) comes second, suggesting
        some non-linear relationships. Linear Regression struggles because of the
        complex interaction between smoking and BMI. Decision Tree underperforms
        due to overfitting despite depth constraints.</p>
    </div>
    """, unsafe_allow_html=True)

    perf_plots = [
        ('r2_comparison', '🎯', 'R² Score Comparison',
         'R² measures how much variance in insurance costs the model explains. '
         f'Random Forest explains ~{metrics["Random Forest"]["r2"] * 100:.1f}% '
         'of the variance — the best performer.'),
        ('mae_comparison', '💰', 'Mean Absolute Error Comparison',
         'MAE is the average prediction error in dollars. '
         f'Best: {best_mae_name} with ${best_mae:,.0f}.'),
        ('rmse_comparison', '📏', 'Root Mean Squared Error Comparison',
         'RMSE penalizes large errors more heavily than MAE. A large gap between '
         'MAE and RMSE indicates the model makes some very wrong predictions.'),
        ('actual_vs_predicted', '⚡', 'Actual vs Predicted (Best Model)',
         'Points close to the red dashed line = perfect predictions. The scatter '
         'shows strong alignment for low-cost cases, with more spread at higher charges.'),
        ('feature_importance', '🔍', 'Feature Importance (Random Forest)',
         'The top features are: <strong>smoker_yes</strong>, '
         '<strong>smoker_bmi_interaction</strong>, and <strong>age</strong>. '
         'This confirms smoking as the dominant factor in insurance cost prediction.'),
    ]

    for i in range(0, len(perf_plots), 2):
        row = st.columns(2)
        for j in range(2):
            if i + j < len(perf_plots):
                key, emoji, title, desc = perf_plots[i + j]
                with row[j]:
                    if key in all_plots:
                        st.pyplot(all_plots[key], use_container_width=True)
                    st.markdown(
                        f'<div class="plot-label">{emoji} {title}</div>',
                        unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="plot-desc">{desc}</div>',
                        unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
#  TAB 4 — ABOUT
# ════════════════════════════════════════════════════════════════════════

with tab_about:
    st.markdown("""
    <div style="text-align:center; margin-bottom:24px;">
        <div style="font-size:2.2rem; margin-bottom:4px;">ℹ️</div>
        <h2 style="font-size:1.8rem; font-weight:800; color:#0f172a; margin:0;">About This Project</h2>
        <p style="color:#64748b; font-size:1rem; max-width:650px; margin:4px auto 0;">
            A machine learning web application that predicts medical insurance costs
            using regression models
        </p>
    </div>
    """, unsafe_allow_html=True)

    about_c1, about_c2 = st.columns(2, gap='large')

    with about_c1:
        st.markdown("""
        <div class="about-card">
            <div class="icon">🎯</div>
            <h3>Project Goal</h3>
            <p>Build an interactive web application that demonstrates how different machine
            learning models can predict annual medical insurance costs based on personal
            attributes. Users can input their details and get instant predictions, while
            comparing the performance of 4 different regression algorithms side-by-side.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="about-card" style="margin-top:16px;">
            <div class="icon">🔬</div>
            <h3>Methodology</h3>
            <ul>
                <li>80/20 train-test split for evaluation</li>
                <li>12 engineered features from 6 raw attributes</li>
                <li>One-hot encoding for categorical variables</li>
                <li>BMI categorization (underweight → obese)</li>
                <li>Smoker×BMI interaction term</li>
                <li>StandardScaler normalization for Linear Regression</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="about-card" style="margin-top:16px;">
            <div class="icon">📊</div>
            <h3>The Dataset</h3>
            <p>Kaggle's <strong>Medical Cost Personal Dataset</strong> contains 1,338 records
            with 6 features: age, sex, BMI, children, smoking status, and region. The target
            variable is annual medical insurance charges in USD. After cleaning (removing
            duplicates), 1,337 records remain.</p>
        </div>
        """, unsafe_allow_html=True)

    with about_c2:
        st.markdown("""
        <div class="about-card">
            <div class="icon">📦</div>
            <h3>Tech Stack</h3>
            <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">
                <span style="background:#dbeafe;color:#2563eb;padding:5px 14px;border-radius:20px;font-size:0.8rem;font-weight:600;">Python</span>
                <span style="background:#d1fae5;color:#065f46;padding:5px 14px;border-radius:20px;font-size:0.8rem;font-weight:600;">Streamlit</span>
                <span style="background:#fef3c7;color:#92400e;padding:5px 14px;border-radius:20px;font-size:0.8rem;font-weight:600;">scikit-learn</span>
                <span style="background:#dbeafe;color:#2563eb;padding:5px 14px;border-radius:20px;font-size:0.8rem;font-weight:600;">pandas</span>
                <span style="background:#d1fae5;color:#065f46;padding:5px 14px;border-radius:20px;font-size:0.8rem;font-weight:600;">NumPy</span>
                <span style="background:#ede9fe;color:#5b21b6;padding:5px 14px;border-radius:20px;font-size:0.8rem;font-weight:600;">matplotlib</span>
                <span style="background:#fef3c7;color:#92400e;padding:5px 14px;border-radius:20px;font-size:0.8rem;font-weight:600;">seaborn</span>
            </div>
            <p>All models are trained using <strong>scikit-learn</strong>, data is processed
            with <strong>pandas</strong>, visualizations use <strong>matplotlib & seaborn</strong>,
            and the app is built with <strong>Streamlit</strong>.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="about-card" style="margin-top:16px;">
            <div class="icon">🧠</div>
            <h3>Models Used</h3>
            <ul>
                <li><strong>Linear Regression</strong> — Baseline interpretable model</li>
                <li><strong>Random Forest</strong> — Ensemble of 100 decision trees</li>
                <li><strong>Polynomial Regression</strong> — Degree-2 non-linear features</li>
                <li><strong>Decision Tree</strong> — Simple rule-based model (depth=5)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="about-card" style="margin-top:16px;">
            <div class="icon">🚀</div>
            <h3>Future Improvements</h3>
            <ul>
                <li>Cross-validation for more robust metrics</li>
                <li>Hyperparameter tuning via GridSearchCV</li>
                <li>Try advanced models (XGBoost, LightGBM)</li>
                <li>Log-transform the target variable</li>
                <li>Deploy to cloud (Streamlit Community Cloud)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="app-footer">
    Built with ❤️ using scikit-learn &amp; Streamlit ·
    <a href="https://www.kaggle.com/datasets/mirichoi0218/insurance" target="_blank">
        Kaggle Dataset
    </a>
</div>
""", unsafe_allow_html=True)
