"""
EHR 資料分析與可視化 (特徵重要性 + 預測分析)

生成以下圖表（繁體中文標題）：
1. 模型特徵重要性 (model_feature_importance):
   - 5個模型各一個資料夾
   - 每個資料夾內：feature_importance.png + .csv

2. 預測分析 (prediction_error_analysis):
   - 誤差分布對比 (5個模型)
   - 成功率對比 (5個模型)

"""

import subprocess as _sp, sys as _sys

_required = {
    'pandas': 'pandas',
    'numpy': 'numpy',
    'scikit-learn': 'sklearn',
    'xgboost': 'xgboost',
    'matplotlib': 'matplotlib',
    'seaborn': 'seaborn',
    'openpyxl': 'openpyxl',
}
for _pkg, _imp in _required.items():
    try:
        __import__(_imp)
    except ImportError:
        print(f'正在安裝 {_pkg}...')
        _sp.check_call([_sys.executable, '-m', 'pip', 'install', _pkg, '-q'])

import sys
import io
import os
import warnings

warnings.filterwarnings('ignore')

# 解決 Windows 中文編碼問題
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from pathlib import Path
import pickle

# ============================================================================
# 中文字體設置 - 使用 FontProperties 確保中文正確顯示
# ============================================================================
_font_candidates = [
    r'C:\Windows\Fonts\msyh.ttc',      # 微軟雅黑
    r'C:\Windows\Fonts\msyhbd.ttc',     # 微軟雅黑 粗體
    r'C:\Windows\Fonts\msjh.ttc',       # 微軟正黑體
    r'C:\Windows\Fonts\simsun.ttc',     # 宋體
    r'C:\Windows\Fonts\kaiu.ttf',       # 標楷體
]

FONT_PROP = None
FONT_PROP_BOLD = None
for _fp in _font_candidates:
    if os.path.exists(_fp):
        FONT_PROP = fm.FontProperties(fname=_fp, size=12)
        FONT_PROP_BOLD = fm.FontProperties(fname=_fp, size=14, weight='bold')
        break

# 同時設定 rcParams
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Microsoft JhengHei', 'SimSun', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 11

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Microsoft JhengHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11
plt.rcParams['figure.autolayout'] = True
plt.rcParams['savefig.facecolor'] = 'white'

sns.set_style('whitegrid')
sns.set_palette('husl')

# ★ sns.set_style 會覆蓋字體設定，必須在之後重新設定
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Microsoft JhengHei', 'SimSun', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Microsoft JhengHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 90)
print("EHR 資料分析與可視化 (特徵重要性 + 預測分析)")
print("=" * 90)

# ============================================================================
# 載入資料與模型
# ============================================================================
print("\n【載入資料與模型】")
print("-" * 90)

data_dir = Path('processed_data')
model_dir = Path('models')
output_base = Path('outputs')
output_feature_importance = output_base / 'model_feature_importance'
output_analysis = output_base / 'prediction_error_analysis'

# 建立輸出資料夾
output_feature_importance.mkdir(parents=True, exist_ok=True)
output_analysis.mkdir(parents=True, exist_ok=True)

model_names = ['1_Linear Regression', '2_Ridge Regression', '3_Decision Tree',
               '4_Random Forest', '5_XGBoost']

for model_name in model_names:
    (output_feature_importance / model_name).mkdir(parents=True, exist_ok=True)

# 載入數據
try:
    X_test = pd.read_csv(data_dir / 'X_test.csv')
    y_test_df = pd.read_csv(data_dir / 'y_test.csv', header=None)
    y_test = y_test_df.iloc[:, 0].values.astype(float).astype(int)

    with open(data_dir / 'feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)

    print(f"✓ 測試集: {X_test.shape}")
    print(f"✓ 目標值: {y_test.shape}")
except Exception as e:
    print(f"❌ 載入失敗: {e}")
    exit(1)

# ============================================================================
# EDA 圖表已由 data_preprocessing.py 生成
# ============================================================================
print("\n【EDA 圖表 (已在 data_preprocessing.py 中生成)】")
print("-" * 90)
print("  ✓ 缺失值分布圖")
print("  ✓ 相關性熱力圖")
print("  ✓ 診斷組別 Boxplot")
print("  ✓ 住院天數直方圖 + KDE")

# ============================================================================
# 生成特徵重要性圖表 (5個模型)
# ============================================================================
print("\n【生成特徵重要性圖表 (5個模型)】")
print("-" * 90)

trained_models = {}
for model_name in model_names:
    try:
        with open(model_dir / f'{model_name}.pkl', 'rb') as f:
            trained_models[model_name] = pickle.load(f)
    except Exception as e:
        print(f"  ⚠ 無法載入 {model_name}: {e}")

for model_name in model_names:
    if model_name not in trained_models:
        continue

    model = trained_models[model_name]
    model_type = type(model).__name__

    # 提取特徵重要性
    if model_type in ['LinearRegression', 'Ridge']:
        importance = np.abs(model.coef_)
    elif model_type in ['DecisionTreeRegressor', 'RandomForestRegressor', 'XGBRegressor']:
        importance = model.feature_importances_
    else:
        continue

    # 建立 DataFrame 並儲存 CSV
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=True)

    csv_dir = output_feature_importance / model_name
    importance_df.to_csv(csv_dir / 'feature_importance.csv', index=False)

    # 繪製特徵重要性圖
    fig, ax = plt.subplots(figsize=(12, max(8, len(importance_df) * 0.2)))
    colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
    ax.barh(range(len(importance_df)), importance_df['Importance'].values,
            color=colors, edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(importance_df)))
    ax.set_yticklabels(importance_df['Feature'].values, fontsize=9)

    ax.set_xlabel('重要性分數', fontproperties=FONT_PROP, fontsize=12)

    model_display_name = model_name.split('_', 1)[1]
    title = f'{model_display_name}\n特徵重要性排序'
    ax.set_title(title, fontproperties=FONT_PROP_BOLD, fontsize=13, pad=20, loc='center')
    ax.grid(True, alpha=0.3, axis='x')

    plt.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.08)
    plt.savefig(csv_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ {model_display_name}")

# ============================================================================
# 生成五個模型共同特徵重要性排名圖 (標準化平均重要性)
# 算法：每個特徵在每個模型的值 / 該模型特徵重要性平均，對 5 個模型取平均
#       分數越大 = 整體越重要
# ============================================================================
print("\n【生成五個模型共同特徵重要性排名圖】")
print("-" * 90)

# 計算標準化平均重要性
normalized_scores = np.zeros(len(feature_names))
n_valid_models = 0

for model_name in model_names:
    if model_name not in trained_models:
        continue

    model = trained_models[model_name]
    model_type = type(model).__name__

    if model_type in ['LinearRegression', 'Ridge']:
        imp = np.abs(model.coef_)
    elif model_type in ['DecisionTreeRegressor', 'RandomForestRegressor', 'XGBRegressor']:
        imp = model.feature_importances_
    else:
        continue

    mean_imp = imp.mean()
    if mean_imp == 0:
        continue

    # 每個特徵的值 / 該模型特徵重要性平均（消除單位差異）
    normalized_scores += imp / mean_imp
    n_valid_models += 1

normalized_scores /= n_valid_models

# 建立 DataFrame 並排序（越大越重要）
normalized_df = pd.DataFrame({
    'Feature': feature_names,
    '標準化平均重要性': normalized_scores
}).sort_values('標準化平均重要性', ascending=False).reset_index(drop=True)

# 繪圖時由小到大排 (最重要在最下方 → barh 視覺上最重要在最下方)
normalized_df_plot = normalized_df.sort_values('標準化平均重要性', ascending=True)

# 儲存 CSV
csv_path = output_feature_importance / 'combined_feature_importance_rank_sum.csv'
normalized_df.to_csv(csv_path, index=False)
print(f"  ✓ 共同重要性 CSV 已保存: {csv_path.name}")

# 繪製圖表
fig, ax = plt.subplots(figsize=(12, max(8, len(normalized_df_plot) * 0.2)))
colors = plt.cm.viridis(np.linspace(0, 1, len(normalized_df_plot)))
ax.barh(range(len(normalized_df_plot)), normalized_df_plot['標準化平均重要性'].values,
        color=colors, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(normalized_df_plot)))
ax.set_yticklabels(normalized_df_plot['Feature'].values, fontsize=9)

ax.set_xlabel('標準化平均重要性 (越大越重要)', fontproperties=FONT_PROP, fontsize=12)

title = '五個模型共同特徵重要性排名\n(各模型標準化後平均，越大越重要)'
ax.set_title(title, fontproperties=FONT_PROP_BOLD, fontsize=13, pad=20, loc='center')
ax.grid(True, alpha=0.3, axis='x')

plt.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.08)
plt.savefig(output_feature_importance / 'combined_feature_importance_rank_sum.png',
            dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 共同特徵重要性排名圖已保存")

# 顯示前 10 名
print(f"\n  【前 10 重要特徵 (標準化平均重要性最高)】:")
for i, row in normalized_df.head(10).iterrows():
    print(f"    {i+1:2d}. {row['Feature']:30s} | 標準化平均重要性 = {row['標準化平均重要性']:.4f}")

# ============================================================================
# 生成預測分析圖表
# ============================================================================
print("\n【生成預測分析圖表】")
print("-" * 90)

# 4.1 誤差分布對比
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()

for idx, model_name in enumerate(model_names):
    if model_name not in trained_models:
        axes[idx].set_visible(False)
        continue

    model = trained_models[model_name]
    y_pred = np.round(model.predict(X_test)).astype(int)
    errors = y_test - y_pred

    ax = axes[idx]
    ax.hist(errors, bins=15, color='steelblue', edgecolor='black', alpha=0.7)
    ax.axvline(0, color='red', linestyle='--', linewidth=2.5, label='零誤差', alpha=0.8)
    ax.axvline(errors.mean(), color='green', linestyle='--', linewidth=2,
               label=f'平均={errors.mean():.2f}天', alpha=0.8)

    ax.set_xlabel('預測誤差 (天)', fontproperties=FONT_PROP, fontsize=10)
    ax.set_ylabel('樣本數', fontproperties=FONT_PROP, fontsize=10)

    model_display_name = model_name.split('_', 1)[1]
    ax.set_title(f'{model_display_name}\n預測誤差分布',
                 fontproperties=FONT_PROP_BOLD, fontsize=11, pad=12)
    ax.legend(prop=FONT_PROP, fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

# 隱藏第6個 subplot
axes[5].set_visible(False)

# 設置總標題
fig.suptitle('預測誤差分布對比 (5個模型)',
             fontproperties=FONT_PROP_BOLD, fontsize=15, y=0.995)

plt.subplots_adjust(top=0.93, bottom=0.08, left=0.08, right=0.97, hspace=0.35, wspace=0.3)
plt.savefig(output_analysis / '01_error_distribution_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 誤差分布對比圖")

# 4.2 成功率對比
success_data = []

for model_name in model_names:
    if model_name not in trained_models:
        continue

    model = trained_models[model_name]
    y_pred = np.round(model.predict(X_test)).astype(int)
    errors = np.abs(y_test - y_pred)

    exact_match = (y_test == y_pred).sum() / len(y_test) * 100
    success_1day = (errors <= 1).sum() / len(errors) * 100
    success_2day = (errors <= 2).sum() / len(errors) * 100

    model_display_name = model_name.split('_', 1)[1]
    success_data.append({
        'Model': model_display_name,
        '完全準確': exact_match,
        '±1天': success_1day,
        '±2天': success_2day
    })

success_df = pd.DataFrame(success_data)

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(success_df))
width = 0.25

bars1 = ax.bar(x - width, success_df['完全準確'], width, label='完全準確',
               color='#3498db', edgecolor='black', linewidth=1)
bars2 = ax.bar(x, success_df['±1天'], width, label='±1天內正確',
               color='#2ecc71', edgecolor='black', linewidth=1)
bars3 = ax.bar(x + width, success_df['±2天'], width, label='±2天內正確',
               color='#e74c3c', edgecolor='black', linewidth=1)

ax.set_ylabel('成功率 (%)', fontproperties=FONT_PROP, fontsize=12)
ax.set_xlabel('預測模型', fontproperties=FONT_PROP, fontsize=12)
ax.set_title('模型成功率對比 (5個模型)',
             fontproperties=FONT_PROP_BOLD, fontsize=14, pad=18)

ax.set_xticks(x)
ax.set_xticklabels(success_df['Model'], fontsize=11, fontweight='bold')
ax.legend(prop=FONT_PROP, fontsize=11, loc='lower left', framealpha=0.95)
ax.set_ylim(0, 110)
ax.grid(True, alpha=0.3, axis='y')

# 在柱子上標註數值
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + 1.5,
                    f'{height:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.1)
plt.savefig(output_analysis / '02_success_rate_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 成功率對比圖")

# 初始化 model_results 目錄
import json
results_dir = Path('model_results')
results_dir.mkdir(exist_ok=True)

# ============================================================================
# 整合模型結果到 model_results/
# ============================================================================
print("\n【整合模型結果 (model_results/)】")
print("-" * 90)

# 5.1 整合完整效能指標
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, mean_absolute_percentage_error)

perf_rows = []
for model_name in model_names:
    if model_name not in trained_models:
        continue

    model = trained_models[model_name]
    y_pred_float = model.predict(X_test)
    y_pred_int = np.round(y_pred_float).astype(int)
    errors_abs = np.abs(y_test - y_pred_int)

    model_display = model_name.split('_', 1)[1]
    perf_rows.append({
        'Model': model_display,
        'MAE': round(mean_absolute_error(y_test, y_pred_int), 4),
        'RMSE': round(np.sqrt(mean_squared_error(y_test, y_pred_int)), 4),
        'R²': round(r2_score(y_test, y_pred_int), 4),
        'MAPE(%)': round(mean_absolute_percentage_error(y_test, y_pred_int) * 100, 2),
        '直接命中率(%)': round((y_test == y_pred_int).sum() / len(y_test) * 100, 2),
        '±1天成功率(%)': round((errors_abs <= 1).sum() / len(errors_abs) * 100, 2),
        '±2天成功率(%)': round((errors_abs <= 2).sum() / len(errors_abs) * 100, 2),
    })

perf_df = pd.DataFrame(perf_rows)
perf_df.to_csv(results_dir / 'complete_performance_metrics.csv', index=False)
print(f"  ✓ complete_performance_metrics.csv — 五個模型完整效能指標")

# 5.2 效能指標 JSON 格式
perf_json = {row['Model']: {k: v for k, v in row.items() if k != 'Model'}
             for row in perf_rows}
with open(results_dir / 'performance_metrics.json', 'w', encoding='utf-8') as f:
    json.dump(perf_json, f, indent=2, ensure_ascii=False)
print(f"  ✓ performance_metrics.json — 效能指標 (JSON 格式)")

# 5.3 驗證摘要
best_by_r2 = max(perf_rows, key=lambda r: r['R²'])
best_by_mae = min(perf_rows, key=lambda r: r['MAE'])
summary = {
    'best_model_r2': {
        'name': best_by_r2['Model'],
        'r2': best_by_r2['R²'],
        'mae': best_by_r2['MAE'],
        'success_2day': best_by_r2['±2天成功率(%)']
    },
    'best_model_mae': {
        'name': best_by_mae['Model'],
        'mae': best_by_mae['MAE'],
        'r2': best_by_mae['R²']
    },
    'timestamp': pd.Timestamp.now().isoformat()
}
with open(results_dir / 'validation_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"  ✓ validation_summary.json — 最佳模型摘要")

print(f"\n  📁 model_results/ 檔案說明:")
print(f"  ┌──────────────────────────────────────────────┬──────────────────────────────────────┐")
print(f"  │ 檔案名稱                                     │ 內容說明                             │")
print(f"  ├──────────────────────────────────────────────┼──────────────────────────────────────┤")
print(f"  │ complete_performance_metrics.csv             │ 五個模型完整效能指標 (MAE/RMSE/R²等) │")
print(f"  │ performance_metrics.json                     │ 效能指標 (JSON 機器可讀格式)         │")
print(f"  │ validation_summary.json                      │ 最佳模型摘要 (R²/MAE 最佳)          │")
print(f"  └──────────────────────────────────────────────┴──────────────────────────────────────┘")

# ============================================================================
# 完成摘要
# ============================================================================
print("\n" + "=" * 90)
print("✅ 資料分析與可視化完成！")
print("=" * 90)

print(f"\n✓ 生成的圖表與檔案:")
print(f"  特徵重要性: 5 個模型 × (1 PNG + 1 CSV) + 1 共同排名圖")
print(f"  預測分析: 2 張 PNG 圖表")
print(f"  模型結果: model_results/ (3 個整合檔案)")
print(f"\n📁 輸出位置: {output_base}/")
print("=" * 90)
