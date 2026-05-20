"""
EHR 模型驗證與效能評估
Model Validation & Performance Evaluation

驗證訓練好的模型，計算效能指標，生成對比報告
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

# 解決 Windows 中文編碼問題
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

print("=" * 90)
print("EHR 模型驗證與效能評估")
print("=" * 90)

# ============================================================================
# 1. 配置與數據加載
# ============================================================================
print("\n【載入模型與測試資料】")
print("-" * 90)

model_dir = Path('models')
results_dir = Path('model_results')
processed_dir = Path('processed_data')

# 載入測試數據
try:
    X_test = pd.read_csv(processed_dir / 'X_test.csv')
    y_test_df = pd.read_csv(processed_dir / 'y_test.csv', header=None)
    y_test = y_test_df.iloc[:, 0].values.astype(float).astype(int)
    
    print(f"✓ 測試集: {X_test.shape}")
    print(f"✓ 目標值: {y_test.shape}")
except Exception as e:
    print(f"❌ 載入失敗: {e}")
    exit(1)

# 載入特徵名稱
try:
    with open(processed_dir / 'feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    print(f"✓ 特徵數: {len(feature_names)}")
except Exception as e:
    print(f"⚠ 特徵名稱檔無法找到: {e}")

# ============================================================================
# 2. 模型載入與預測
# ============================================================================
print("\n【載入模型進行預測】")
print("-" * 90)

trained_models = {}
predictions = {}
all_metrics = {}

model_names = [
    '1_Linear Regression',
    '2_Ridge Regression', 
    '3_Decision Tree',
    '4_Random Forest',
    '5_XGBoost'
]

for model_name in model_names:
    model_path = model_dir / f'{model_name}.pkl'
    
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        trained_models[model_name] = model
        
        # 進行預測
        y_pred_float = model.predict(X_test)
        y_pred_int = np.round(y_pred_float).astype(int)
        predictions[model_name] = {
            'float': y_pred_float,
            'int': y_pred_int
        }
        
        print(f"✓ {model_name} 已載入")
        print(f"  └─ 預測樣本: {len(y_pred_int)} (預測值範圍: {y_pred_int.min()}-{y_pred_int.max()})")
        
    except FileNotFoundError:
        print(f"⚠ {model_name} 模型無法找到")
    except Exception as e:
        print(f"❌ {model_name} 錯誤: {e}")

# ============================================================================
# 3. 效能評估函數
# ============================================================================
def evaluate_model(y_true, y_pred_int, model_name):
    """計算模型效能指標"""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
    
    # 整數預測的指標
    mae = mean_absolute_error(y_true, y_pred_int)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred_int))
    r2 = r2_score(y_true, y_pred_int)
    mape = mean_absolute_percentage_error(y_true, y_pred_int)
    
    # 成功率計算
    errors = np.abs(y_true - y_pred_int)
    exact_match = (y_true == y_pred_int).sum() / len(y_true) * 100
    success_1day = (errors <= 1).sum() / len(y_true) * 100
    success_2day = (errors <= 2).sum() / len(y_true) * 100
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'R²': r2,
        'MAPE': mape,
        'exact_match(%)': exact_match,
        '±1day_success(%)': success_1day,
        '±2day_success(%)': success_2day,
    }

# ============================================================================
# 4. 計算所有模型的效能指標
# ============================================================================
print("\n【計算效能指標】")
print("-" * 90)

for model_name in model_names:
    if model_name in predictions:
        y_pred_float = predictions[model_name]['float']
        y_pred_int = predictions[model_name]['int']
        
        metrics = evaluate_model(y_test, y_pred_int, model_name)
        all_metrics[model_name] = metrics
        
        print(f"\n{model_name}:")
        print(f"  R² = {metrics['R²']:.4f}")
        print(f"  MAE = {metrics['MAE']:.4f} 天")
        print(f"  RMSE = {metrics['RMSE']:.4f} 天")
        print(f"  MAPE = {metrics['MAPE']:.2f}%")
        print(f"  直接命中率 = {metrics['exact_match(%)']:.2f}% ⭐")
        print(f"  ±1天成功率 = {metrics['±1day_success(%)']:.2f}%")
        print(f"  ±2天成功率 = {metrics['±2day_success(%)']:.2f}%")

# ============================================================================
# 5. 生成效能對比表
# ============================================================================
print("\n【生成效能對比表】")
print("-" * 90)

metrics_df = pd.DataFrame(all_metrics).T
metrics_df = metrics_df.round(4)

print("\n【五個模型效能對比】:")
print(metrics_df.to_string())

print(f"\n✓ 效能對比表已輸出至終端 (CSV/JSON 由 data_analysis.py 統一生成)")

# ============================================================================
# 6. 最佳模型識別
# ============================================================================
print("\n【最佳模型識別】")
print("-" * 90)

# 按 R² 分數排序
best_model_by_r2 = max(all_metrics.items(), key=lambda x: x[1]['R²'])
print(f"\n🏆 最佳模型 (按 R² 分數):")
print(f"   {best_model_by_r2[0]}: R² = {best_model_by_r2[1]['R²']:.4f}")

# 按 MAE 排序 (最低最好)
best_model_by_mae = min(all_metrics.items(), key=lambda x: x[1]['MAE'])
print(f"\n🏆 最佳模型 (按 MAE):")
print(f"   {best_model_by_mae[0]}: MAE = {best_model_by_mae[1]['MAE']:.4f}")

# 按成功率排序
best_model_by_success = max(all_metrics.items(), key=lambda x: x[1]['±2day_success(%)'])
print(f"\n🏆 最佳模型 (按 ±2天成功率):")
print(f"   {best_model_by_success[0]}: ±2天成功率 = {best_model_by_success[1]['±2day_success(%)']:.2f}%")

# ============================================================================
# 7. 誤差分析統計
# ============================================================================
print("\n【誤差分析統計】")
print("-" * 90)

for model_name in model_names:
    if model_name in predictions:
        y_pred_int = predictions[model_name]['int']
        errors = y_test - y_pred_int
        
        print(f"\n{model_name}:")
        print(f"  平均誤差: {errors.mean():.4f} 天")
        print(f"  誤差標準差: {errors.std():.4f} 天")
        print(f"  低估 (pred < actual): {(errors > 0).sum()} 筆")
        print(f"  高估 (pred > actual): {(errors < 0).sum()} 筆")
        print(f"  完全準確: {(errors == 0).sum()} 筆")

# ============================================================================
# 8. 保存驗證結果摘要
# ============================================================================
print("\n【保存驗證結果】")
print("-" * 90)

# ============================================================================
# 完成
# ============================================================================
print("\n" + "=" * 90)
print("✅ 模型驗證完成")
print("=" * 90)
print(f"\n📊 驗證結果已輸出至終端")
print(f"   CSV/JSON 檔案由 data_analysis.py 統一生成至 model_results/")
