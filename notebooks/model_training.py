"""
EHR 電子病歷住院天數預測 - 機器學習模型訓練
Project: Synthetic EHR Analysis
Stage: 3 - Model Training
Date: 2026-04-13

該程式碼實做以下機器學習方法進行回歸預測：
1. Linear Regression - 線性迴歸
2. Ridge Regression - 嶺迴歸
3. Decision Tree - 決策樹
4. Random Forest - 隨機森林 ★ 主軸方法
5. XGBoost - 極端梯度提升 ★ 主軸方法

首先實做: 1. Linear Regression, 4. Random Forest, 5. XGBoost
稍後補充: 2. Ridge Regression, 3. Decision Tree

目標: 預測住院天數（length_of_stay_days）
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
import warnings
from pathlib import Path
from datetime import datetime

# 機器學習套件
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

# XGBoost
import xgboost as xgb

warnings.filterwarnings('ignore')

print("=" * 90)
print("EHR 住院天數預測模型訓練")
print("=" * 90)

# ============================================================================
# 1. 設置與資料讀取
# ============================================================================
print("\n【讀取處理後的資料】")
print("-" * 90)

data_dir = Path('processed_data')
model_dir = Path('models')
results_dir = Path('model_results')

model_dir.mkdir(exist_ok=True)
results_dir.mkdir(exist_ok=True)

try:
    # 讀取訓練集和測試集
    X_train = pd.read_csv(data_dir / 'X_train.csv')
    X_test = pd.read_csv(data_dir / 'X_test.csv')
    # 穩健地讀取目標 CSV - 不管是否有 header 都能正確處理
    y_train_df = pd.read_csv(data_dir / 'y_train.csv', header=None)
    y_test_df = pd.read_csv(data_dir / 'y_test.csv', header=None)
    # 取得第一欄
    y_train = y_train_df.iloc[:, 0].values.astype(float).astype(int)
    y_test = y_test_df.iloc[:, 0].values.astype(float).astype(int)
    
    # 載入特徵名稱
    with open(data_dir / 'feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    
    print(f"✓ 訓練集: {X_train.shape}")
    print(f"✓ 測試集: {X_test.shape}")
    print(f"✓ 訓練目標: {y_train.shape}")
    print(f"✓ 測試目標: {y_test.shape}")
    print(f"✓ 特徵數: {len(feature_names)}")
    print(f"✓ 訓練集 NaN: {X_train.isnull().sum().sum()}")
    print(f"✓ 測試集 NaN: {X_test.isnull().sum().sum()}")
    
except Exception as e:
    print(f"❌ 讀取資料失敗: {e}")
    exit(1)

# ============================================================================
# 2. 定義模型字典和評估函數
# ============================================================================
print("\n【初始化模型與評估函數】")
print("-" * 90)

# 定義模型
models = {
    '1_Linear Regression': LinearRegression(),
    '2_Ridge Regression': Ridge(alpha=1.0, random_state=42),
    '3_Decision Tree': DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42
    ),
    '4_Random Forest': RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0
    ),
    '5_XGBoost': xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        verbosity=0,  # 使用 verbosity 而不是 verbose (新版本 XGBoost)
        n_jobs=-1
    )
}

print(f"✓ 初始化模型: {list(models.keys())}")

# 評估函數
def evaluate_model(y_true, y_pred, model_name):
    """
    計算回歸模型的多個性能指標
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    
    # 計算預測成功率
    errors = np.abs(y_true - y_pred)
    success_1day = (errors <= 1.0).sum() / len(errors) * 100
    success_2day = (errors <= 2.0).sum() / len(errors) * 100
    
    # 計算直接命中率（完全準確的比例）
    exact_match = (y_true == y_pred).sum() / len(y_true) * 100
    
    return {
        'Model': model_name,
        'MAE': mae,
        'RMSE': rmse,
        'R²': r2,
        'MAPE(%)': mape * 100,
        'exact_match(%)': exact_match,
        '±1天成功率(%)': success_1day,
        '±2天成功率(%)': success_2day
    }

print("✓ 評估函數已定義")

# ============================================================================
# 3. 訓練模型並進行預測
# ============================================================================
print("\n【訓練模型】")
print("-" * 90)

results_list = []
trained_models = {}

for model_name, model in models.items():
    print(f"\n正在訓練: {model_name}")
    print("  " + "-" * 60)
    
    try:
        # 訓練模型
        print(f"  ⏳ 訓練中...")
        model.fit(X_train, y_train)
        
        # 進行預測
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # ✅ 驗證和四捨五入預測值為整數
        print(f"  ⏳ 預測值轉換中...")
        print(f"     原始預測樣本 (浮點): {y_train_pred[:3]}")
        y_train_pred = np.round(y_train_pred).astype(int)
        y_test_pred = np.round(y_test_pred).astype(int)
        print(f"     轉換後樣本 (整數): {y_train_pred[:3]} ✓")
        
        # 評估模型
        train_metrics = evaluate_model(y_train, y_train_pred, f"{model_name} (訓練集)")
        test_metrics = evaluate_model(y_test, y_test_pred, f"{model_name} (測試集)")
        
        results_list.append(train_metrics)
        results_list.append(test_metrics)
        
        # 保存訓練好的模型
        model_path = model_dir / f'{model_name}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        trained_models[model_name] = {
            'model': model,
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics
        }
        
        print(f"  ✓ 訓練完成")
        print(f"    訓練集 MAE: {train_metrics['MAE']:.4f} 天")
        print(f"    測試集 MAE: {test_metrics['MAE']:.4f} 天")
        print(f"    測試集 R²: {test_metrics['R²']:.4f}")
        print(f"    測試集 直接命中率: {test_metrics['exact_match(%)']:.2f}% ⭐")
        print(f"    測試集 ±1天成功率: {test_metrics['±1天成功率(%)']:.2f}%")
        print(f"    測試集 ±2天成功率: {test_metrics['±2天成功率(%)']:.2f}%")
        print(f"    模型已保存: {model_path}")
        
    except Exception as e:
        print(f"  ❌ 訓練失敗: {e}")

# ============================================================================
# 4. 模型性能比較
# ============================================================================
print("\n【模型性能比較】")
print("-" * 90)

results_df = pd.DataFrame(results_list)

print(f"\n【訓練集性能】:")
train_results = results_df[results_df['Model'].str.contains('訓練集')].reset_index(drop=True)
print(train_results.to_string(index=False))

print(f"\n【測試集性能】:")
test_results = results_df[results_df['Model'].str.contains('測試集')].reset_index(drop=True)
print(test_results.to_string(index=False))

# 保存結果
results_df.to_csv(results_dir / 'model_results.csv', index=False)
print(f"\n✓ 詳細結果已保存: {results_dir / 'model_results.csv'}")

# ============================================================================
# 5. 選出最佳模型（基於測試集 R²）
# ============================================================================
print("\n【最佳模型選擇】")
print("-" * 90)

# 從訓練模型中提取最佳模型名稱 (保證和 trained_models 的 key 一致)
best_model_idx = test_results['R²'].idxmax()
best_model_full_name = test_results.loc[best_model_idx, 'Model']
best_model_name = best_model_full_name.replace(' (測試集)', '')  # 去除後綴

best_r2 = test_results['R²'].max()
best_mae = test_results.loc[best_model_idx, 'MAE']

print(f"\n✓ 最佳模型（基於測試集 R²）:")
print(f"  模型名稱: {best_model_name}")
print(f"  測試集 R²: {best_r2:.4f}")
print(f"  測試集 MAE: {best_mae:.4f} 天")

# ============================================================================
# 6. 特徵重要性分析（5 個模型）
# ============================================================================
print("\n【特徵重要性分析】")
print("-" * 90)

for model_name, model_data in trained_models.items():
    model_obj = model_data['model']
    model_type = type(model_obj).__name__
    model_display = model_name.split('_', 1)[1]

    if model_type in ['LinearRegression', 'Ridge']:
        importance = np.abs(model_obj.coef_)
        importance_label = '係數絕對值'
    elif model_type in ['DecisionTreeRegressor', 'RandomForestRegressor', 'XGBRegressor']:
        importance = model_obj.feature_importances_
        importance_label = '特徵重要性'
    else:
        print(f"\n【{model_display}】: 不支援特徵重要性提取，跳過")
        continue

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=False)

    print(f"\n【{model_display} - {importance_label} (Top 10)】:")
    print(importance_df.head(10).to_string(index=False))
    # 保存各模型個別原始排名（僅第一次建立，之後不覆蓋）
    model_idx = model_name.split('_', 1)[0]  # '1', '2', '3', '4', '5'
    individual_pkl = results_dir / f'feature_importance_ranking_model{model_idx}_original.pkl'
    if not individual_pkl.exists():
        model_ranking = importance_df['Feature'].tolist()  # 由重要到不重要
        with open(individual_pkl, 'wb') as f:
            pickle.dump(model_ranking, f)
        print(f"  ✓ 原始個別排名已建立 (固定): {individual_pkl.name}")
    else:
        print(f"  ✓ 原始個別排名已存在，跳過: {individual_pkl.name}")

# ============================================================================
# 6.3 計算特徵共同重要性排序 (標準化後平均)
# 算法：每個特徵在每個模型的值 / 該模型特徵重要性平均，
#       對 5 個模型加總後除以 5，越大越重要
# ============================================================================
print("\n【特徵共同重要性排序 - 標準化後平均 (越大越重要)】")
print("-" * 90)

def get_raw_importance(model, feature_names):
    """提取原始特徵重要性數值"""
    model_type = type(model).__name__
    if model_type in ['LinearRegression', 'Ridge']:
        return np.abs(model.coef_)
    elif model_type in ['DecisionTreeRegressor', 'RandomForestRegressor', 'XGBRegressor']:
        return model.feature_importances_
    return None

# 計算每個特徵的標準化平均重要性
normalized_scores = np.zeros(len(feature_names))
n_valid_models = 0

for model_name in ['1_Linear Regression', '2_Ridge Regression', '3_Decision Tree', '4_Random Forest', '5_XGBoost']:
    model_obj = trained_models[model_name]['model']
    importance = get_raw_importance(model_obj, feature_names)
    if importance is None:
        continue

    mean_imp = importance.mean()
    if mean_imp == 0:
        continue

    # 每個特徵的值 / 該模型平均值
    normalized_scores += importance / mean_imp
    n_valid_models += 1

# 除以模型數取平均
normalized_scores /= n_valid_models

# 建立 DataFrame 並排序（越大越重要）
normalized_df = pd.DataFrame({
    'Feature': feature_names,
    '標準化平均重要性': normalized_scores
}).sort_values('標準化平均重要性', ascending=False).reset_index(drop=True)

feature_importance_ranking_array = normalized_df['Feature'].tolist()

print(f"\n✓ 特徵共同重要性排序陣列已生成 (共 {len(feature_importance_ranking_array)} 個特徵)")
print(f"\n【排序規則】標準化平均重要性越大 = 整體越重要")

print(f"\n【前 15 重要特徵】:")
for idx, row in normalized_df.head(15).iterrows():
    print(f"  {idx+1:2d}. {row['Feature']:35s} | 標準化平均重要性 = {row['標準化平均重要性']:.4f}")

# 保存排序陣列（pkl 供後續腳本使用，CSV 輸出至 outputs/ 由 data_analysis.py 負責）
with open(results_dir / 'feature_importance_ranking_array.pkl', 'wb') as f:
    pickle.dump(feature_importance_ranking_array, f)
print(f"\n✓ 排序陣列已保存: {results_dir / 'feature_importance_ranking_array.pkl'}")

# 原始完整排名（僅第一次建立，之後不覆蓋）
# 用途：讓 data_preprocessing.py 每次都從同一份排名決定要刪除哪些特徵
original_ranking_pkl = results_dir / 'feature_importance_ranking_original.pkl'
if not original_ranking_pkl.exists():
    with open(original_ranking_pkl, 'wb') as f:
        pickle.dump(feature_importance_ranking_array, f)
    print(f"✓ 原始完整排名已建立 (固定，不再覆蓋): {original_ranking_pkl.name}")
else:
    print(f"✓ 原始完整排名已存在，跳過 (共 {len(pickle.load(open(original_ranking_pkl,'rb')))} 個特徵): {original_ranking_pkl.name}")

# ============================================================================
# 7. 預測誤差分析
# ============================================================================
print("\n【預測誤差分析】")
print("-" * 90)

for model_name, model_data in trained_models.items():
    print(f"\n【{model_name}】")
    y_pred = model_data['y_test_pred']
    errors = y_test - y_pred  # 實際值 - 預測值
    abs_errors = np.abs(errors)
    
    # 低估和高估分析
    underestimate = (errors > 0).sum()  # 實際 > 預測
    overestimate = (errors < 0).sum()   # 實際 < 預測
    accurate = (errors == 0).sum()      # 完全準確
    
    print(f"  平均誤差: {np.mean(errors):.4f} 天")
    print(f"  誤差標準差: {np.std(errors):.4f} 天")
    print(f"  最大低估 (實際>預測): {np.max(errors):.4f} 天")
    print(f"  最大高估 (實際<預測): {np.abs(np.min(errors)):.4f} 天")
    print(f"  預測在 ±0.5 天內的比例: {(abs_errors <= 0.5).sum() / len(errors) * 100:.2f}%")
    print(f"  預測在 ±1 天內的比例: {(abs_errors <= 1).sum() / len(errors) * 100:.2f}%")
    print(f"  預測在 ±1.5 天內的比例: {(abs_errors <= 1.5).sum() / len(errors) * 100:.2f}%")
    print(f"  預測在 ±2 天內的比例: {(abs_errors <= 2).sum() / len(errors) * 100:.2f}%")
    print(f"  低估筆數 (預測偏小): {underestimate} 筆 ({underestimate/len(errors)*100:.2f}%)")
    print(f"  高估筆數 (預測偏大): {overestimate} 筆 ({overestimate/len(errors)*100:.2f}%)") 
    print(f"  完全準確: {accurate} 筆 ({accurate/len(errors)*100:.2f}%)")

# ============================================================================
# 8. 保存訓練結果摘要
# ============================================================================
print("\n【保存訓練結果】")
print("-" * 90)

# 保存訓練摘要
summary = {
    'Training Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'Total Samples': len(X_train) + len(X_test),
    'Train Samples': len(X_train),
    'Test Samples': len(X_test),
    'Total Features': len(feature_names),
    'Models Trained': list(models.keys()),
    'Best Model': best_model_name,
    'Best R² Score': float(best_r2),
    'Best MAE': float(best_mae),
}

with open(results_dir / 'training_summary.pkl', 'wb') as f:
    pickle.dump(summary, f)

print(f"\n✓ 訓練摘要已保存: {results_dir / 'training_summary.pkl'}")

# ============================================================================
# 9. 最終摘要與後續步驟
# ============================================================================
print("\n" + "=" * 90)
print("✓ 模型訓練完成！")
print("=" * 90)

print(f"\n【生成的檔案】:")
print(f"  模型目錄: {model_dir.absolute()}")
for model_file in sorted(model_dir.glob('*.pkl')):
    size = model_file.stat().st_size / 1024
    print(f"    - {model_file.name} ({size:.2f} KB)")

print(f"\n  結果目錄: {results_dir.absolute()}")
for result_file in sorted(results_dir.glob('*')):
    size = result_file.stat().st_size / 1024
    print(f"    - {result_file.name} ({size:.2f} KB)")

print(f"\n【模型性能摘要 (測試集)】:")
test_summary = test_results[['Model', 'MAE', 'RMSE', 'R²', '±1天成功率(%)', '±2天成功率(%)']].copy()
test_summary['Model'] = test_summary['Model'].str.replace(' (測試集)', '')
print(test_summary.to_string(index=False))

print(f"\n【下一步】:")
print(f"  1. 執行預測誤差分析: python notebooks/prediction_error_analysis.py")
print(f"  2. 檢視模型結果: model_results/ 資料夾中的 CSV 檔案")
print(f"  3. 分析特徵重要性: outputs/model_feature_importance/ 資料夾中的 CSV 檔案")
print(f"  4. 查看預測誤差直方圖: outputs/prediction_error_analysis/")
print(f"  5. 模型部署: 使用 models/ 中的 .pkl 文件進行預測")

print("\n" + "=" * 90)
