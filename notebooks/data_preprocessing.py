"""
EHR 電子病歷資料前處理 (Data Preprocessing)
Project: Synthetic EHR Analysis
Stage: 2 - Data Preprocessing
Date: 2026-04-15

前處理流程：
1. 讀取原始資料
2. 生成缺失值直方圖
3. 排除指定欄位
4. 生成排除後的數值型欄位相關性熱力圖
5. KNN 缺失值填補 (數值型)
6. 相似度填補 (文字型)
7. One-Hot Encoding
8. 訓練/測試分割
9. StandardScaler 標準化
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

# 解決 Windows 中文編碼問題
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

import pandas as pd
import numpy as np
import pickle
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 中文字體設置 - 使用 FontProperties 確保中文正確顯示
# ============================================================================
import matplotlib.font_manager as fm

# 依序嘗試找到可用的中文字體檔案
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
        print(f"✓ 使用字體: {os.path.basename(_fp)}")
        break

if FONT_PROP is None:
    FONT_PROP = fm.FontProperties(size=12)
    FONT_PROP_BOLD = fm.FontProperties(size=14, weight='bold')
    print("⚠️ 未找到中文字體檔案，文字可能無法正確顯示")

# 同時設定 rcParams（部分元素會用到）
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

# ★ 重要：sns.set_style 會覆蓋字體設定，必須在之後重新設定
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Microsoft JhengHei', 'SimSun', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Microsoft JhengHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 90)
print("EHR 資料前處理程序")
print("=" * 90)

# ============================================================================
# 0. 準備輸出目錄
# ============================================================================
output_dir = Path('processed_data')
outputs_charts = Path('outputs') / 'data_preprocessing'
output_dir.mkdir(exist_ok=True)
outputs_charts.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. 讀取原始資料
# ============================================================================
print("\n【讀取原始資料】")
print("-" * 90)

data_file = Path('data') / 'synthetic_ehr_500.xlsx'

try:
    df = pd.read_excel(data_file)
    print(f"✓ 成功讀取資料: {data_file}")
    print(f"  原始資料形狀: {df.shape}")
except Exception as e:
    print(f"❌ 讀取失敗: {e}")
    exit(1)

target_col = 'length_of_stay_days'
print(f"\n✓ 目標變數: {target_col}")
print(f"  數值範圍: {df[target_col].min()}-{df[target_col].max()} 天")

# ============================================================================
# 2. 生成【缺失值直方圖】(基於原始資料)
# ============================================================================
print("\n【生成缺失值分析圖表】")
print("-" * 90)

missing_data = df.isnull().sum()
missing_data_pct = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({
    '缺失數量': missing_data,
    '缺失比例(%)': missing_data_pct
})
missing_df = missing_df[missing_df['缺失數量'] > 0].sort_values('缺失數量', ascending=False)

print(f"有缺失值的欄位: {len(missing_df)} 個")
if len(missing_df) > 0:
    print(missing_df.to_string())
    
    # 繪製缺失值直方圖
    fig, ax = plt.subplots(figsize=(13, 7))
    missing_df['缺失數量'].plot(kind='barh', ax=ax, color='coral', edgecolor='black', linewidth=0.8)
    ax.set_xlabel('缺失值數量', fontproperties=FONT_PROP, fontsize=12)
    ax.set_ylabel('欄位名稱', fontproperties=FONT_PROP, fontsize=12)
    ax.set_title('原始資料 - 缺失值分布', fontproperties=FONT_PROP_BOLD, fontsize=14, pad=20, loc='center')
    ax.grid(True, alpha=0.3, axis='x')
    plt.subplots_adjust(left=0.15, right=0.95, top=0.90, bottom=0.1)
    plt.tight_layout()
    plt.savefig(outputs_charts / '00_missing_values_distribution.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ 缺失值圖表已保存: 00_missing_values_distribution.png")
    plt.close()

# ============================================================================
# 3. 排除指定欄位
# ============================================================================
print("\n【排除不需要的欄位】")
print("-" * 90)

columns_to_drop = [
    'patient_id', 
    'encounter_id', 
    'admission_date',
    'icu_transfer', 
    'discharge_disposition', 
    'readmission_30d'
]

print(f"要排除的欄位 ({len(columns_to_drop)} 個):")
for col in columns_to_drop:
    if col in df.columns:
        print(f"  - {col}")

existing_cols_to_drop = [col for col in columns_to_drop if col in df.columns]
X = df.drop(columns=existing_cols_to_drop + [target_col]).copy()
y = df[target_col].copy()

print(f"\n✓ 排除完成")
print(f"  排除前欄位數: {df.shape[1]}")
print(f"  排除後欄位數: {X.shape[1]}")
print(f"  保留樣本數: {X.shape[0]}")

# ============================================================================
# 4. 生成【數值型特徵與目標變數(住院天數)的相關性熱力圖】
# ============================================================================
print("\n【生成數值型特徵與住院天數的相關性熱力圖】")
print("-" * 90)

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
print(f"數值型欄位: {len(numeric_cols)} 個")

if len(numeric_cols) > 0:
    # 計算每個數值型特徵與目標變數的相關係數
    corr_with_target = pd.DataFrame({
        feature: [X[feature].corr(y)]
        for feature in numeric_cols
    }).T
    corr_with_target.columns = [f'{target_col}的相關係數']
    corr_with_target = corr_with_target.sort_values(by=corr_with_target.columns[0], ascending=True)
    
    print(f"✓ 相關係數計算完成")
    print(f"  最強正相關: {corr_with_target.index[-1]} ({corr_with_target.iloc[-1, 0]:.3f})")
    print(f"  最強負相關: {corr_with_target.index[0]} ({corr_with_target.iloc[0, 0]:.3f})")
    
    # 繪製熱力圖 (竖向)
    fig, ax = plt.subplots(figsize=(6, max(10, len(numeric_cols) * 0.35)))
    sns.heatmap(corr_with_target, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                cbar_kws={"shrink": 0.8}, ax=ax, 
                linewidths=0.5, vmin=-1, vmax=1)
    ax.set_title(f'數值型特徵與{target_col}的相關係數\n(排除後的特徵)', 
                 fontproperties=FONT_PROP_BOLD, fontsize=14, pad=20, loc='center')
    ax.set_xlabel('相關係數', fontproperties=FONT_PROP, fontsize=11)
    ax.set_ylabel('特徵名稱', fontproperties=FONT_PROP, fontsize=11)
    # 設定 colorbar 標籤字體
    cbar = ax.collections[0].colorbar
    cbar.set_label('相關係數', fontproperties=FONT_PROP)
    plt.subplots_adjust(left=0.2, right=0.95, top=0.92, bottom=0.08)
    plt.tight_layout()
    plt.savefig(outputs_charts / '01_correlation_with_target.png', dpi=300, bbox_inches='tight')
    print(f"✓ 相關性熱力圖已保存: 01_correlation_with_target.png")
    plt.close()

# ============================================================================
# 4.5 生成【不同診斷組的住院天數 Boxplot】
# ============================================================================
print("\n【生成不同診斷組的住院天數 Boxplot】")
print("-" * 90)

# 檢查是否有 primary_dx_group 欄位
if 'primary_dx_group' in df.columns:
    print(f"✓ 找到 'primary_dx_group' 欄位")
    
    # 準備資料
    boxplot_data = pd.DataFrame({
        'primary_dx_group': df['primary_dx_group'],
        'length_of_stay_days': y
    })
    
    # 移除缺失值
    boxplot_data = boxplot_data.dropna()
    
    # 統計資訊
    groups = boxplot_data['primary_dx_group'].unique()
    print(f"診斷組數量: {len(groups)}")
    for group in sorted(groups):
        group_data = boxplot_data[boxplot_data['primary_dx_group'] == group]['length_of_stay_days']
        print(f"  {group}: {len(group_data)} 筆, 平均 {group_data.mean():.2f} 天")
    
    # 繪製 Boxplot
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(
        data=boxplot_data,
        x='primary_dx_group',
        y='length_of_stay_days',
        palette='Set2',
        ax=ax,
        width=0.6
    )
    
    # 添加個別資料點 (透明度低)
    sns.stripplot(
        data=boxplot_data,
        x='primary_dx_group',
        y='length_of_stay_days',
        color='black',
        alpha=0.3,
        size=4,
        ax=ax
    )
    
    ax.set_title('不同診斷組的住院天數分布', fontproperties=FONT_PROP_BOLD, fontsize=14, pad=20)
    ax.set_xlabel('診斷組別', fontproperties=FONT_PROP, fontsize=12)
    ax.set_ylabel('住院天數', fontproperties=FONT_PROP, fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(outputs_charts / '02_length_of_stay_by_diagnosis.png', dpi=300, bbox_inches='tight')
    print(f"✓ Boxplot 已保存: 02_length_of_stay_by_diagnosis.png")
    plt.close()
else:
    print(f"⚠️ 未找到 'primary_dx_group' 欄位，跳過 Boxplot")

# ============================================================================
# 4.6 生成【住院天數直方圖 + KDE 曲線】
# ============================================================================
print("\n【生成住院天數分布直方圖 + KDE 曲線】")
print("-" * 90)

fig, ax = plt.subplots(figsize=(12, 6))

# 繪製直方圖 + KDE
sns.histplot(
    data=y,
    bins=20,
    kde=True,
    stat='density',
    color='skyblue',
    edgecolor='black',
    linewidth=0.8,
    ax=ax,
    alpha=0.7
)

ax.set_title(f'{target_col}分布 (直方圖 + KDE)', fontproperties=FONT_PROP_BOLD, fontsize=14, pad=20)
ax.set_xlabel('住院天數', fontproperties=FONT_PROP, fontsize=12)
ax.set_ylabel('密度', fontproperties=FONT_PROP, fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

# 添加統計資訊
stats_text = f'均值: {y.mean():.2f}\n中位數: {y.median():.2f}\n標準差: {y.std():.2f}'
ax.text(0.98, 0.97, stats_text, transform=ax.transAxes, 
        fontproperties=FONT_PROP, fontsize=10, verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig(outputs_charts / '03_length_of_stay_distribution.png', dpi=300, bbox_inches='tight')
print(f"✓ 直方圖 + KDE 已保存: 03_length_of_stay_distribution.png")
print(f"  統計資訊:")
print(f"    均值: {y.mean():.2f} 天")
print(f"    中位數: {y.median():.2f} 天")
print(f"    標準差: {y.std():.2f} 天")
print(f"    範圍: {y.min():.0f} - {y.max():.0f} 天")
plt.close()

# ============================================================================
# 5. 缺失值填補 - 數值型 (KNN)
# ============================================================================
print("\n【缺失值填補 - 數值型 (KNN Imputation)】")
print("-" * 90)

if len(numeric_cols) > 0:
    print(f"使用 KNN Imputation (k=5) 填補數值型欄位")
    
    missing_summary = X[numeric_cols].isnull().sum()
    missing_summary = missing_summary[missing_summary > 0]
    
    if len(missing_summary) > 0:
        print(f"要填補的欄位:")
        for col, count in missing_summary.items():
            pct = count / len(X) * 100
            print(f"  - {col}: {count} 筆 ({pct:.1f}%)")
    
    knn_imputer = KNNImputer(n_neighbors=5, weights='distance')
    X[numeric_cols] = knn_imputer.fit_transform(X[numeric_cols])
    
    print(f"\n✓ KNN 填補完成")
    print(f"  填補後缺失值數: {X[numeric_cols].isnull().sum().sum()} 筆")

# ============================================================================
# 6. 缺失值填補 - 文字型 (相似度填補)
# ============================================================================
print("\n【缺失值填補 - 文字型 (相似度填補)】")
print("-" * 90)

text_cols = X.select_dtypes(include=['object']).columns.tolist()
print(f"文字型欄位: {len(text_cols)} 個")

for text_col in text_cols:
    missing_count = X[text_col].isnull().sum()
    if missing_count > 0:
        print(f"\n處理 '{text_col}': {missing_count} 筆缺失")
        
        # 對每個缺失值，找出最相似的非缺失值
        missing_indices = X[X[text_col].isnull()].index
        
        for idx in missing_indices:
            # 計算該行與所有非缺失值行的相似度 (使用數值型欄位)
            if len(numeric_cols) > 0:
                target_numeric = X.loc[idx, numeric_cols].values
                non_missing_numeric = X.loc[X[text_col].notna(), numeric_cols].values
                
                # 計算歐幾里得距離
                distances = np.sqrt(((non_missing_numeric - target_numeric) ** 2).sum(axis=1))
                closest_idx = X[X[text_col].notna()].index[np.argmin(distances)]
                
                # 填入最相似行的該欄位值
                X.loc[idx, text_col] = X.loc[closest_idx, text_col]
        
        print(f"  ✓ 已用相似度填補 {missing_count} 筆")

print(f"\n✓ 文字型欄位填補完成")
print(f"  剩餘缺失值: {X[text_cols].isnull().sum().sum()} 筆")

# 最終缺失值檢查
remaining_nan = X.isnull().sum().sum()
print(f"\n✓ 全部缺失值檢查: {remaining_nan} 筆缺失")

# ============================================================================
# 7. One-Hot Encoding
# ============================================================================
print("\n【One-Hot Encoding】")
print("-" * 90)

categorical_cols = [col for col in text_cols if col in X.columns]

print(f"要編碼的分類變數 ({len(categorical_cols)} 個):")
for col in categorical_cols:
    unique_vals = X[col].nunique()
    print(f"  - {col}: {unique_vals} 個類別")

# 執行 One-Hot Encoding  
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=False, dtype=int)

print(f"\n✓ One-Hot Encoding 完成")
print(f"  編碼前特徵數: {X.shape[1]}")
print(f"  編碼後特徵數: {X_encoded.shape[1]}")
print(f"  新增特徵數: {X_encoded.shape[1] - X.shape[1]}")

feature_names = X_encoded.columns.tolist()
print(f"\n✓ 總特徵數: {len(feature_names)}")

# ============================================================================
# 7.5 刪除特徵重要性排名倒數 N 個特徵
# ★ 修改 N_BOTTOM_TO_DROP 控制刪除數量（0 = 不刪除）
# ★ 修改 RANK_BY_MODEL 決定依據哪個模型的排名：
#     0 = Linear Regression
#     1 = Ridge Regression
#     2 = Decision Tree
#     3 = Random Forest
#     4 = XGBoost
#     5 = 五模型共同重要性（預設）
print("\n" + "=" * 90)
print("【特徵刪除設定】")
print("  RANK_BY_MODEL: 0=Linear  1=Ridge  2=Decision Tree  3=Random Forest  4=XGBoost  5=五模型共同(預設)")
print("  N_BOTTOM_TO_DROP: 要刪除的最不重要特徵數量（0 = 不刪除）")
print("=" * 90)
try:
    RANK_BY_MODEL = int(input("請輸入 RANK_BY_MODEL (0-5): ").strip())
    if RANK_BY_MODEL not in range(6):
        print("⚠️ 輸入範圍錯誤，使用預設值 5（五模型共同重要性）")
        RANK_BY_MODEL = 5
except (ValueError, EOFError):
    print("⚠️ 輸入無效，使用預設值 5")
    RANK_BY_MODEL = 5

try:
    N_BOTTOM_TO_DROP = int(input("請輸入 N_BOTTOM_TO_DROP (0-48): ").strip())
    if N_BOTTOM_TO_DROP < 0 or N_BOTTOM_TO_DROP > 48:
        print("⚠️ 輸入範圍錯誤，使用預設值 0（不刪除）")
        N_BOTTOM_TO_DROP = 0
except (ValueError, EOFError):
    print("⚠️ 輸入無效，使用預設值 0")
    N_BOTTOM_TO_DROP = 0
# ============================================================================

_RANK_MAP = {
    0: ('feature_importance_ranking_model1_original.pkl', 'Linear Regression'),
    1: ('feature_importance_ranking_model2_original.pkl', 'Ridge Regression'),
    2: ('feature_importance_ranking_model3_original.pkl', 'Decision Tree'),
    3: ('feature_importance_ranking_model4_original.pkl', 'Random Forest'),
    4: ('feature_importance_ranking_model5_original.pkl', 'XGBoost'),
    5: ('feature_importance_ranking_original.pkl',        '五模型共同重要性'),
}
_rank_file, _rank_label = _RANK_MAP.get(RANK_BY_MODEL, _RANK_MAP[5])
ranking_pkl = Path('model_results') / _rank_file

print(f"\n【刪除特徵重要性排名倒數 {N_BOTTOM_TO_DROP} 個特徵 (依據: {_rank_label})】")
print("-" * 90)

if N_BOTTOM_TO_DROP <= 0:
    print(f"✓ N_BOTTOM_TO_DROP = 0，跳過特徵刪除，保留全部 {len(feature_names)} 個特徵")
elif ranking_pkl.exists():
    with open(ranking_pkl, 'rb') as f:
        importance_ranking = pickle.load(f)  # 原始完整排名，由重要到不重要

    # 取出倒數 N 個特徵（最不重要）
    bottom_n = importance_ranking[-N_BOTTOM_TO_DROP:]

    # 只刪除實際存在於 X_encoded 中的欄位
    cols_to_drop = [col for col in bottom_n if col in X_encoded.columns]
    cols_not_found = [col for col in bottom_n if col not in X_encoded.columns]

    print(f"✓ 已讀取原始固定排名 [{_rank_label}] (共 {len(importance_ranking)} 個特徵，固定不變)")
    print(f"\n【倒數 {N_BOTTOM_TO_DROP} 個特徵 (最不重要)】:")
    for i, feat in enumerate(reversed(bottom_n), 1):
        status = '✓ 將刪除' if feat in X_encoded.columns else '⚠️ 欄位不存在，跳過'
        print(f"  {i:2d}. {feat:40s} {status}")

    if cols_not_found:
        print(f"\n⚠️ 以下特徵在編碼後資料中未找到，跳過: {cols_not_found}")

    X_encoded = X_encoded.drop(columns=cols_to_drop)
    feature_names = X_encoded.columns.tolist()

    print(f"\n✓ 刪除完成")
    print(f"  刪除欄位數: {len(cols_to_drop)} 個")
    print(f"  刪除後特徵數: {len(feature_names)} 個")
else:
    print(f"⚠️ 未找到原始完整排名檔案: {ranking_pkl}")
    print(f"   請先執行 model_training.py (第一次) 產生原始排名，再重新執行本腳本")
    print(f"   本次跳過此步驟，保留全部 {len(feature_names)} 個特徵")

# ============================================================================
# 8. 訓練/測試分割 (80/20)
# ============================================================================
print("\n【訓練/測試分割 (80% / 20%)】")
print("-" * 90)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, 
    test_size=0.2, 
    random_state=42
)

print(f"✓ 分割完成:")
print(f"  訓練集: {X_train.shape[0]} 行 ({X_train.shape[0]/len(X_encoded)*100:.1f}%)")
print(f"  測試集: {X_test.shape[0]} 行 ({X_test.shape[0]/len(X_encoded)*100:.1f}%)")
print(f"  特徵數: {X_train.shape[1]}")

print(f"\n【訓練集目標變數】:")
print(f"  均值: {y_train.mean():.2f} 天, 中位數: {y_train.median():.2f} 天, 標準差: {y_train.std():.2f} 天")

print(f"\n【測試集目標變數】:")
print(f"  均值: {y_test.mean():.2f} 天, 中位數: {y_test.median():.2f} 天, 標準差: {y_test.std():.2f} 天")

# ============================================================================
# 9. StandardScaler 標準化
# ============================================================================
print("\n【StandardScaler 特徵標準化】")
print("-" * 90)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

print(f"✓ 訓練集均值 (fit): 約 {X_train_scaled.mean().mean():.6f} (應近 0)")
print(f"✓ 訓練集標準差: 約 {X_train_scaled.std().mean():.6f} (應近 1)")

# ============================================================================
# 10. 保存處理結果
# ============================================================================
print("\n【保存處理結果】")
print("-" * 90)

# 保存 CSV
X_train_scaled.to_csv(output_dir / 'X_train.csv', index=False)
X_test_scaled.to_csv(output_dir / 'X_test.csv', index=False)
y_train.to_csv(output_dir / 'y_train.csv', index=False, header=False)
y_test.to_csv(output_dir / 'y_test.csv', index=False, header=False)
print(f"✓ X_train.csv ({X_train_scaled.shape})")
print(f"✓ X_test.csv ({X_test_scaled.shape})")
print(f"✓ y_train.csv ({len(y_train)})")
print(f"✓ y_test.csv ({len(y_test)})")

# 保存 PKL
with open(output_dir / 'scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print(f"✓ scaler.pkl")

with open(output_dir / 'feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print(f"✓ feature_names.pkl ({len(feature_names)} 個特徵)")

process_info = {
    'n_features': len(feature_names),
    'n_train': X_train_scaled.shape[0],
    'n_test': X_test_scaled.shape[0],
    'feature_names': feature_names,
}
with open(output_dir / 'process_info.pkl', 'wb') as f:
    pickle.dump(process_info, f)
print(f"✓ process_info.pkl")

print("\n" + "=" * 90)
print("✅ 資料前處理完成！")
print("=" * 90)
print(f"\n📁 輸出位置: {output_dir}/")
print(f"📊 圖表位置: {outputs_charts}/")
