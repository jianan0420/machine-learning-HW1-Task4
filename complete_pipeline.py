"""
EHR 電子病歷分析完整工作流程
Comprehensive EHR Analysis Pipeline (4 Unified Files)

執行順序：
1️⃣ data_preprocessing.py - 資料清潔、編碼、標準化、EDA 圖表
2️⃣ model_training.py - 訓練 5 個模型、特徵分析
3️⃣ model_validation.py - 模型驗證和效能評估
4️⃣ data_analysis.py - 特徵重要性圖表、預測誤差分析、整合 model_results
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

import os
import sys
import subprocess
from pathlib import Path

# 解決 Windows 中文編碼問題
import io
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

# 設置工作目錄為專案根目錄 (complete_pipeline.py 所在目錄)
os.chdir(Path(__file__).parent)

# 使用虛擬環境中的 Python 解釋器
venv_python = Path('.venv/Scripts/python.exe')
if not venv_python.exists():
    venv_python = 'python'
else:
    venv_python = str(venv_python)


def run_step(script_path):
    """執行一個步驟並即時串流輸出"""
    sys.stdout.flush()
    try:
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        process = subprocess.Popen(
            [venv_python, script_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            bufsize=1,
            env=env
        )
        for line in process.stdout:
            print(line, end='', flush=True)
        process.wait()
        if process.returncode != 0:
            sys.exit(1)
    except Exception as e:
        print(f"❌ 執行錯誤: {e}", flush=True)
        sys.exit(1)


print("=" * 90)
print("[EHR] 電子病歷分析完整工作流程（統一 4 檔案版本）")
print("=" * 90)

# ============================================================================
# 步驟 1: 資料前處理
# ============================================================================
print("\n【步驟 1】資料前處理 - 清潔、編碼、標準化")
print("-" * 90)
print("此步驟將執行:")
print("  1. 資料載入 (500 患者，32 欄位)")
print("  2. 欄位排除 (6 個非預測欄位)")
print("  3. 缺失值填補 (KNN Imputation, k=5)")
print("  4. 類別編碼 (One-Hot Encoding)")
print("  5. 刪除沒用的特徵(共同重要性排名倒數幾名的特徵)")
print("  6. 訓練/測試分割 (80/20, random_state=42)")
print("  7. 特徵標準化 (StandardScaler)")
print("  8. EDA 圖表 (缺失值、相關性、箱形圖、分布圖)")
print("\n📁 輸出: processed_data/ + outputs/data_preprocessing/")

run_step('notebooks/data_preprocessing.py')

# ============================================================================
# 步驟 2: 模型訓練
# ============================================================================
print("\n【步驟 2】模型訓練 - 5 個回歸模型 + 特徵分析")
print("-" * 90)
print("訓練 5 個模型:")
print("  1. Linear Regression (線性迴歸)")
print("  2. Ridge Regression (嶺迴歸)")
print("  3. Decision Tree (決策樹)")
print("  4. Random Forest (隨機森林)")
print("  5. XGBoost (梯度提升)")
print("\n📁 輸出: models/ (PKL) + model_results/ (CSV, PKL)")

run_step('notebooks/model_training.py')

# ============================================================================
# 步驟 3: 模型驗證
# ============================================================================
print("\n【步驟 3】模型驗證 - 效能評估 & 對比分析")
print("-" * 90)
print("此步驟將:")
print("  - 載入 5 個訓練好的模型")
print("  - 在測試集上進行預測")
print("  - 計算效能指標 (MAE, R², MAPE, 成功率等)")
print("  - 識別最佳模型")
print("  - 進行誤差分析統計")

run_step('notebooks/model_validation.py')

# ============================================================================
# 步驟 4: 資料分析 & 可視化
# ============================================================================
print("\n【步驟 4】資料分析與可視化")
print("-" * 90)
print("此步驟將生成:")
print("  📊 5 個模型的特徵重要性圖 (PNG + CSV)")
print("  📊 五模型共同特徵重要性排名圖 (標準化平均重要性，越大越重要)")
print("  📊 預測誤差分布對比圖 (5 個模型)")
print("  📊 成功率對比圖 (5 個模型)")
print("  📁 整合模型結果至 model_results/ (CSV, JSON)")
print("\n📁 輸出: outputs/ (PNG 圖表，300 DPI) + model_results/")

run_step('notebooks/data_analysis.py')

# ============================================================================
# 完成總結
# ============================================================================
print("\n" + "=" * 90)
print("✅ 完整工作流程已成功執行！")
print("=" * 90)

print("\n【📋 統一 4 檔案架構】:")
print("""
notebooks/
├── 1️⃣ data_preprocessing.py         (資料前處理 + EDA 圖表)
├── 2️⃣ model_training.py             (模型訓練 + 特徵分析)
├── 3️⃣ model_validation.py           (模型驗證)
└── 4️⃣ data_analysis.py              (可視化 + 整合 model_results)
""")

print("【📁 專案輸出結構】:\n")

# 動態掃描實際輸出
for folder, label in [('processed_data', '資料處理輸出'),
                      ('models', '模型檔案'),
                      ('model_results', '模型結果')]:
    p = Path(folder)
    if p.exists():
        print(f"✓ {label} ({folder}/):")
        for f in sorted(p.iterdir()):
            if f.is_file():
                size = f.stat().st_size
                print(f"   ✓ {f.name:<45} ({size:>10} bytes)")
        print()

print("✓ 輸出圖表 (outputs/):")
outputs_root = Path('outputs')
if outputs_root.exists():
    for sub in sorted(outputs_root.iterdir()):
        if sub.is_dir():
            png_files = sorted(sub.glob('*.png'))
            csv_files = sorted(sub.glob('*.csv'))
            all_files = png_files + csv_files
            if all_files:
                print(f"   📂 {sub.name}/")
                for f in all_files:
                    print(f"      ✓ {f.name}")

print("\n【📌 模型性能摘要】:\n")
perf_csv = Path('model_results/complete_performance_metrics.csv')
if perf_csv.exists():
    import pandas as pd
    df = pd.read_csv(perf_csv)
    print(df.to_string(index=False))

print("\n" + "=" * 90)
print("🎉 所有工作完成！可以查看 outputs/ 資料夾中的圖表和 model_results/ 中的數據。")
print("=" * 90)
print("  4. 查看 outputs/model_feature_importance/ 中的特徵重要性分析")
print("  5. 模型部署: 使用 models/ 中的 .pkl 文件進行預測")

print("\n" + "=" * 90)
print("流程執行完成！所有標題已使用繁體中文。")
print("=" * 90)
