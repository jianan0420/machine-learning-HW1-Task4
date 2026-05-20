# EHR 患者住院天數預測系統

## 專案概述

本專案使用合成電子病歷資料建立住院天數回歸預測模型。流程包含資料清理、缺失值填補、One-Hot Encoding、低重要性特徵刪除、標準化、五個模型訓練與效能比較。

**資料集**: `data/synthetic_ehr_500.xlsx`  
**資料規模**: 500 位患者、原始 32 欄  
**預測目標**: `length_of_stay_days`  
**目前特徵版本**: One-Hot 後 48 個特徵，刪除倒數 17 個低重要性特徵後保留 31 個  
**最佳模型**: Random Forest，Test R² = 0.5139、Test MAE = 1.08 天

---

## 快速統計

| 指標 | 值 |
|------|---:|
| 訓練樣本 | 400 筆 |
| 測試樣本 | 100 筆 |
| 原始欄位數 | 32 |
| One-Hot 後特徵數 | 48 |
| 目前保留特徵數 | 31 |
| 刪除低重要性特徵數 | 17 |
| 最佳模型 | Random Forest |
| 最佳 Test R² | 0.5139 |
| 最佳 Test MSE | 2.4400 |
| 最佳 Test MAE | 1.0800 天 |
| ±2 天成功率 | 93.0% |

---

## 快速開始

### 1. 建立環境

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 執行完整流程

```bash
python notebooks/data_preprocessing.py
python notebooks/model_training.py
python notebooks/model_validation.py
python notebooks/data_analysis.py
```

若要重現目前 31 特徵版本，在 `data_preprocessing.py` 提示時依序輸入：

```text
請輸入 RANK_BY_MODEL (0-5): 5
請輸入 N_BOTTOM_TO_DROP (0-48): 17
```

代表依據五模型共同重要性，刪除倒數 17 個特徵。

### 3. 查看結果

- 效能報告: [REPORT.md](REPORT.md)
- 前處理與特徵刪除細節: [DETAIL.md](DETAIL.md)
- 圖表輸出: `outputs/`
- 模型與指標: `models/`、`model_results/`

---

## 專案結構

```text
.
├── .gitignore
├── README.md
├── REPORT.md
├── DETAIL.md
├── complete_pipeline.py
├── requirements.txt
│
├── data/
│   ├── README.md
│   └── synthetic_ehr_500.xlsx
│
├── notebooks/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_validation.py
│   └── data_analysis.py
│
├── processed_data/
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   ├── y_test.csv
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── process_info.pkl
│
├── models/
│   ├── 1_Linear Regression.pkl
│   ├── 2_Ridge Regression.pkl
│   ├── 3_Decision Tree.pkl
│   ├── 4_Random Forest.pkl
│   └── 5_XGBoost.pkl
│
├── model_results/
│   ├── complete_performance_metrics.csv
│   ├── feature_importance_ranking_array.pkl
│   ├── feature_importance_ranking_original.pkl
│   ├── feature_importance_ranking_model1_original.pkl
│   ├── feature_importance_ranking_model2_original.pkl
│   ├── feature_importance_ranking_model3_original.pkl
│   ├── feature_importance_ranking_model4_original.pkl
│   ├── feature_importance_ranking_model5_original.pkl
│   ├── model_results.csv
│   ├── performance_metrics.json
│   ├── training_summary.pkl
│   └── validation_summary.json
│
└── outputs/
    ├── data_preprocessing/
    │   ├── 00_missing_values_distribution.png
    │   ├── 01_correlation_with_target.png
    │   ├── 02_length_of_stay_by_diagnosis.png
    │   └── 03_length_of_stay_distribution.png
    │
    ├── model_feature_importance/
    │   ├── combined_feature_importance_rank_sum.csv
    │   ├── combined_feature_importance_rank_sum.png
    │   ├── 1_Linear Regression/
    │   │   ├── feature_importance.csv
    │   │   └── feature_importance.png
    │   ├── 2_Ridge Regression/
    │   │   ├── feature_importance.csv
    │   │   └── feature_importance.png
    │   ├── 3_Decision Tree/
    │   │   ├── feature_importance.csv
    │   │   └── feature_importance.png
    │   ├── 4_Random Forest/
    │   │   ├── feature_importance.csv
    │   │   └── feature_importance.png
    │   └── 5_XGBoost/
    │       ├── feature_importance.csv
    │       └── feature_importance.png
    │
    └── prediction_error_analysis/
        ├── 01_error_distribution_comparison.png
        └── 02_success_rate_comparison.png
```

> `.venv/` 與 `__pycache__/` 為本機環境與 Python 快取檔，未列入主要專案架構。

---

## GitHub 上傳說明

本專案已整理為可直接上傳 GitHub 的版本：

- `.gitignore` 已排除 `.venv/`、`__pycache__/`、IDE 設定與系統暫存檔。
- `data/` 保留 synthetic data，未包含真實患者個資。
- `processed_data/`、`models/`、`model_results/`、`outputs/` 保留，方便審查者直接查看已產生的資料、模型、效能與圖表。
- 單一檔案大小皆低於一般 GitHub 上傳限制，目前不需要 Git LFS。

首次上傳可使用：

```bash
git init
git add .
git commit -m "Initial EHR length-of-stay prediction project"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

---

## 五個模型效能摘要

| 模型 | Train MSE | Test MSE | Train MAE | Test MAE | Test R² |
|------|----------:|---------:|----------:|---------:|--------:|
| Linear Regression | 2.2175 | 3.0600 | 1.1125 | 1.3000 | 0.3904 |
| Ridge Regression | 2.2625 | 3.0600 | 1.1225 | 1.3000 | 0.3904 |
| Decision Tree | 1.5400 | 4.5500 | 0.7550 | 1.3900 | 0.0936 |
| Random Forest | 0.7775 | 2.4400 | 0.5225 | 1.0800 | 0.5139 |
| XGBoost | 0.0175 | 3.2100 | 0.0175 | 1.1700 | 0.3606 |

依 Test R²、Test MSE、Test MAE 綜合判斷，Random Forest 是目前最佳模型。

---

## 特徵重要性與刪除策略

目前特徵刪除使用 `model_results/` 裡的 6 個 `original.pkl` 排名檔；其中第 6 個 `feature_importance_ranking_original.pkl` 是五模型共同排名，也是目前 31 特徵版本的刪除依據。

```text
feature_importance_ranking_original.pkl = 五模型共同重要性排名
```

這樣能同時參考線性模型、樹模型與 boosting 模型，避免特徵刪除只服務單一模型。`outputs/model_feature_importance/` 裡的 CSV/PNG 是後續分析輸出，不是目前刪除特徵時讀取的檔案。若作業或部署要求必須依據單一模型，則建議依據 Random Forest，因為它是本專案測試集表現最佳模型。

五模型共同重要性前 5 名：

| 排名 | 特徵 | 說明 |
|-----:|------|------|
| 1 | heart_rate | 心跳率 |
| 2 | respiratory_rate | 呼吸速率 |
| 3 | creatinine_mg_dl | 肌酐 |
| 4 | primary_dx_group_Chest Pain | 主診斷為胸痛 |
| 5 | copd | 慢性阻塞性肺病旗標 |

完整特徵重要性與刪除清單請見 [REPORT.md](REPORT.md) 與 [DETAIL.md](DETAIL.md)。

---

## 前處理流程

1. 讀取 `synthetic_ehr_500.xlsx`
2. 移除識別碼、日期與後驗資訊欄位
3. 使用 KNN 補數值缺失值
4. 使用相似度補類別缺失值
5. 對 5 個類別欄位做 One-Hot Encoding
6. 依特徵重要性刪除倒數特徵
7. 以 80/20 分割訓練集與測試集
8. 使用 StandardScaler 標準化
9. 訓練 Linear Regression、Ridge、Decision Tree、Random Forest、XGBoost
10. 輸出模型效能、特徵重要性與誤差分析圖表

---

## 評估指標說明

| 指標 | 說明 |
|------|------|
| MSE | 均方誤差，越低越好 |
| RMSE | MSE 開根號，單位與住院天數相同 |
| MAE | 平均絕對誤差，越低越好 |
| R² | 解釋變異比例，越高越好 |
| MAPE | 平均絕對百分比誤差 |
| 直接命中率 | 預測天數完全正確的比例 |
| ±1 天成功率 | 誤差在 1 天內的比例 |
| ±2 天成功率 | 誤差在 2 天內的比例 |

---

## 常見問題

### 為何選 Random Forest？

Random Forest 的 Test R² 最高，Test MSE 與 Test MAE 最低，代表它在測試集上的整體泛化能力最好。

### 為何刪除特徵使用五模型共同重要性？

因為特徵刪除屬於前處理決策，使用共同重要性可以降低單一模型偏好造成的風險。若只想為最終模型服務，則可改用 `RANK_BY_MODEL=3`，也就是 Random Forest。

### XGBoost 為何不是最佳模型？

XGBoost 的 Train MSE 為 0.0175，但 Test MSE 為 3.2100，訓練集表現非常好但測試集泛化不如 Random Forest，因此不選為最佳模型。

---

**最後更新**: 2026-05-20  
**版本**: 2.1
