# 資料前處理與特徵選擇技術文檔

## 概述

本文檔說明 EHR 患者住院天數預測專案的資料前處理流程、特徵刪除策略，以及「要依據哪個模型選特徵」的判斷方式。

**輸入資料**: `data/synthetic_ehr_500.xlsx`  
**樣本數**: 500 筆患者記錄  
**原始欄位數**: 32 欄  
**目標變數**: `length_of_stay_days`，範圍為 1-20 天  
**目前模型使用特徵數**: 31 個

---

## 1. 資料載入與初步檢查

前處理程式會先讀取原始 Excel 檔，確認資料形狀、目標變數範圍、欄位型態與缺失值分布。

主要檢查項目：

- 資料筆數與欄位數是否符合預期
- `length_of_stay_days` 是否存在且可作為回歸目標
- 數值欄位與類別欄位型態
- 缺失值欄位、缺失數量與比例

原始資料中主要缺失值如下：

| 欄位 | 缺失數 | 缺失比例 |
|------|-------:|---------:|
| crp_mg_l | 76 | 15.2% |
| smoking_status | 52 | 10.4% |
| hemoglobin_g_dl | 27 | 5.4% |
| platelet_k_ul | 26 | 5.2% |
| wbc_k_ul | 26 | 5.2% |
| creatinine_mg_dl | 24 | 4.8% |
| glucose_mg_dl | 24 | 4.8% |
| spo2 | 18 | 3.6% |
| sodium_mmol_l | 16 | 3.2% |
| bmi | 16 | 3.2% |
| potassium_mmol_l | 14 | 2.8% |
| temperature_c | 10 | 2.0% |

---

## 2. 初始欄位排除

前處理會先移除不適合作為模型輸入的欄位，再將 `length_of_stay_days` 作為 y。

| 欄位 | 排除原因 |
|------|----------|
| patient_id | 純識別碼，沒有預測意義 |
| encounter_id | 就醫紀錄識別碼，沒有泛化預測價值 |
| admission_date | 日期欄位，未轉換為可用時間特徵 |
| icu_transfer | 可能與住院過程結果高度相關，避免洩漏或後驗資訊 |
| discharge_disposition | 出院結果欄位，屬於住院後資訊 |
| readmission_30d | 再入院標籤，非本次住院天數預測特徵 |

排除後，模型候選特徵為 25 欄：

- 數值特徵: 20 欄
- 類別特徵: 5 欄，包含 `admission_type`、`department`、`sex`、`smoking_status`、`primary_dx_group`

---

## 3. 缺失值處理

### 3.1 數值欄位：KNN Imputation

數值欄位使用 `KNNImputer(n_neighbors=5, weights='distance')` 填補。

選擇理由：

- 使用相似患者資料估計缺失值，比單純平均值更能保留資料結構
- `k=5` 在穩定性與局部相似性之間取得平衡
- `weights='distance'` 讓較相近的樣本有較高影響力

### 3.2 文字/類別欄位：相似度填補

類別欄位若有缺失，程式會根據數值欄位計算與其他患者的歐幾里得距離，取最相似患者的同欄位值進行填補。

此方法可避免直接以眾數填補造成類別分布過度集中。

---

## 4. 類別特徵編碼

類別特徵使用 One-Hot Encoding：

```python
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=False, dtype=int)
```

編碼對象：

| 欄位 | 類別數 |
|------|-------:|
| admission_type | 4 |
| department | 9 |
| sex | 2 |
| smoking_status | 3 |
| primary_dx_group | 10 |

編碼前後特徵數：

| 階段 | 特徵數 |
|------|-------:|
| 初始排除後 | 25 |
| One-Hot Encoding 後 | 48 |
| 刪除低重要性特徵後 | 31 |

---

## 5. 刪除較差特徵

`notebooks/data_preprocessing.py` 在 One-Hot Encoding 後提供低重要性特徵刪除功能。刪除依據來自先前模型訓練產生的固定重要性排名，避免每次刪除後重新排名造成結果不穩定。

### 5.1 可調整參數

```python
RANK_BY_MODEL = 5
N_BOTTOM_TO_DROP = 17
```

| 參數 | 說明 |
|------|------|
| `RANK_BY_MODEL` | 決定要依據哪一個模型或共同排名刪除特徵 |
| `N_BOTTOM_TO_DROP` | 要刪除的倒數特徵數量，0 代表不刪除 |

`RANK_BY_MODEL` 對應表：

| 值 | 依據 | 排名檔案 |
|---:|------|----------|
| 0 | Linear Regression | `feature_importance_ranking_model1_original.pkl` |
| 1 | Ridge Regression | `feature_importance_ranking_model2_original.pkl` |
| 2 | Decision Tree | `feature_importance_ranking_model3_original.pkl` |
| 3 | Random Forest | `feature_importance_ranking_model4_original.pkl` |
| 4 | XGBoost | `feature_importance_ranking_model5_original.pkl` |
| 5 | 五模型共同重要性 | `feature_importance_ranking_original.pkl` |

也就是說，`model_results/` 中共有 6 個 `original.pkl` 排名檔：前 5 個分別代表單一模型，第 6 個 `feature_importance_ranking_original.pkl` 代表五模型共同排名。目前刪除特徵時使用的是第 6 個 pkl。

### 5.2 目前採用設定

目前 `processed_data/` 中的資料使用：

- `RANK_BY_MODEL = 5`
- `N_BOTTOM_TO_DROP = 17`
- 刪除後特徵數: 31

也就是依據 `feature_importance_ranking_original.pkl` 這份五模型共同排名，刪除最不重要的 17 個特徵。`outputs/model_feature_importance/` 裡的 CSV/PNG 是分析與視覺化輸出，不是目前前處理刪除特徵時讀取的依據。

刪除清單如下，由最不重要到較不重要排列：

| 順序 | 刪除特徵 |
|-----:|----------|
| 1 | admission_type_Emergency |
| 2 | ckd |
| 3 | smoking_status_Current |
| 4 | department_Gastroenterology |
| 5 | diabetes |
| 6 | sex_Male |
| 7 | admission_type_Transfer |
| 8 | sex_Female |
| 9 | department_Endocrinology |
| 10 | primary_dx_group_COPD Exacerbation |
| 11 | smoking_status_Never |
| 12 | platelet_k_ul |
| 13 | primary_dx_group_GI Bleed |
| 14 | bmi |
| 15 | primary_dx_group_T2DM Complication |
| 16 | department_Emergency Medicine |
| 17 | smoking_status_Former |

### 5.3 要依據哪個模型選特徵

選擇依據要看目標：

| 目標 | 建議依據 | 理由 |
|------|----------|------|
| 建立通用前處理版本 | 五模型共同重要性 (`RANK_BY_MODEL=5`) | 綜合線性模型、樹模型與 boosting 模型，較不會過度迎合單一模型 |
| 為最終部署模型做精簡 | Random Forest (`RANK_BY_MODEL=3`) | 本專案 Random Forest 的 Test R² 最高、Test MSE 與 Test MAE 最低 |
| 解釋線性關係 | Linear/Ridge (`RANK_BY_MODEL=0` 或 `1`) | 係數較容易解釋，但泛化表現低於 Random Forest |
| 不建議作為主要刪除依據 | Decision Tree (`RANK_BY_MODEL=2`) | 單棵樹較不穩定，Test R² 最低 |
| 僅作為輔助交叉檢查 | XGBoost (`RANK_BY_MODEL=4`) | Train MSE 極低但 Test MSE 較高，有過度擬合跡象 |

本專案文件採用五模型共同重要性作為特徵刪除依據；若報告需要指定單一模型，則應選 Random Forest，因為它是目前測試集表現最佳模型。

---

## 6. 訓練/測試集分割

資料使用 80/20 隨機分割：

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42
)
```

分割結果：

| 資料集 | 筆數 | 比例 |
|--------|-----:|-----:|
| 訓練集 | 400 | 80% |
| 測試集 | 100 | 20% |

`random_state=42` 用於確保每次執行可重現。

---

## 7. 特徵標準化

模型訓練前使用 `StandardScaler`：

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

標準化公式：

```text
x_scaled = (x - mean) / std
```

重要原則：

- 只在訓練集上 `fit`
- 測試集只使用訓練集學到的 scaler 進行 `transform`
- 避免測試集資訊洩漏到訓練流程

---

## 8. 輸出檔案

前處理輸出保存在 `processed_data/`：

| 檔案名 | 說明 |
|--------|------|
| `X_train.csv` | 訓練集特徵，400 筆、31 個特徵 |
| `X_test.csv` | 測試集特徵，100 筆、31 個特徵 |
| `y_train.csv` | 訓練集目標值 |
| `y_test.csv` | 測試集目標值 |
| `scaler.pkl` | 訓練集 fit 出來的 StandardScaler |
| `feature_names.pkl` | 目前保留的 31 個特徵名稱 |
| `process_info.pkl` | 前處理摘要資訊 |

模型與特徵重要性輸出保存在：

| 路徑 | 說明 |
|------|------|
| `models/` | 五個已訓練模型 |
| `model_results/model_results.csv` | 訓練集與測試集完整模型指標 |
| `model_results/complete_performance_metrics.csv` | 測試集效能摘要 |
| `outputs/model_feature_importance/` | 各模型與共同特徵重要性圖表/CSV，作為分析輸出，非刪除依據 |

---

## 9. 參數決策表

| 步驟 | 參數/方法 | 目前值 | 理由 |
|------|-----------|--------|------|
| 數值缺失值填補 | KNN | `k=5`, `weights='distance'` | 用相似患者估計缺失值 |
| 類別缺失值填補 | 相似度填補 | 最近患者類別值 | 避免眾數填補過度集中 |
| 類別編碼 | One-Hot | `drop_first=False` | 保留完整類別資訊 |
| 特徵刪除依據 | `RANK_BY_MODEL` | 5 | 使用五模型共同重要性 |
| 刪除特徵數 | `N_BOTTOM_TO_DROP` | 17 | 由 48 個特徵精簡至 31 個 |
| 訓練/測試分割 | `test_size` | 0.2 | 保留 20% 作為未見資料 |
| 隨機種子 | `random_state` | 42 | 確保結果可重現 |
| 特徵縮放 | StandardScaler | 訓練集 fit、測試集 transform | 避免資料洩漏 |

---

**最後更新**: 2026-05-20
