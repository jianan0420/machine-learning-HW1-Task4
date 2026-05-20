# EHR 模型效能分析報告

## 五個模型效能比較

以下數值根據 `model_results/model_results.csv` 計算；MSE 由 RMSE 平方取得，且預測值已依訓練程式四捨五入為整數天數。

| 模型 | Train MSE | Test MSE | Train MAE | Test MAE | Test R² |
|------|----------:|---------:|----------:|---------:|--------:|
| Linear Regression | 2.2175 | 3.0600 | 1.1125 | 1.3000 | 0.3904 |
| Ridge Regression | 2.2625 | 3.0600 | 1.1225 | 1.3000 | 0.3904 |
| Decision Tree | 1.5400 | 4.5500 | 0.7550 | 1.3900 | 0.0936 |
| Random Forest | 0.7775 | 2.4400 | 0.5225 | 1.0800 | 0.5139 |
| XGBoost | 0.0175 | 3.2100 | 0.0175 | 1.1700 | 0.3606 |

### 測試集完整指標

| 模型 | MAE (天) | RMSE (天) | R² | MAPE (%) | 直接命中率 | ±1 天成功率 | ±2 天成功率 |
|------|---------:|----------:|---:|---------:|-----------:|-------------:|-------------:|
| Linear Regression | 1.30 | 1.7493 | 0.3904 | 30.59 | 20.0% | 68.0% | 91.0% |
| Ridge Regression | 1.30 | 1.7493 | 0.3904 | 30.59 | 20.0% | 68.0% | 91.0% |
| Decision Tree | 1.39 | 2.1331 | 0.0936 | 30.02 | 29.0% | 71.0% | 81.0% |
| **Random Forest** | **1.08** | **1.5620** | **0.5139** | **24.39** | **28.0%** | **79.0%** | **93.0%** |
| XGBoost | 1.17 | 1.7916 | 0.3606 | 26.77 | 31.0% | 75.0% | 91.0% |

### 最佳模型：Random Forest

Random Forest 在測試集上同時取得最低 Test MSE、最低 Test MAE，以及最高 Test R²，因此作為本專案的主要推薦模型。

- Test R²: **0.5139**
- Test MSE: **2.4400**
- Test MAE: **1.0800 天**
- Test RMSE: **1.5620 天**
- ±2 天成功率: **93.0%**

XGBoost 的 Train MSE 僅 0.0175，但 Test MSE 升至 3.2100，顯示訓練集擬合非常強、泛化表現不如 Random Forest。Decision Tree 也有類似落差，因此不作為主要依據。

---

## 特徵刪除與目前資料版本

原始前處理在 One-Hot Encoding 後共有 48 個特徵；目前 `processed_data/` 版本依照五模型共同重要性排名刪除倒數 17 個較差特徵，保留 **31 個特徵**。

目前使用的特徵刪除設定如下。刪除依據是 `model_results/` 裡的 6 個 `original.pkl` 排名檔，其中第 6 個 `feature_importance_ranking_original.pkl` 代表五模型共同排名。

| 參數 | 值 | 說明 |
|------|---:|------|
| `RANK_BY_MODEL` | 5 | 使用五模型共同重要性排名 |
| `N_BOTTOM_TO_DROP` | 17 | 刪除重要性倒數 17 個特徵 |
| 排名檔案 | `model_results/feature_importance_ranking_original.pkl` | 第 6 個 original pkl，代表五模型共同排名 |

刪除的 17 個特徵如下，由最不重要到較不重要排列：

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

---

## 特徵重要性分析

共同排名來自 `model_results/feature_importance_ranking_original.pkl`。這份 pkl 是第 6 個 original 排名檔，代表五個模型的共同特徵重要性排序；特徵刪除時使用的是這份固定 pkl 排名，不是 `outputs/` 底下另外輸出的 CSV。

### 五模型共同重要性前 15 名

| 排名 | 特徵名稱 |
|-----:|----------|
| 1 | heart_rate |
| 2 | respiratory_rate |
| 3 | creatinine_mg_dl |
| 4 | primary_dx_group_Chest Pain |
| 5 | copd |
| 6 | age |
| 7 | department_Neurology |
| 8 | primary_dx_group_Stroke |
| 9 | primary_dx_group_Pneumonia |
| 10 | crp_mg_l |
| 11 | wbc_k_ul |
| 12 | spo2 |
| 13 | temperature_c |
| 14 | hemoglobin_g_dl |
| 15 | primary_dx_group_CKD Exacerbation |

### Random Forest 重要特徵前 15 名

| 排名 | 特徵名稱 | 重要性 |
|-----:|----------|-------:|
| 1 | heart_rate | 0.1938 |
| 2 | respiratory_rate | 0.1440 |
| 3 | age | 0.1061 |
| 4 | creatinine_mg_dl | 0.1055 |
| 5 | hemoglobin_g_dl | 0.0605 |
| 6 | primary_dx_group_Chest Pain | 0.0415 |
| 7 | glucose_mg_dl | 0.0359 |
| 8 | sodium_mmol_l | 0.0355 |
| 9 | wbc_k_ul | 0.0346 |
| 10 | crp_mg_l | 0.0314 |
| 11 | temperature_c | 0.0293 |
| 12 | potassium_mmol_l | 0.0274 |
| 13 | systolic_bp | 0.0245 |
| 14 | spo2 | 0.0232 |
| 15 | department_Neurology | 0.0214 |

### XGBoost 重要特徵前 15 名

| 排名 | 特徵名稱 | 重要性 |
|-----:|----------|-------:|
| 1 | copd | 0.1624 |
| 2 | primary_dx_group_Chest Pain | 0.1577 |
| 3 | heart_rate | 0.0924 |
| 4 | respiratory_rate | 0.0736 |
| 5 | department_Neurology | 0.0631 |
| 6 | primary_dx_group_Stroke | 0.0556 |
| 7 | admission_type_Elective | 0.0378 |
| 8 | creatinine_mg_dl | 0.0348 |
| 9 | hypertension | 0.0299 |
| 10 | department_Internal Medicine | 0.0295 |
| 11 | department_Cardiology | 0.0260 |
| 12 | hemoglobin_g_dl | 0.0256 |
| 13 | sodium_mmol_l | 0.0232 |
| 14 | wbc_k_ul | 0.0215 |
| 15 | glucose_mg_dl | 0.0182 |

---

## 關鍵結論

- 若目標是選最終預測模型，依據測試集表現選 **Random Forest**，因為它的 Test R² 最高且 Test MSE/MAE 最低。
- 若目標是刪除較差特徵，建議優先使用五模型共同重要性，避免只配合單一模型；若作業要求必須依據單一模型，則使用 Random Forest。
- 刪除倒數 17 個特徵後，目前保留 31 個特徵，模型仍維持 Random Forest 為最佳，±2 天成功率達 93.0%。

---

**最後更新**: 2026-05-20
