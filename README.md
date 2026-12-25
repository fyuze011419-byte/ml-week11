# 人工神經網路（ANN）：分類與迴歸

用 R 的 `nnet` 套件建立只有一個隱藏層的 ANN，並和傳統的迴歸模型比較。

- **案例一（課堂練習）**：乳癌腫塊分類，Logistic Regression 與 ANN
- **案例二（延伸練習）**：糖尿病病程進展預測，Linear Regression 與 ANN

僅供課程練習，不能用於診斷或醫療決策。

## 檔案

| 檔案 | 內容 |
|---|---|
| `01-breast-cancer/01_乳癌分類.R` | 案例一程式（課程提供） |
| `01-breast-cancer/breast_cancer_wdbc.csv` | 569 筆、30 個特徵，惡性 = 1、良性 = 0 |
| `01-breast-cancer/Results_乳癌分類/` | 案例一的圖與表 |
| `02-diabetes/02_糖尿病病程進展.R` | 案例二程式 |
| `02-diabetes/diabetes_progression.csv` | 442 筆、10 個解釋變數，Y 是一年後的病程進展指標 |
| `02-diabetes/results/` | 案例二的圖與表 |

執行前先安裝 `nnet`，再把工作目錄設在該案例的資料夾。

## 案例一：乳癌分類

使用 6 個特徵，依類別分層切成 75% 訓練（426 筆）、25% 測試（143 筆），只用訓練資料計算標準化的平均數與標準差。ANN 是 6–6–1 架構。

| 模型 | Accuracy | Sensitivity | Specificity | AUC | Log Loss |
|---|---|---|---|---|---|
| Logistic Regression | 94.4% | 90.6% | 96.7% | 0.993 | 0.102 |
| ANN | 94.4% | 90.6% | 96.7% | 0.987 | 0.176 |

- 兩個模型都答對 135 筆，漏掉 5 個惡性、誤判 3 個良性，但答錯的不完全是同一批，只有 5 筆是兩個都錯。
- ANN 的 Log Loss 較高，因為它答錯時常常很有把握，例如有惡性個案被預測成接近 0。
- ANN 比較複雜，在這份資料上卻沒有比較好。

ANN 改變判斷門檻的結果：

| 門檻 | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| 0.3 | 95.1% | 94.3% | 95.6% |
| 0.5 | 94.4% | 90.6% | 96.7% |
| 0.7 | 95.1% | 90.6% | 97.8% |

門檻降到 0.3，漏掉的惡性從 5 個減為 3 個，代價是多誤判 1 個良性。如果漏診比較嚴重，較低的門檻比較合適。不過正式選門檻要用驗證資料，不能看測試集決定。

### 圖 1　ROC 曲線

<img src="01-breast-cancer/Results_乳癌分類/07_ROC_comparison.png" alt="ROC 曲線" width="600">

### 圖 2　預測機率

<img src="01-breast-cancer/Results_乳癌分類/08_predicted_probability.png" alt="預測機率" width="600">

## 案例二：糖尿病病程進展

### 圖 3　資料探索

<img src="02-diabetes/results/fig1_eda.png" alt="Y 分布與 BMI 散點圖" width="700">

Y 稍微右偏（偏態係數 0.44）。BMI 越高，病程指標大致越高（相關係數 0.59），關係接近直線，但分散程度很大。

### 選模：只看驗證集

資料切成訓練 265 筆、驗證 88 筆、測試 89 筆。X 和 Y 的標準化參數只用訓練集計算。

| 模型 | 訓練 RMSE | 驗證 RMSE |
|---|---|---|
| Linear Regression | 53.4 | 52.8 |
| ANN-3 | 47.1 | **54.2** |
| ANN-6 | 37.0 | 74.8 |
| ANN-10 | 28.8 | 87.6 |

神經元越多，訓練誤差越小，驗證誤差卻越大，這就是過度配適。因此選 size = 3。

### 測試結果

合併訓練與驗證資料重新估計後，只在測試集評估一次：

| 模型 | RMSE | MAE | R² |
|---|---|---|---|
| 全部猜平均（基準） | 81.3 | 69.2 | 0.00 |
| Linear Regression | **56.0** | **47.4** | **0.53** |
| ANN-3 | 62.9 | 50.7 | 0.40 |

Linear Regression 三項指標都比較好，ANN 沒有帶來改善。可能的原因是資料只有 442 筆，而且變數和 Y 的關係接近線性，ANN 多出來的彈性大多用來記住雜訊。

### 圖 4　實際值與預測值

<img src="02-diabetes/results/fig2_observed_vs_predicted.png" alt="實際值與預測值" width="700">

兩個模型都有把高的猜低、低的猜高的情形。

### 圖 5　殘差圖

<img src="02-diabetes/results/fig3_residual_vs_fitted.png" alt="殘差圖" width="700">

兩個模型的殘差都散得很開，ANN 的極端殘差比較多。

## 限制

- 結果只來自一次隨機切割，換一次切割數字會不同。
- ANN 的起始權重是隨機的，只試了一組；`decay` 固定為 0.01，沒有調整。
- 案例二的 `progression` 是病程指標，不是得糖尿病的機率。

## 總結

- ANN 不一定比簡單的模型好，要先和基準模型比較。
- 訓練誤差變小不代表預測變準，要看沒看過的資料。
- 測試集只能最後用一次，不能拿來選模型。

## 資料來源

- Wolberg et al. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository. DOI: 10.24432/C5DW2B
- Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least Angle Regression. *Annals of Statistics*, 32, 407–499.
