# 🕒 Time Series Forecasting for Retail Sales  

## 📘 Project Overview  
This project focuses on preparing and engineering features for a **retail sales forecasting model**. It aims to predict future sales across multiple stores and product categories using historical data. The workflow demonstrates practical data engineering and analytical skills which are essential for building reliable forecasting systems in the real world.  

## 💼 Business Context  
In retail, accurate sales forecasting is critical for inventory planning, staffing, and marketing. By understanding patterns across time, stores, and product categories, businesses can make data-driven decisions that reduce waste, improve customer satisfaction, and increase profit margins.  

## 🧩 Datasets Used  
The project leverages multiple related datasets:  
- **Train** – Historical sales data by store and item.
- **Test** – Similar structure to train (for future forecasting).
- **Stores** – Metadata about each store (location, type, etc.).
- **Oil** – Daily oil prices, which can influence consumer spending.
- **Transactions** – Number of daily transactions per store.

Each dataset was integrated to enrich the training data and enable robust feature engineering.

## ⚙️ Data Pipeline & Feature Engineering  

The core steps implemented include:  

### 1. Data Loading & Inspection  
- Imported CSV files into Pandas DataFrames using the Kaggle API.  
- Checked for missing values, data types, and consistency.  

### 2. Data Merging  
- Combined the `train` dataset with `stores`, `items`, `oil`, and `transactions` using store and date keys.  
- Efficiently handled memory constraints during merging.  

### 3. Data Cleaning  
- Filled missing oil price values using forward fill (`ffill`).  
- Ensured consistent date formatting and alignment across datasets.  

### 4. Feature Engineering  
Extracted temporal and trend-based features:  

```python
train['day_of_week'] = train['date'].dt.dayofweek
train['month'] = train['date'].dt.month
```

Created lag and rolling mean features:
```python
train['lag_1'] = train.groupby(['store_nbr', 'item_nbr'])['sales'].shift(1)
train['rolling_mean_7'] = train.groupby(['store_nbr', 'item_nbr'])['sales'].transform(lambda x: x.rolling(7).mean())
```
These help capture short-term fluctuations and highlight longer-term trends.

### 5. Exploratory Analysis

Visualized sales trends over time using Matplotlib.

Observed weekly and monthly sales patterns across stores.

Interpreted the influence of oil prices and transaction counts on overall sales.

# Deep Learning — Time Series Forecasting (PyTorch)

This folder/notebook contains the Deep Learning extension to the *Corporación Favorita* time series forecasting task.  
It complements the LightGBM baseline and demonstrates production-minded steps for training, evaluating and running inference on large test sets.

---

## Quick summary

- **Goal:** Forecast daily store-family sales using historical sales, promotions, transactions and external features (oil price, calendar features).
- **Model:** PyTorch feedforward (or recurrent) neural network trained on engineered time-series features (lag_1, lag_3, lag_7, rolling_mean_7, day_of_week, month, plus categorical encodings).
- **Key engineering:** memory-safe inference for large test sets (>1M rows) via group-wise sequential feature building and batch prediction.
- **Metric:** RMSLE (Root Mean Squared Logarithmic Error) used for validation.

---

## Files in this folder

- `Timeseries_ML.ipynb` — Notebook with end-to-end pipeline: preprocessing → feature engineering → LightGBM → Deep Learning training → batch inference on large test set.
- `model/` — (recommended) directory to store trained PyTorch model files: `model.pt`
- `artifacts/` — (recommended) directory for preprocessing objects:
  - `scaler_X.joblib` — fitted StandardScaler for input features
  - `scaler_y.joblib` — (optional) fitted scaler for target
  - `label_encoders.pkl` — mapping of categorical encoders
- `README.md` — This document (Deep Learning section)

> **Note:** model and artifact files are binary and can be large. Use Git LFS for storing them in the repo (instructions below).

---

## How the DL pipeline works (high level)

1. **Preprocessing**
   - Load `train.csv` and `test.csv`.
   - Convert `date` to `datetime`.
   - Encode categorical columns (`store_nbr`, `family`) using `LabelEncoder` fitted on training data. Unseen categories in `test` are handled safely (map to `unknown` or a fallback).
   - Create time features: `Day_of_week`, `Month`.

2. **Feature Engineering (Train only)**
   - Sort by `['store_nbr', 'family', 'date']`.
   - Create lag features: `lag_1`, `lag_3`, `lag_7`.
   - Create rolling mean: `rolling_mean_7` (shifted so current day is not used).
   - Drop rows that don't have enough history for lag features (or fill appropriately).

3. **Scaling**
   - Fit `StandardScaler` on training features (`scaler_X`) and persist it with `joblib`.
   - (Optionally) fit `scaler_y` on target if target scaling used.

4. **Model**
   - PyTorch feedforward network (example):
     ```py
     class SalesForecastNN(nn.Module):
         def __init__(self, input_dim):
             super().__init__()
             self.model = nn.Sequential(
                 nn.Linear(input_dim, 128),
                 nn.ReLU(),
                 nn.Dropout(0.2),
                 nn.Linear(128, 64),
                 nn.ReLU(),
                 nn.Dropout(0.2),
                 nn.Linear(64, 1)
             )
         def forward(self, x):
             return self.model(x)
     ```
   - Trained with `Adam` optimizer and MSE or RMSLE-based loss. Training via `DataLoader` to stream batches.

5. **Validation**
   - Evaluate with `RMSLE` on a holdout validation split (or time-series split). Compare LightGBM vs DL performances.

6. **Memory-safe Inference (Large test set)**
   - Do **not** build the entire test feature matrix at once.
   - Strategy used:
     - Build a per-group (`store_nbr`, `family`) **history deque** from the end of `train` (last 7 sales).
     - Iterate group-by-group through sorted `test` rows, build per-row features using the group history, scale features, predict in small batches, append predicted values to the group's history (so subsequent test rows use previous predictions as lags).
     - This keeps peak memory low and avoids building a huge in-memory feature matrix.
   - Tools: `scaler_X.transform()` on small batches, `torch.no_grad()` for inference, batch size adjustable (e.g., 1024).

7. **Save predictions**
   - Predictions are attached to `test['predicted_sales']` and can be exported as CSV with only key columns: `id, date, store_nbr, family, predicted_sales`.

---

### 🛠️ Tech Stack

Language: Python

Libraries: Pandas, NumPy, Matplotlib, Seaborn, Ticker, Datetime, torch.nn, torch.optim, sklearn, os


Environment: Jupyter Notebook

Version Control: Git, GitHub


👨‍💻 Author

Chidiebere V. Christopher

Data Scientist | Machine Learning Engineer

💡 Passionate about building data-driven systems that connect analytics with business impact.
