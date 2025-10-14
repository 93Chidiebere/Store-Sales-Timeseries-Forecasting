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

### 🛠️ Tech Stack

Language: Python

Libraries: Pandas, NumPy, Matplotlib, Seaborn, Ticker, Datetime

Environment: Jupyter Notebook

Version Control: Git, GitHub


👨‍💻 Author

Chidiebere V. Christopher

Data Scientist | Machine Learning Engineer

💡 Passionate about building data-driven systems that connect analytics with business impact.
