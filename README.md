# Automobile Price Prediction (PRCP-1017)

A machine learning project that predicts car prices from their specifications. It covers data cleaning, exploratory data analysis (EDA), and a comparison of four regression models.

## Project Overview

The goals of this project are to:

1. Perform a complete EDA on the automobile dataset.
2. Build models that estimate car prices from the available features.
3. Compare multiple models and recommend the best one for production.
4. Document the challenges faced and the techniques used.

## Dataset

- **Source:** UCI Automobile (1985 Imports) dataset
- **Size:** about 200 rows and 26 columns
- **Target:** `price`
- **Numeric features:** wheel-base, length, width, height, curb-weight, engine-size, bore, stroke, compression-ratio, horsepower, peak-rpm, city-mpg, highway-mpg, normalized-losses, symboling
- **Categorical features:** make, fuel-type, aspiration, num-of-doors, body-style, drive-wheels, engine-location, engine-type, num-of-cylinders, fuel-system

Place the CSV at `data/auto_imports.csv`. The file has no header row, so column names are assigned in the notebook.

## Approach

1. **Data cleaning**
   - Replaced `"?"` placeholders with `NaN`.
   - Converted numeric columns stored as text to proper numeric types.
   - Imputed missing numeric values with the **median** and categorical values with the **mode**.
2. **Exploratory data analysis**
   - Price distribution, correlation heatmap, and correlation with price.
   - Price vs. engine size, drive wheels, and make.
3. **Feature engineering**
   - One-hot encoding of categorical columns (`drop_first=True`).
4. **Modelling**
   - 80/20 train-test split (`random_state=42`).
   - Trained and evaluated four models using MAE, RMSE, and R².

## Key EDA Insights

- Prices are right-skewed. Most cars fall between 5,000 and 15,000, with luxury cars above 40,000.
- `engine-size`, `curb-weight`, `horsepower`, and `width` correlate most strongly and positively with price.
- `city-mpg` and `highway-mpg` correlate negatively with price.
- Rear-wheel-drive cars are significantly more expensive than front-wheel-drive cars.
- Convertibles and hardtops cost more than hatchbacks and sedans.
- Mercedes-Benz, BMW, Porsche, and Jaguar are the most expensive makes.

## Model Results

| Rank | Model             | MAE     | RMSE    | R²    |
|------|-------------------|---------|---------|-------|
| 1    | Gradient Boosting | 1632.50 | 2518.10 | 0.948 |
| 2    | Random Forest     | 1917.50 | 2986.08 | 0.927 |
| 3    | Ridge Regression  | 1880.35 | 3093.20 | 0.921 |
| 4    | Linear Regression | 2031.49 | 3299.05 | 0.911 |

## Conclusion

**Gradient Boosting** is the best model. It explains about 95% of the variance in car prices, with an average error of about 1,630 per car. Tree-based models outperform the linear ones because they capture non-linear relationships and handle mixed feature types well.

## Challenges and Solutions

| Challenge | Solution |
|-----------|----------|
| Missing values stored as `"?"` | Replaced with `NaN`, then converted to numeric |
| Wrong data types | Used `pd.to_numeric(errors="coerce")` |
| Missing value imputation | Median for numeric, mode for categorical |
| Many categories in `make` | One-hot encoding with `drop_first=True` |
| Small dataset (about 200 rows) | 80/20 split and ensemble models |

## Project Structure

```
PRCP-1017-AutoPricePred/
├── AutoPricePred_final.ipynb
├── data/
│   └── auto_imports.csv
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/auto-price-prediction.git
cd auto-price-prediction

# 2. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the notebook
jupyter notebook AutoPricePred_final.ipynb
```

Make sure the notebook reads the data from a relative path:

```python
df = pd.read_csv("data/auto_imports.csv", header=None, names=column_names)
```

## Future Improvements

- Add cross-validation for a more reliable model comparison.
- Tune hyperparameters with `GridSearchCV` or `RandomizedSearchCV`.
- Log-transform the skewed `price` target.
- Fit imputers on the training data only (inside a pipeline) to avoid data leakage.
- Add feature importance analysis.

## Tech Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook
