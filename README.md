# Used Car Price Prediction using Random Forest Regressor

Estimating a fair selling price for used cars in India from their specifications and usage, using 15,244 CarDekho listings.

## Results (3,049 unseen cars)

| Model | R² | MAE (₹) | RMSE (₹) | MAPE |
|---|---|---|---|---|
| Linear regression | 0.744 | 129,916 | 394,215 | 15.7% |
| Random forest (default) | 0.933 | 94,002 | 202,411 | 12.6% |
| **Random forest (tuned)** | **0.936** | **92,129** | **197,382** | **12.4%** |

- **Main price drivers:** engine power, car model and vehicle age
- Seller type, fuel type and seats add almost nothing once those are known
- Percentage error is highest for cars under ₹3 lakh

![Actual vs predicted](images/actual_vs_predicted.png)
![Feature importance](images/feature_importance.png)

## Workflow

1. **Cleaning** – 167 duplicate listings removed, impossible seat counts fixed, units parsed
2. **EDA** – price against age, power, brand, fuel and transmission
3. **Train/test split** – 80/20
4. **Feature engineering** – target encoding for brand and model, one-hot encoding, usage and power ratios, log target
5. **Training** – linear regression and default forest as baselines
6. **Tuning** – randomised search with cross-validation, then number of trees
7. **Evaluation** – R², MAE, RMSE, MAPE and error by price band
8. **Inference** – `predict_price()` accepts raw values such as `"1197 CC"`

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/used_car_price_random_forest.ipynb
```

**Tech stack:** Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn
