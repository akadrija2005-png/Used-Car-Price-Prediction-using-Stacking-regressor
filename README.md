# 🚗 Used Car Price Prediction using a Stacking Regressor

**BY** Adrija Kundu , 5th Semester, Computer Science and Engineering 

## Problem Statement
The Indian used car market is fragmented, and sellers lack a common pricing benchmark. This project predicts `selling_price` (₹) from a car's brand, model, age, usage and specifications. It is a supervised regression problem.

## Approach
- **Level 0:** Random Forest (bagging), Gradient Boosting and XGBoost (boosting)
- **Level 1:** RidgeCV meta-regressor trained on out-of-fold predictions
- **Preprocessing:** duplicate removal, cross-fitted target encoding (brand, model), one-hot encoding, scaling, log-transformed target
- Everything is wrapped in one reusable pipeline

## Dataset
`cardekho_imputated.csv`: 15,411 rows (15,244 after cleaning). Features: brand, model, seller_type, fuel_type, transmission_type, vehicle_age, km_driven, mileage, engine, max_power, seats. Target: selling_price.

## Results (test set, 20%)
| Model | R² | MAE (₹) | RMSE (₹) |
|---|---|---|---|
| Random Forest | 0.937 | 91,453 | 196,101 |
| Gradient Boosting | 0.920 | 96,545 | 220,002 |
| XGBoost | 0.921 | 94,449 | 218,698 |
| **Stacking** | **0.934** | **91,817** | **200,823** |

Stacking beats both boosting models and is practically tied with Random Forest. Median error is 9.3%, and 83% of predictions are within 20% of the listed price.

## Improvements over the reference notebook
1. Removed 167 duplicate rows and fixed 0-seat entries.
2. Replaced plain mean encoding with cross-fitted `TargetEncoder` to avoid target leakage.
3. Tested a log target and selected it on a validation split.
4. Added depreciation, brand, error-segment and permutation importance analysis.
5. Single pipeline for training and inference.

These changes alter the data split and features, so scores are not directly comparable with the reference notebook.

## Key Insights
- Max power, vehicle age and car model are the strongest price drivers.
- Median price is about 59% lower at 10 years than at 2 years.
- Very cheap cars have the highest percentage error, and luxury cars the highest rupee error.

## Project Files
| File | Purpose |
|---|---|
| `Used_Car_Price_Prediction_Stacking.ipynb` | Full notebook with graphs and interpretations |
| `car_price_prediction.py` | Same code as a script |
| `cardekho_imputated.csv` | Dataset |

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook Used_Car_Price_Prediction_Stacking.ipynb
```
Keep the CSV in the same folder, then choose **Run All**. Running it saves `car_price_model.pkl`. On Google Colab, upload the CSV first.

## Tech Stack
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn (1.3 or later), XGBoost, joblib, Jupyter

## Limitations
Listed prices are not final sale prices, and the data has no condition, accident history or city information.
