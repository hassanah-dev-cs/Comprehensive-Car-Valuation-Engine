# Comprehensive Used Car Market Valuation Engine

Predicting the asking price (PKR) of a used car in Pakistan from its listing details, using a full machine-learning regression workflow and a comparison of seven models against a baseline.

**Team:** Hassan Ahmad (70148554), Muhammad Ali Moeed (70147517)
**Instructor:** Sir Mudassir Bajwa
**University:** The University of Lahore

## Project Overview

Used-car prices in Pakistan vary widely with brand, age, engine size and condition. This project cleans a real marketplace dataset, explores it, trains several regression models, and measures how well each can estimate a car's price.

**Questions answered**
1. Can a car's details predict its price?
2. Which model performs best compared with a baseline?
3. Which features matter most for the price?

## Folder Structure

```
GroupXX_ML_Project/
├── Code/
│   ├── ML_Project.ipynb          # full notebook: cleaning, EDA, models, results
│   ├── requirements.txt          # Python dependencies
│   └── Python_Files/
│       └── ml_project.py         # same workflow as a runnable script
├── Report/
│   └── ML_Project_Report.pdf     # project report
├── Presentation/
│   └── ML_Project_Presentation.pptx
├── Dataset/
│   ├── Dataset_Information.txt   # description of the dataset
│   └── CAR_Prediction_System_DATASET.csv
├── README.md
└── Links.txt                     # Kaggle dataset + GitHub links
```

## Dataset

- **Source:** [Kaggle - Dataset of Cars Detail from Pakistan](https://www.kaggle.com/datasets/qayraiseali/dataset-of-cars-detail-from-pakistan)
- **Size:** 19,473 raw listings, 29 columns. After cleaning: 13,094 rows with 11 input features.
- Full description: `Dataset/Dataset_Information.txt`

## Workflow

1. **Cleaning**: convert text to numbers (1 lac = 100,000 PKR, 1 crore = 10,000,000 PKR), drop shifted/broken rows, remove outliers, remove 2,347 duplicates, keep only categories with at least 100 listings.
2. **Feature engineering**: `brand` from the car name; `num_extras` counts extras (ABS, sunroof, navigation, etc.).
3. **EDA**: distributions, category counts, box plots, correlation heatmap, feature-vs-price plots.
4. **Split**: 70% train / 30% test (9,165 / 3,929 rows), `random_state=42`.
5. **Preprocessing**: `StandardScaler` + `OneHotEncoder` inside a scikit-learn `Pipeline` (no data leakage).
6. **Modelling**: baseline plus six models; Random Forest tuned with `RandomizedSearchCV` (3-fold CV).
7. **Evaluation**: MAE, RMSE, R², MAPE, predicted-vs-actual and error plots.
8. **Interpretation**: permutation importance on the test set.

**Input features (11):** `brand`, `year`, `mileage_km`, `engine_cc`, `transmission`, `fuel`, `assembled`, `registration`, `body_type`, `color`, `num_extras`
**Target:** `price` (PKR)

## Results

| Model | MAE (PKR) | RMSE (PKR) | R² | MAPE % |
|---|---:|---:|---:|---:|
| **Random Forest (Tuned)** | **344,620** | 1,661,026 | 0.88 | **9.8** |
| Random Forest | 344,816 | 1,633,002 | 0.89 | 9.8 |
| XGBoost | 369,281 | 1,667,108 | 0.88 | 10.3 |
| Decision Tree | 401,451 | 1,636,441 | 0.89 | 11.9 |
| Gradient Boosting | 494,018 | 1,836,318 | 0.86 | 14.0 |
| Ridge Regression | 1,217,371 | 2,921,237 | 0.63 | 51.5 |
| Linear Regression | 1,217,726 | 2,920,839 | 0.63 | 51.5 |
| Baseline (Mean) | 2,347,620 | 4,831,374 | 0.00 | 115.7 |

**Best model:** Random Forest (tuned: 300 trees, max depth 20, min samples per leaf 1), with an average error of about PKR 345k (~9.8%). Re-running with newer library versions can change the last digits slightly.

**Feature importance:** engine capacity and model year matter most, followed by brand, local vs imported, number of extras and body type.

## How to Run

1. Install dependencies:
   ```bash
   cd Code
   pip install -r requirements.txt
   ```
2. **Notebook:** open `Code/ML_Project.ipynb` and run all cells. It finds the dataset in `Dataset/` automatically (and also works on Google Colab if the CSV is uploaded to `/content/`).
3. **Script:** `python Python_Files/ml_project.py` (charts are saved to `Python_Files/figures/`).

## Tech Stack

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost

## Limitations

- Prices are asking prices from listings, not final sale prices.
- Data is from May 2022, so predictions drift as the market changes.
- Rare brands, cities, colours and body types (under 100 listings) were removed.

## Links

See `Links.txt`.
# Comprehensive-Car-Valuation-Engine
