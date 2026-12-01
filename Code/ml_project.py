"""Used Car Price Prediction in Pakistan - script version of ML_Project.ipynb
Run from the Code/ folder:  python Python_Files/ml_project.py
"""

# # 🚗 Used Car Price Prediction in Pakistan
# ### Comparative Analysis of Machine Learning Models (Regression)
# 
# **Problem statement:** Predict the asking price (PKR) of a used car from its details.
# 
# **Objectives:** build a full ML workflow, compare 5+ models against a baseline, and find what drives car prices.
# 
# | Item | Value |
# |---|---|
# | Target variable | `price` (PKR) |
# | Input features (11) | brand, year, mileage_km, engine_cc, transmission, fuel, assembled, registration, body_type, color, num_extras |
# | Problem type | **Regression** (predicting a number) |
# 
# **Project questions**
# 1. Can a car's details predict its price?
# 2. Which model performs best (compared with a baseline)?
# 3. Which features matter most for the price?
# 
# **Dataset source:** *(add the original link here — e.g. the Kaggle page you downloaded it from)*
# 
# Run cells one by one with **Shift + Enter**.

# ## 1. Import libraries

import pandas as pd                      # tables of data
import numpy as np                       # maths
import matplotlib.pyplot as plt          # charts
import seaborn as sns                    # prettier charts
import os
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")   # save charts as files instead of opening windows

from sklearn.model_selection import train_test_split, RandomizedSearchCV   # split data / tune models
from sklearn.compose import ColumnTransformer       # apply different steps to different columns
from sklearn.pipeline import Pipeline               # chain steps: preprocess -> model
from sklearn.preprocessing import OneHotEncoder, StandardScaler   # words->numbers, scaling
from sklearn.dummy import DummyRegressor            # baseline model
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance

sns.set_style("whitegrid")

# Charts are saved to Python_Files/figures/ instead of being shown on screen
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
_fig_count = 0
def save_fig():
    global _fig_count
    _fig_count += 1
    plt.savefig(os.path.join(FIG_DIR, f"figure_{_fig_count:02d}.png"), dpi=120, bbox_inches="tight")
    plt.close()
RANDOM_STATE = 42    # makes results repeatable

# ## 2. Load the data and understand it

import os

# Looks for the dataset in the project folder first, then falls back to Google Colab
for path in [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Dataset", "CAR_Prediction_System_DATASET.csv"),
             "../Dataset/CAR_Prediction_System_DATASET.csv",
             "Dataset/CAR_Prediction_System_DATASET.csv",
             "CAR_Prediction_System_DATASET.csv",
             "/content/CAR_Prediction_System_DATASET.csv"]:
    if os.path.exists(path):
        break
df = pd.read_csv(path)
print("Rows:", df.shape[0], "| Columns:", df.shape[1])
print(df.head())

print("Data types:")
print(df.dtypes.value_counts())
print("\nMissing values (real NaN):", df.isnull().sum().sum())
print("Duplicate rows (ignoring S.No):", df.drop(columns="S.No").duplicated().sum())

# **Dataset notes:** each row is one used-car advert. Values are stored as text like `['2018']` and `PKR 27.95 lacs`, and some rows are shifted (e.g. `local` inside the Transmission column). There are no real NaN values, but there are *hidden* missing values (`[]`) and bad rows, so cleaning is needed.

# ## 3. Clean the data
# We convert the text into numbers and remove broken rows.
# - 1 lac = 100,000 PKR, 1 crore = 10,000,000 PKR.

def clean_text(value):
    # "['Petrol']" -> "Petrol"
    return str(value).strip("[]'\" ").strip()

def convert_price(text):
    # "PKR 27.95 lacs" -> 2,795,000
    text = str(text).lower().replace("pkr", "").replace(",", "").strip()
    try:
        number = float(text.split()[0])
    except (ValueError, IndexError):
        return np.nan
    if "crore" in text: return number * 10_000_000
    if "lac" in text:   return number * 100_000
    return number

feature_cols = [f"Feature_{i}" for i in range(1, 17)]    # the 16 'extras' columns (ABS, Sun Roof...)

data = pd.DataFrame()
data["price"]        = df["Price"].apply(convert_price)                      # TARGET
data["brand"]        = df["NAME"].str.split().str[0]
data["year"]         = pd.to_numeric(df["Model"].apply(clean_text), errors="coerce")
data["mileage_km"]   = pd.to_numeric(df["Mileage"].apply(clean_text).str.replace(" km", "").str.replace(",", ""), errors="coerce")
data["engine_cc"]    = pd.to_numeric(df["Engine Capacity"].apply(clean_text).str.replace(" cc", ""), errors="coerce")
data["transmission"] = df["Transmission"].apply(clean_text)
data["fuel"]         = df["Engine Type"].apply(clean_text)
data["assembled"]    = df["Assembled"].apply(clean_text).str.title()
data["registration"] = df["Registration"].apply(clean_text)
data["body_type"]    = df["Body type"].apply(clean_text).replace("", "Unknown")      # empty -> "Unknown"
data["color"]        = df["Color"].apply(clean_text).replace("", "Unknown")
# Feature engineering: count how many extras (ABS, radio, sunroof...) the car has
data["num_extras"]   = df[feature_cols].apply(
    lambda row: sum(clean_text(v) not in ("", "local") for v in row), axis=1)

print("Rows before cleaning:", len(data))

# --- Remove bad rows ---
data = data.dropna()                                                  # rows with unreadable numbers
data = data[data["year"].between(1990, 2022)]                         # realistic years
data = data[data["transmission"].isin(["Automatic", "Manual"])]       # drops shifted rows
data = data[data["fuel"].isin(["Petrol", "Diesel", "Hybrid", "Electric"])]
data = data[data["assembled"].isin(["Local", "Imported"])]
data = data[data["body_type"] != "local"]                             # shifted-row garbage
data = data[data["color"] != "local"]
data = data[data["registration"] != "local"]

# --- Outliers: remove impossible values ---
data = data[data["mileage_km"] < 500_000]
data = data[data["engine_cc"].between(600, 6000)]
data = data[data["price"].between(300_000, 100_000_000)]

# --- Duplicates ---
before = len(data)
data = data.drop_duplicates()
print("Duplicates removed:", before - len(data))

# --- Keep common categories only (enough examples to learn from) ---
brands = data["brand"].value_counts(); data = data[data["brand"].isin(brands[brands >= 100].index)]
cities = data["registration"].value_counts(); data = data[data["registration"].isin(cities[cities >= 100].index)]
colors = data["color"].value_counts(); data = data[data["color"].isin(colors[colors >= 100].index)]
bodies = data["body_type"].value_counts(); data = data[data["body_type"].isin(bodies[bodies >= 100].index)]

data = data.reset_index(drop=True)
print("Final rows:", len(data), "| Input features:", data.shape[1] - 1)
print(data.head())

# **Why each step?** Unreadable rows can't be used by a model. Duplicates would let the same car appear in both train and test (unfair exam). Rare categories (<100 cars) give too little to learn from.

# ## 4. Exploratory Data Analysis (EDA)

print(data.describe().round(1))      # basic statistics
print("\nMissing values:", data.isnull().sum().sum())

# Target distribution: price (raw) and log(price)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(data["price"] / 1e6, bins=60, color="steelblue")
ax[0].set_title("Price distribution"); ax[0].set_xlabel("Price (million PKR)")
ax[1].hist(np.log10(data["price"]), bins=60, color="darkorange")
ax[1].set_title("log10(Price) distribution"); ax[1].set_xlabel("log10(PKR)")
save_fig()

# Distribution of numeric features
data[["year", "mileage_km", "engine_cc", "num_extras"]].hist(bins=40, figsize=(12, 7), color="seagreen")
plt.suptitle("Numeric feature distributions"); save_fig()

# > ✍️ **Your interpretation (write in your own words):** Which years are most common? Are there skewed features?

# Categorical features: bar charts
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
data["brand"].value_counts().plot(kind="bar", ax=ax[0, 0], title="Cars per brand")
data["body_type"].value_counts().plot(kind="bar", ax=ax[0, 1], title="Body type")
data["registration"].value_counts().plot(kind="bar", ax=ax[1, 0], title="Registration city")
data["transmission"].value_counts().plot(kind="bar", ax=ax[1, 1], title="Transmission")
plt.tight_layout(); save_fig()

# Box plots: price vs category (outlier detection)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=data, x="transmission", y=data["price"] / 1e6, ax=ax[0]); ax[0].set_ylim(0, 40)
ax[0].set_title("Price by transmission"); ax[0].set_ylabel("Price (million PKR)")
sns.boxplot(data=data, x="assembled", y=data["price"] / 1e6, ax=ax[1]); ax[1].set_ylim(0, 40)
ax[1].set_title("Price by local/imported"); ax[1].set_ylabel("Price (million PKR)")
save_fig()

# Correlation heatmap (numeric columns)
plt.figure(figsize=(10, 5))
sns.heatmap(data[["price", "year", "mileage_km", "engine_cc", "num_extras"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation heatmap"); save_fig()

# Feature vs target relationships
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for a, col in zip(ax, ["year", "mileage_km", "engine_cc"]):
    a.scatter(data[col], data["price"] / 1e6, alpha=0.15, s=8)
    a.set_xlabel(col); a.set_ylabel("Price (million PKR)"); a.set_ylim(0, 40)
    a.set_title(f"{col} vs price")
save_fig()

# ## 5. Train-Test split (70% / 30%)
# The course requires 70/30. The test set is hidden until the final exam, so the model can't "cheat".

X = data.drop("price", axis=1)     # inputs
y = data["price"]                  # target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE)
print("Training rows:", len(X_train), "| Test rows:", len(X_test))

# ## 6. Preprocessing (without data leakage)
# - **Numbers** → `StandardScaler` (puts year, mileage, cc on the same scale).
# - **Words** → `OneHotEncoder` (a 0/1 column per category).
# 
# These live inside a **Pipeline**, so the scaler learns its mean/spread from the **training data only** and then just applies them to the test data. That prevents leakage.

num_cols = ["year", "mileage_km", "engine_cc", "num_extras"]
cat_cols = ["brand", "transmission", "fuel", "assembled", "registration", "body_type", "color"]

preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

# ## 7. Models
# | Model | Why it's included |
# |---|---|
# | Baseline (mean) | simplest reference: always guesses the average price |
# | Linear Regression | simple straight-line model |
# | Ridge Regression | linear model with a penalty that avoids overfitting |
# | Decision Tree | yes/no questions, easy to understand |
# | Random Forest | many trees averaged, usually strong |
# | Gradient Boosting | trees that fix each other's mistakes |

models = {
    "Baseline (Mean)":    DummyRegressor(strategy="mean"),
    "Linear Regression":  LinearRegression(),
    "Ridge Regression":   Ridge(alpha=1.0),
    "Decision Tree":      DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
    "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting":  GradientBoostingRegressor(random_state=RANDOM_STATE),
}

# Optional 7th model: XGBoost (Colab has it installed)
try:
    from xgboost import XGBRegressor
    models["XGBoost"] = XGBRegressor(n_estimators=300, learning_rate=0.1, random_state=RANDOM_STATE)
except ImportError:
    print("XGBoost not installed - skipping it.")

def evaluate(name, pipe):
    pred = pipe.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    return {"Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_test, pred),
            "MAPE %": mean_absolute_percentage_error(y_test, pred) * 100}

results, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)               # learn from training data ONLY
    fitted[name] = pipe
    results.append(evaluate(name, pipe))
    print("done:", name)

# ## 8. Hyperparameter tuning (Random Forest)
# Hyperparameters are model settings we choose (e.g. how many trees). `RandomizedSearchCV` tries random combinations and scores each with **3-fold cross-validation** on the training data.

param_grid = {
    "model__n_estimators": [100, 200, 300],     # number of trees
    "model__max_depth": [10, 20, None],         # how deep each tree can grow
    "model__min_samples_leaf": [1, 2, 4],       # minimum cars in a leaf (bigger = simpler)
}
rf_pipe = Pipeline([("prep", preprocess),
                    ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))])
search = RandomizedSearchCV(rf_pipe, param_grid, n_iter=8, cv=3,
                            scoring="neg_mean_absolute_error", random_state=RANDOM_STATE)
search.fit(X_train, y_train)

print("Best settings:", search.best_params_)
tuned = search.best_estimator_
fitted["Random Forest (Tuned)"] = tuned
results.append(evaluate("Random Forest (Tuned)", tuned))

# ## 9. Results: model comparison

results_df = pd.DataFrame(results).set_index("Model").round(2).sort_values("MAE")
print(results_df.to_string())

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
results_df["MAE"].sort_values().plot(kind="barh", ax=ax[0], color="steelblue", title="MAE (lower is better)")
results_df["R2"].sort_values().plot(kind="barh", ax=ax[1], color="seagreen", title="R2 (higher is better)")
plt.tight_layout(); save_fig()

# Predicted vs actual + error analysis for the best model
best_name = results_df.index[0]
best = fitted[best_name]
pred = best.predict(X_test)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].scatter(y_test / 1e6, pred / 1e6, alpha=0.25, s=10)
ax[0].plot([0, 30], [0, 30], color="red"); ax[0].set_xlim(0, 30); ax[0].set_ylim(0, 30)
ax[0].set_xlabel("Actual price (million PKR)"); ax[0].set_ylabel("Predicted (million PKR)")
ax[0].set_title(f"{best_name}: predicted vs actual")

errors = (y_test - pred) / 1e6
ax[1].hist(errors, bins=80, range=(-5, 5), color="darkorange")
ax[1].set_title("Prediction errors (actual - predicted)"); ax[1].set_xlabel("Error (million PKR)")
save_fig()
print("Best model:", best_name)

# ## 10. Feature importance (permutation importance)
# We shuffle one feature at a time on the test set. If the score drops a lot, that feature matters a lot.

imp = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE,
                             scoring="neg_mean_absolute_error", n_jobs=-1)
imp_series = pd.Series(imp.importances_mean, index=X_test.columns).sort_values()
imp_series.plot(kind="barh", figsize=(7, 5), color="purple", title="Feature importance (increase in MAE when shuffled)")
plt.xlabel("Increase in error (PKR)"); save_fig()
print(imp_series.sort_values(ascending=False).round(0))
