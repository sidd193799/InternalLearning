"""
Linear Regression - a simple, beginner-friendly walkthrough.

Goal: predict house PRICE from 5 numeric features.
Run:  python linear_regression_simple.py USA_Housing.csv
      (with no file given, it makes fake demo data so you can still try it)
"""
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save plots to files; no window needed
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# STEP 1: Load the data -------------------------------------------------
def load_data(path=None):
    if path:
        return pd.read_csv(path)
    # Demo data: price = 20*income + 150000*house_age + noise
    rng = np.random.default_rng(42)
    n = 1000
    df = pd.DataFrame({
        "Avg. Area Income": rng.normal(68000, 10000, n),
        "Avg. Area House Age": rng.normal(6, 1, n),
    })
    df["Price"] = (20 * df["Avg. Area Income"]
                   + 150000 * df["Avg. Area House Age"]
                   + rng.normal(0, 100000, n))
    return df


df = load_data(sys.argv[1] if len(sys.argv) > 1 else None)
print(df.describe())  # quick look: count, mean, min, max of every column

# STEP 2: Choose inputs (X) and the answer we want to predict (y) --------
X = df.drop(columns=["Price", "Address"], errors="ignore")  # features
y = df["Price"]                                             # target

# STEP 3: Split into training data (to learn) and test data (to check) ---
# 33% is held back; random_state makes the split repeatable.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42)

# STEP 4: Train the model -------------------------------------------------
# The model finds the line  y = intercept + c1*x1 + c2*x2 + ...
model = LinearRegression()
model.fit(X_train, y_train)

print("\nIntercept:", round(model.intercept_, 2))
# Each coefficient = change in price when that feature rises by 1,
# with the other features held constant.
print(pd.Series(model.coef_, index=X.columns, name="Coefficient"))

# STEP 5: Predict on data the model has never seen ------------------------
predictions = model.predict(X_test)

# STEP 6: Measure how wrong we are ----------------------------------------
mae = mean_absolute_error(y_test, predictions)          # average miss
rmse = np.sqrt(mean_squared_error(y_test, predictions))  # punishes big misses
r2 = r2_score(y_test, predictions)                       # 1.0 = perfect
print(f"\nMAE : {mae:,.0f}\nRMSE: {rmse:,.0f}\nR2  : {r2:.3f}")

# STEP 7: Plot the results ------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
# Points near the diagonal = good predictions
ax[0].scatter(y_test, predictions, alpha=0.4)
ax[0].set(xlabel="Actual", ylabel="Predicted", title="Actual vs Predicted")
# Residual = actual - predicted. A bell shape centred on 0 is a good sign.
ax[1].hist(y_test - predictions, bins=40)
ax[1].set(xlabel="Residual", title="Residuals")
fig.tight_layout()
fig.savefig("results.png")
print("Saved results.png")
