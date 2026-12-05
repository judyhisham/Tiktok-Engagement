
# ==========================================
# XGBoost Grid Search - 5 Fold Cross Validation
# ==========================================

import os
import json
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor


# 1. Set project path
BASE_PATH = r"E:\El-Wattaneya\Documents\TikTok AI Project\12_ml_dataset\model_preparation"

# 2. Load training and testing data
X_train = pd.read_parquet(os.path.join(BASE_PATH, "X_train_raw.parquet"))
X_test = pd.read_parquet(os.path.join(BASE_PATH, "X_test_raw.parquet"))

y_train_df = pd.read_csv(os.path.join(BASE_PATH, "y_train.csv"))
y_test_df = pd.read_csv(os.path.join(BASE_PATH, "y_test.csv"))

# Target is already transformed using log1p
y_train = y_train_df["y_train_log"]
y_test = y_test_df["y_test_log"]

# 3. Load preprocessing pipeline
preprocessor = joblib.load(
    os.path.join(BASE_PATH, "preprocessor.joblib")
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target range:", y_train.min(), "to", y_train.max())
print("Testing target range:", y_test.min(), "to", y_test.max())


# 4. Create XGBoost model
xgb_model = XGBRegressor(
    objective="reg:squarederror",
    random_state=42,
    n_jobs=1
)

# 5. Create Pipeline
pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", xgb_model)
])


# 6. Define Grid Search parameters
param_grid = {
    "model__n_estimators": [300, 500],
    "model__max_depth": [3, 5],
    "model__learning_rate": [0.03, 0.1],
    "model__subsample": [0.8],
    "model__colsample_bytree": [0.8]
}

# 8 combinations:
# 2 x 2 x 2 x 1 x 1 = 8


# 7. Define evaluation metrics
scoring = {
    "R2": "r2",
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error"
}


# 8. Grid Search with 5-Fold CV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring=scoring,
    refit="R2",
    cv=5,
    n_jobs=-1,
    verbose=2,
    return_train_score=True
)

print("\nStarting 5-Fold Grid Search...")

grid_search.fit(X_train, y_train)


# 9. Get best model and parameters
best_model = grid_search.best_estimator_

print("\nBest Parameters:")
for parameter, value in grid_search.best_params_.items():
    print(f"{parameter}: {value}")

print("\nBest 5-Fold Cross-Validation R2:")
print(round(grid_search.best_score_, 4))


# 10. Evaluate on training and testing data
train_predictions = best_model.predict(X_train)
test_predictions = best_model.predict(X_test)


def evaluate_model(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred)
    }


train_results = evaluate_model(y_train, train_predictions)
test_results = evaluate_model(y_test, test_predictions)


# 11. Print results
print("\n========== TRAIN RESULTS - LOG SCALE ==========")

for metric, value in train_results.items():
    print(f"{metric}: {value:.4f}")


print("\n========== TEST RESULTS - LOG SCALE ==========")

for metric, value in test_results.items():
    print(f"{metric}: {value:.4f}")


# 12. Save train and test results
results_df = pd.DataFrame([
    {"Dataset": "Train", **train_results},
    {"Dataset": "Test", **test_results}
])

results_df.to_csv(
    os.path.join(BASE_PATH, "xgboost_train_test_results_5fold.csv"),
    index=False
)


# 13. Save best model
joblib.dump(
    best_model,
    os.path.join(BASE_PATH, "xgboost_gridsearch_5fold_best_model.joblib")
)


# 14. Save best parameters
with open(
    os.path.join(BASE_PATH, "xgboost_best_parameters_5fold.json"),
    "w"
) as file:
    json.dump(grid_search.best_params_, file, indent=4)


# 15. Save all Grid Search results
cv_results = pd.DataFrame(grid_search.cv_results_)

cv_results.to_csv(
    os.path.join(BASE_PATH, "xgboost_gridsearch_5fold_results.csv"),
    index=False
)


print("\nAll results have been saved successfully!")
