
# ==========================================
# TIKTOK AI PROJECT
# FINAL MLP vs XGBOOST VERIFICATION
# ==========================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

BASE_PATH = r"E:\El-Wattaneya\Documents\TikTok AI Project\12_ml_dataset\model_preparation"


# ==========================================
# 1. LOAD DATASETS
# ==========================================

X_train = pd.read_parquet(
    os.path.join(BASE_PATH, "X_train_raw.parquet")
)

X_test = pd.read_parquet(
    os.path.join(BASE_PATH, "X_test_raw.parquet")
)

y_train = pd.read_csv(
    os.path.join(BASE_PATH, "y_train.csv")
)["y_train_log"].to_numpy()

y_test = pd.read_csv(
    os.path.join(BASE_PATH, "y_test.csv")
)["y_test_log"].to_numpy()


print("\n========== DATASET VERIFICATION ==========")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

assert np.isfinite(y_train).all()
assert np.isfinite(y_test).all()

print("\nDataset dimensions and target values are valid!")


# ==========================================
# 2. LOAD SAVED PREPROCESSORS AND MODELS
# ==========================================

mlp_preprocessor = joblib.load(
    os.path.join(BASE_PATH, "mlp_preprocessor.joblib")
)

xgb_pipeline = joblib.load(
    os.path.join(
        BASE_PATH,
        "xgboost_gridsearch_5fold_best_model.joblib"
    )
)

xgb_preprocessor = xgb_pipeline.named_steps["preprocessor"]

print("\n========== MLP PREPROCESSOR ==========")
print(mlp_preprocessor)

print("\n========== XGBOOST PREPROCESSOR ==========")
print(xgb_preprocessor)


# ==========================================
# 3. CHECK PREPROCESSING OUTPUT
# ==========================================

X_mlp_test = mlp_preprocessor.transform(X_test)

X_xgb_test = xgb_preprocessor.transform(X_test)

print("\n========== PREPROCESSING OUTPUT ==========")

print("MLP test shape:", X_mlp_test.shape)
print("XGBoost test shape:", X_xgb_test.shape)

print(
    "MLP contains non-finite values:",
    not np.isfinite(X_mlp_test).all()
)

print(
    "XGBoost contains non-finite values:",
    not np.isfinite(X_xgb_test).all()
)


# ==========================================
# 4. LOAD SAVED MLP MODEL
# ==========================================

from tensorflow.keras.models import load_model

mlp_model = load_model(
    os.path.join(BASE_PATH, "mlp_best_model.keras")
)

print("\nBoth saved models loaded successfully!")


# ==========================================
# 5. EVALUATE BOTH MODELS ON SAME TEST SET
# ==========================================

# MLP predictions
mlp_predictions = mlp_model.predict(
    X_mlp_test.astype(np.float32),
    verbose=0
).flatten()

# XGBoost predictions
xgb_predictions = xgb_pipeline.predict(X_test)


def evaluate(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred)
    }


mlp_results = evaluate(y_test, mlp_predictions)

xgb_results = evaluate(y_test, xgb_predictions)


# ==========================================
# 6. FINAL COMPARISON
# ==========================================

comparison = pd.DataFrame([
    {"Model": "MLP", **mlp_results},
    {"Model": "XGBoost", **xgb_results}
])

print("\n========== FINAL TEST COMPARISON ==========")

print(comparison.to_string(index=False))


# ==========================================
# 7. SAVE COMPARISON
# ==========================================

comparison.to_csv(
    os.path.join(
        BASE_PATH,
        "final_mlp_xgboost_comparison.csv"
    ),
    index=False
)

print("\nFinal comparison saved successfully!")

print("\nVERIFICATION COMPLETED!")


