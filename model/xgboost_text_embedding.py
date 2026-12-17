import os
 
# --- MUST be set before anything else is imported ---
os.environ["SYMPY_GROUND_TYPES"] = "python"   # stops sympy importing the broken gmpy2
os.environ["MPMATH_NOGMPY"] = "1"             # same for mpmath
 
import gc
import json
import joblib
import numpy as np
import pandas as pd
 
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
 
from xgboost import XGBRegressor
 
 
if __name__ == "__main__":
 
    # 1. Paths
    BASE_PATH = r"E:\El-Wattaneya\Documents\TikTok AI Project\12_ml_dataset\model_preparation"
    ML_FOLDER = os.path.dirname(BASE_PATH)
    ML_DATASET = os.path.join(ML_FOLDER, "tiktok_ml_dataset.parquet")
    EMB_PATH = os.path.join(ML_FOLDER, "text_embeddings")
 
    N_COMPONENTS = 64
    N_THREADS = max(1, (os.cpu_count() or 2) - 1)   # leave one core free for Windows
 
    # 2. Load training and testing data
    X_train = pd.read_parquet(os.path.join(BASE_PATH, "X_train_raw.parquet")).reset_index(drop=True)
    X_test = pd.read_parquet(os.path.join(BASE_PATH, "X_test_raw.parquet")).reset_index(drop=True)
 
    y_train = pd.read_csv(os.path.join(BASE_PATH, "y_train.csv"))["y_train_log"]
    y_test = pd.read_csv(os.path.join(BASE_PATH, "y_test.csv"))["y_test_log"]
 
    preprocessor = joblib.load(os.path.join(BASE_PATH, "preprocessor.joblib"))
    original_columns = X_train.columns.tolist()
 
    # 3. Load embeddings and match them to the train / test rows
    mixed = np.load(os.path.join(EMB_PATH, "mixed_embeddings.npy"))
    emb_ids = pd.read_csv(os.path.join(EMB_PATH, "video_ids.csv"))["video_id"].astype(str)
    ml_ids = pd.read_parquet(ML_DATASET, columns=["video_id"])["video_id"].astype(str)
 
    assert len(mixed) == len(ml_ids), "Embedding rows != ML dataset rows"
    assert (emb_ids.values == ml_ids.values).all(), "video_id order does NOT match!"
 
    split = pd.read_csv(os.path.join(BASE_PATH, "split_information.csv"))
    train_idx = split.loc[split["split"] == "train", "row_index"].to_numpy()
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
 
    assert len(train_idx) == len(X_train) and len(test_idx) == len(X_test)
 
    # 4. PCA: fitted on TRAIN rows only
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    emb_train = pca.fit_transform(mixed[train_idx]).astype(np.float32)
    emb_test = pca.transform(mixed[test_idx]).astype(np.float32)
    print(f"PCA keeps {pca.explained_variance_ratio_.sum():.1%} of the embedding variance")
 
    del mixed          # free RAM, no longer needed
    gc.collect()
 
    emb_columns = [f"text_pc_{i}" for i in range(N_COMPONENTS)]
    X_train = pd.concat([X_train, pd.DataFrame(emb_train, columns=emb_columns)], axis=1)
    X_test = pd.concat([X_test, pd.DataFrame(emb_test, columns=emb_columns)], axis=1)
 
    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)
 
    # 5. Pipeline
    features = ColumnTransformer([
        ("tabular", clone(preprocessor), original_columns),
        ("text", "passthrough", emb_columns)
    ])
 
    pipeline = Pipeline([
        ("features", features),
        ("model", XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=42,
            n_jobs=N_THREADS          # parallelism happens INSIDE xgboost
        ))
    ])
 
    # 6. Grid Search
    param_grid = {
        "model__n_estimators": [300, 500],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.03, 0.1],
        "model__subsample": [0.8],
        "model__colsample_bytree": [0.8]
    }
 
    scoring = {
        "R2": "r2",
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error"
    }
 
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit="R2",
        cv=5,
        n_jobs=1,                 # NO worker processes -> no crash, no memory blow-up
        verbose=2,
        return_train_score=True
    )
 
    print(f"\nStarting 5-Fold Grid Search (XGBoost threads: {N_THREADS})...")
    grid_search.fit(X_train, y_train)
 
    # 7. Best model
    best_model = grid_search.best_estimator_
 
    print("\nBest Parameters:")
    for parameter, value in grid_search.best_params_.items():
        print(f"{parameter}: {value}")
    print("\nBest 5-Fold Cross-Validation R2:", round(grid_search.best_score_, 4))
 
    # 8. Evaluate
    def evaluate_model(y_true, y_pred):
        return {
            "R2": r2_score(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mean_squared_error(y_true, y_pred)
        }
 
    train_results = evaluate_model(y_train, best_model.predict(X_train))
    test_results = evaluate_model(y_test, best_model.predict(X_test))
 
    for name, res in [("TRAIN", train_results), ("TEST", test_results)]:
        print(f"\n========== {name} RESULTS - LOG SCALE ==========")
        for metric, value in res.items():
            print(f"{metric}: {value:.4f}")
 
    # 9. Compare with baseline
    baseline_file = os.path.join(BASE_PATH, "xgboost_train_test_results_5fold.csv")
    if os.path.exists(baseline_file):
        base = pd.read_csv(baseline_file).set_index("Dataset")
        print("\n========== TEST R2: WITHOUT vs WITH TEXT EMBEDDINGS ==========")
        print(f"Baseline XGBoost : {base.loc['Test', 'R2']:.4f}")
        print(f"With embeddings  : {test_results['R2']:.4f}")
 
    # 10. Save
    pd.DataFrame([
        {"Dataset": "Train", **train_results},
        {"Dataset": "Test", **test_results}
    ]).to_csv(os.path.join(BASE_PATH, "xgboost_text_train_test_results_5fold.csv"), index=False)
 
    joblib.dump(best_model, os.path.join(BASE_PATH, "xgboost_text_best_model.joblib"))
    joblib.dump(pca, os.path.join(BASE_PATH, "xgboost_text_pca.joblib"))
 
    with open(os.path.join(BASE_PATH, "xgboost_text_best_parameters_5fold.json"), "w") as f:
        json.dump(grid_search.best_params_, f, indent=4)
 
    pd.DataFrame(grid_search.cv_results_).to_csv(
        os.path.join(BASE_PATH, "xgboost_text_gridsearch_5fold_results.csv"), index=False)
 
    print("\nAll results have been saved successfully!")