# XGBoost: WITHOUT vs WITH TEXT EMBEDDINGS (5-fold CV)
import os, json, joblib
os.environ["SYMPY_GROUND_TYPES"] = "python"; os.environ["MPMATH_NOGMPY"] = "1"
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import IncrementalPCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# ---- Settings ----
BASE = os.environ.get("BASE_PATH", r"E:\El-Wattaneya\Documents\TikTok AI Project\12_ml_dataset\model_preparation")
ML = os.path.dirname(BASE)
P = lambda f: os.path.join(BASE, f)
PC_SWEEP, ALPHAS, TRIAL = [8, 16, 32], [1, 10, 100, 1000, 10000], 3   # TRIAL 3 = "Trial 4"
KF = KFold(5, shuffle=True, random_state=42)
GRID = {"model__n_estimators": [500, 1000], "model__max_depth": [5, 7],
        "model__learning_rate": [0.05, 0.1], "model__subsample": [0.8], "model__colsample_bytree": [0.8]}
SCORING = {"R2": "r2", "MAE": "neg_mean_absolute_error", "MSE": "neg_mean_squared_error"}

# ---- Helpers ----
def make_pipe(text_cols):
    xgb = XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=42,
                       n_jobs=max(1, os.cpu_count() - 1))
    feats = ColumnTransformer([("tabular", clone(prep), cols), ("text", "passthrough", text_cols)])
    return Pipeline([("features", feats), ("model", xgb)])

def plot(train_mae, val_mae, fname, title, labels=None):
    x, gap = np.arange(len(train_mae)), np.array(val_mae) - np.array(train_mae)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8))
    a1.plot(x, train_mae, "o-", label="Train MAE"); a1.plot(x, val_mae, "o-", label="Validation MAE")
    a1.set_title(title); a1.set_ylabel("MAE (log scale)"); a1.legend()
    a2.plot(x, gap, "o-", color="purple"); a2.axhline(0, color="gray")
    a2.set_title("Overfitting gap (Validation MAE - Train MAE)"); a2.set_ylabel("MAE gap")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        if labels: a.set_xticks(x, labels, rotation=20)
    fig.tight_layout(); fig.savefig(P(fname), dpi=200); plt.close(fig)

def grid_search(pipe, X, prefix):
    """Run every trial, but use Trial 4 instead of the best-R2 trial."""
    gs = GridSearchCV(pipe, GRID, scoring=SCORING, refit=False, cv=KF, n_jobs=1,
                      verbose=2, return_train_score=True).fit(X, ytr)
    res = pd.DataFrame(gs.cv_results_)
    res.to_csv(P(f"{prefix}_gridsearch_5fold_results.csv"), index=False)
    plot(-res["mean_train_MAE"], -res["mean_test_MAE"], f"{prefix}_overfitting.png", "XGBoost: Train vs Validation MAE")
    params = gs.cv_results_["params"][TRIAL]
    print(f"Selected Trial {TRIAL + 1}: {params} | CV R2 {res.loc[TRIAL, 'mean_test_R2']:.4f}")
    return clone(pipe).set_params(**params).fit(X, ytr), params, res.loc[TRIAL, "mean_test_R2"]

def report(name, prefix, model, cv, Xa, Xb):
    out = {}
    for s, X, y in [("Train", Xa, ytr), ("Test", Xb, yte)]:
        p = model.predict(X)
        out[s] = {"R2": r2_score(y, p), "MAE": mean_absolute_error(y, p), "MSE": mean_squared_error(y, p)}
    print(f"{name}: CV R2 {cv:.4f} | Train R2 {out['Train']['R2']:.4f} | Test R2 {out['Test']['R2']:.4f} | Test MAE {out['Test']['MAE']:.4f}")
    if prefix:
        pd.DataFrame([{"Dataset": s, **m} for s, m in out.items()]).to_csv(P(f"{prefix}_train_test_results_5fold.csv"), index=False)
    return {"Flow": name, "CV_R2": cv, **{f"{s}_{m}": out[s][m] for m in ("R2", "MAE", "MSE") for s in out}}

def add(X, values, names):
    return pd.concat([X, pd.DataFrame(values, columns=names)], axis=1)

# ---- Load data ----
Xtr = pd.read_parquet(P("X_train_raw.parquet")).reset_index(drop=True)
Xte = pd.read_parquet(P("X_test_raw.parquet")).reset_index(drop=True)
ytr = pd.read_csv(P("y_train.csv"))["y_train_log"]
yte = pd.read_csv(P("y_test.csv"))["y_test_log"]
prep, cols = joblib.load(P("preprocessor.joblib")), Xtr.columns.tolist()

# ---- Flow A: without text ----
print("\n===== FLOW A - WITHOUT TEXT EMBEDDINGS =====")
model, base_params, cv = grid_search(make_pipe([]), Xtr, "xgboost_v2_baseline")
joblib.dump(model, P("xgboost_v2_baseline_model.joblib"))
json.dump(base_params, open(P("xgboost_v2_baseline_params.json"), "w"), indent=4)
rows = [report("Without embeddings", "xgboost_v2_baseline", model, cv, Xtr, Xte)]

# ---- Load embeddings (memory-mapped; everything below runs in small batches to save RAM) ----
emb = np.load(os.path.join(ML, "text_embeddings", "mixed_embeddings.npy"), mmap_mode="r")
emb_ids = pd.read_csv(os.path.join(ML, "text_embeddings", "video_ids.csv"))["video_id"].astype(str)
ml_ids = pd.read_parquet(os.path.join(ML, "tiktok_ml_dataset.parquet"), columns=["video_id"])["video_id"].astype(str)
assert len(emb) == len(ml_ids) and (emb_ids.values == ml_ids.values).all(), "Embedding / dataset mismatch!"
split = pd.read_csv(P("split_information.csv"))
tr_idx = split.loc[split["split"] == "train", "row_index"].to_numpy()
te_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
assert len(tr_idx) == len(Xtr) and len(te_idx) == len(Xte)
get = lambda rows: np.asarray(emb[rows], dtype=np.float32)                       # read a few rows from disk
batches = lambda n: np.array_split(np.arange(n), max(1, n // 10000))             # ~10,000 rows at a time

# ---- Text feature 1: PCA (fitted on train only) ----
pca = IncrementalPCA(n_components=max(PC_SWEEP))
for b in batches(len(tr_idx)):
    pca.partial_fit(get(tr_idx[b]))
project = lambda idx: np.vstack([pca.transform(get(idx[b])) for b in batches(len(idx))])
Ztr, Zte = project(tr_idx), project(te_idx)

# ---- Text feature 2: Ridge prediction (out-of-fold for train) ----
# Pass 1: collect per-fold sums, so ridge can be solved without loading all embeddings at once
d, y = emb.shape[1], ytr.to_numpy(float)
fold_of = np.empty(len(tr_idx), int)
for f, (_, val) in enumerate(KF.split(tr_idx)):
    fold_of[val] = f
XX, Xy, Sx, N, Sy = np.zeros((5, d, d)), np.zeros((5, d)), np.zeros((5, d)), np.zeros(5), np.zeros(5)
for b in batches(len(tr_idx)):
    X = get(tr_idx[b]).astype(np.float64)
    for f in range(5):
        m = fold_of[b] == f
        XX[f] += X[m].T @ X[m]; Xy[f] += X[m].T @ y[b][m]
        Sx[f] += X[m].sum(0); N[f] += m.sum(); Sy[f] += y[b][m].sum()

def ridge_fit(folds, alpha):
    n = N[folds].sum(); mx, my = Sx[folds].sum(0) / n, Sy[folds].sum() / n
    w = np.linalg.solve(XX[folds].sum(0) - n * np.outer(mx, mx) + alpha * np.eye(d), Xy[folds].sum(0) - n * mx * my)
    return w, my - mx @ w

# Pass 2: predict each train row using a model that did NOT see its fold
W = {(f, a): ridge_fit([j for j in range(5) if j != f], a) for f in range(5) for a in ALPHAS}
oof = {a: np.zeros(len(tr_idx)) for a in ALPHAS}
for b in batches(len(tr_idx)):
    X = get(tr_idx[b])
    for f in range(5):
        m = fold_of[b] == f
        for a in ALPHAS:
            oof[a][b[m]] = X[m] @ W[f, a][0] + W[f, a][1]
scores = {a: r2_score(ytr, oof[a]) for a in ALPHAS}
alpha = max(scores, key=scores.get)
w, bias = ridge_fit(list(range(5)), alpha)
r_tr = oof[alpha]
r_te = np.concatenate([get(te_idx[b]) @ w + bias for b in batches(len(te_idx))])
ridge = {"weights": w, "intercept": bias, "alpha": alpha}
print("Ridge CV R2 per alpha:", {a: round(s, 4) for a, s in scores.items()})
print(f"Text-only ridge: CV R2 {scores[alpha]:.4f} | Test R2 {r2_score(yte, r_te):.4f}")
del emb, XX

# name -> (text columns, train data, test data, objects to save)
variants = {}
for k in PC_SWEEP:
    names = [f"text_pc_{i}" for i in range(k)]
    variants[f"PCA-{k}"] = (names, add(Xtr, Ztr[:, :k], names), add(Xte, Zte[:, :k], names), {"pca": pca})
variants["Ridge-text-feature"] = (["text_ridge"], Xtr.assign(text_ridge=r_tr), Xte.assign(text_ridge=r_te), {"ridge": ridge})
c, a, b, _ = variants["PCA-16"]
variants["PCA-16+Ridge"] = (c + ["text_ridge"], a.assign(text_ridge=r_tr), b.assign(text_ridge=r_te), {"pca": pca, "ridge": ridge})

# ---- Flow B: with text (same folds + baseline params) ----
print("\n===== FLOW B - WITH TEXT EMBEDDINGS =====")
fb = []
for name, (tc, a, b, _) in variants.items():
    pipe = make_pipe(tc).set_params(**base_params)
    s = cross_validate(pipe, a, ytr, cv=KF, scoring=SCORING, return_train_score=True, n_jobs=1)
    rows.append(report(name, None, pipe.fit(a, ytr), s["test_R2"].mean(), a, b))
    fb.append((name, -s["train_MAE"].mean(), -s["test_MAE"].mean()))
fb = pd.DataFrame(fb, columns=["Variant", "Train_MAE", "Validation_MAE"])
fb["Overfit_Gap"] = fb["Validation_MAE"] - fb["Train_MAE"]
fb.to_csv(P("xgboost_v2_text_variants_overfitting.csv"), index=False)
plot(fb["Train_MAE"], fb["Validation_MAE"], "xgboost_v2_text_variants_overfitting.png", "XGBoost: Text Variants", fb["Variant"].tolist())
comp = pd.DataFrame(rows)

# ---- Flow C: tune best text variant (only if it beats the baseline) ----
top = comp.iloc[1:].sort_values("CV_R2", ascending=False).iloc[0]
if top["CV_R2"] > comp.loc[0, "CV_R2"]:
    print(f"\n===== FLOW C - {top['Flow']}: full grid search =====")
    tc, a, b, extras = variants[top["Flow"]]
    model, params, cv = grid_search(make_pipe(tc), a, "xgboost_v2_best_text")
    comp.loc[len(comp)] = report(f"{top['Flow']} (tuned)", "xgboost_v2_best_text", model, cv, a, b)
    joblib.dump(model, P("xgboost_v2_best_text_model.joblib"))
    json.dump(params, open(P("xgboost_v2_best_text_params.json"), "w"), indent=4)
    for n, obj in extras.items():
        joblib.dump(obj, P(f"xgboost_v2_best_text_{n}.joblib"))
else:
    print("\nNo text variant beat the baseline in CV -> Flow C skipped.")

print("\n" + "=" * 70 + "\n  WITHOUT vs WITH TEXT EMBEDDINGS - LOG SCALE\n" + "=" * 70)
print(comp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
comp.to_csv(P("xgboost_v2_comparison.csv"), index=False)
print("\nAll results saved successfully!")