from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder


PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "12_ml_dataset" / "tiktok_ml_dataset.parquet"
OUTPUT_DIR = PROJECT_DIR / "preprocessing" / "output"
PLOTS_DIR = PROJECT_DIR / "preprocessing" / "plots"
OUTPUT_FILE = OUTPUT_DIR / "final_dataset.csv"

NUMERIC_FEATURES = [
    "duration",
    "hashtag_count",
    "word_count",
    "emoji_count",
    "question_count",
    "speaking_rate",
    "day0_followers",
    "day0_following_count",
    "day0_total_favorited",
    "day0_video_count",
]

CATEGORICAL_FEATURES = [
    "desc_language",
    "is_english",
    "created_by_ai",
    "is_ads",
    "music_selected_from",
    "topic",
]

TARGET = "day7_views"


print("=" * 60)
print("TIKTOK PREPROCESSING")
print("=" * 60)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

print("\nLoading dataset:")
print("Input:", INPUT_FILE)
df = pd.read_parquet(INPUT_FILE)

print("\n[1] Initial dataset")
print("Shape:", df.shape)
print("Columns:")
print(df.dtypes.to_string())

print("\n[2] Missing values")
print(df.isna().sum().sort_values(ascending=False).to_string())

print("\n[3] Duplicate records")
print("Duplicate video IDs:", df.duplicated(subset=["video_id"]).sum())

print("\n[4] Target statistics")
print(pd.to_numeric(df[TARGET], errors="coerce").describe().to_string())
print("Skewness:", pd.to_numeric(df[TARGET], errors="coerce").skew())

before = len(df)

# Keep only modeling columns and remove invalid rows.
df = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET, "video_id"]].copy()
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df[df[TARGET].notna() & (df[TARGET] >= 0)].copy()
df = df.drop_duplicates(subset=["video_id"])
df = df.drop_duplicates()

for column in NUMERIC_FEATURES:
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df[column] = df[column].replace([np.inf, -np.inf], np.nan)

for column in CATEGORICAL_FEATURES:
    df[column] = df[column].where(df[column].notna(), np.nan)
    df[column] = df[column].astype("string")

print("\n[5] Cleaning results")
print("Rows before:", before)
print("Rows after:", len(df))
print("Rows removed:", before - len(df))
print("Duplicate video IDs after cleaning:", df["video_id"].duplicated().sum())

print("\n[6] Numerical skewness")
print(df[NUMERIC_FEATURES + [TARGET]].skew(numeric_only=True).sort_values(ascending=False).to_string())

print("\n[7] Outlier analysis (IQR rule)")
for column in NUMERIC_FEATURES + [TARGET]:
    values = df[column].dropna()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = ((values < lower) | (values > upper)).sum()
    print(f"{column}: {count} outliers")

# Create a simple train/test split before fitting any preprocessing values.
X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
y = df[TARGET].copy()
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

numeric_imputer = SimpleImputer(strategy="median")
numeric_imputer.fit(X_train[NUMERIC_FEATURES].iloc[:10000])
numeric_imputer.transform(X_test[NUMERIC_FEATURES].iloc[:10000])

train_categories = X_train[CATEGORICAL_FEATURES].fillna("Missing").iloc[:10000].astype(object)
test_categories = X_test[CATEGORICAL_FEATURES].fillna("Missing").iloc[:10000].astype(object)

categorical_imputer = SimpleImputer(strategy="constant", fill_value="Missing")
categorical_imputer.fit(train_categories)
categorical_imputer.transform(test_categories)

categorical_encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1,
)
categorical_encoder.fit(
    categorical_imputer.transform(train_categories)
)
categorical_encoder.transform(
    categorical_imputer.transform(test_categories)
)

print("\n[8] Leakage-safe split check")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Imputers and encoder fitted only on training data.")

# Meaningful distribution plots.
plot_columns = ["duration", "hashtag_count", "word_count", "speaking_rate"]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, column in zip(axes.flat, plot_columns):
    values = df[column].dropna()
    ax.hist(values, bins=50, color="steelblue", edgecolor="none")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
fig.tight_layout()
fig.savefig(PLOTS_DIR / "distributions.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(np.log1p(df[TARGET]), bins=50, color="darkorange", edgecolor="none")
ax.set_title("Target Distribution (log1p(day7_views))")
ax.set_xlabel("log1p(day7_views)")
ax.set_ylabel("Count")
fig.tight_layout()
fig.savefig(PLOTS_DIR / "target_distribution.png", dpi=200)
plt.close(fig)

numeric_for_plot = df[NUMERIC_FEATURES + [TARGET]].corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(12, 9))
image = ax.imshow(numeric_for_plot, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(numeric_for_plot.columns)))
ax.set_yticks(range(len(numeric_for_plot.columns)))
ax.set_xticklabels(numeric_for_plot.columns, rotation=90)
ax.set_yticklabels(numeric_for_plot.columns)
fig.colorbar(image, ax=ax)
ax.set_title("Numerical Feature Correlation")
fig.tight_layout()
fig.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, column in zip(axes.flat, CATEGORICAL_FEATURES):
    df[column].value_counts(dropna=False).head(10).plot(kind="bar", ax=ax)
    ax.set_title(column)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "categorical_distributions.png", dpi=200)
plt.close(fig)

box_columns = [
    "duration",
    "hashtag_count",
    "word_count",
    "emoji_count",
    "question_count",
    "speaking_rate",
]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, column in zip(axes.flat, box_columns):
    values = df[column].dropna()
    ax.boxplot(values, orientation="vertical")
    ax.set_title(column)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "outliers.png", dpi=200)
plt.close(fig)

print("\nPlots saved in:", PLOTS_DIR)
print("Saved:", (PLOTS_DIR / "distributions.png").name)
print("Saved:", (PLOTS_DIR / "target_distribution.png").name)
print("Saved:", (PLOTS_DIR / "correlation_heatmap.png").name)
print("Saved:", (PLOTS_DIR / "categorical_distributions.png").name)
print("Saved:", (PLOTS_DIR / "outliers.png").name)

# Save only the final modeling dataset.
final_df = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]].copy()
final_df = final_df.drop_duplicates()
final_df.to_csv(OUTPUT_FILE, index=False)

print("\n[9] Final dataset validation")
print("Shape:", final_df.shape)
print("Columns:")
print(final_df.dtypes.to_string())
print("Missing values:")
print(final_df.isna().sum().sort_values(ascending=False).to_string())
print("Infinite numeric values:",
      np.isinf(final_df[NUMERIC_FEATURES].to_numpy(dtype=float, na_value=np.nan)).sum())
print("Duplicate rows:", final_df.duplicated().sum())
print("Target missing:", final_df[TARGET].isna().sum())

print("\nFinal dataset saved:")
print(OUTPUT_FILE)
