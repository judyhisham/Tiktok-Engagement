# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 21:41:55 2026

@author: COMPUMARTS
"""


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ==================================================
# 1. SETTINGS
# ==================================================

DATA_PATH = "D:/TikTok AI Project/12_ml_dataset/tiktok_ml_dataset.parquet"

OUTPUT_FOLDER = "D:/TikTok AI Project/13_text_features_visualization"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

FEATURES = [
    "word_count",
    "hashtag_count",
    "speaking_rate",
    "emoji_count",
    "question_count"
]

TARGET = "day7_views"

# ==================================================
# 2. LOAD DATA
# ==================================================

print("Loading dataset...")

df = pd.read_parquet(DATA_PATH)

print("Dataset loaded:", df.shape)

# ==================================================
# 3. MISSING VALUES ANALYSIS
# ==================================================

print("\nMissing values analysis:")

missing_data = pd.DataFrame({
    "Feature": FEATURES,
    "Missing": [df[col].isna().sum() for col in FEATURES],
    "Available": [df[col].notna().sum() for col in FEATURES],
    "Missing_Percentage": [
        df[col].isna().mean() * 100 for col in FEATURES
    ]
})

print(missing_data.to_string(index=False))

missing_data.to_csv(
    os.path.join(OUTPUT_FOLDER, "missing_values.csv"),
    index=False
)

# ==================================================
# 4. DISTRIBUTION VISUALIZATION
# ==================================================

print("\nCreating feature distribution plots...")

for feature in FEATURES:

    data = df[feature].dropna()

    plt.figure(figsize=(10, 6))

    plt.hist(data, bins=50)

    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Number of Videos")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_FOLDER,
            f"{feature}_distribution.png"
        ),
        dpi=300
    )

    plt.show()

# ==================================================
# 5. DISTRIBUTION WITHOUT EXTREME VALUES
# ==================================================

print("\nCreating zoomed distributions...")

for feature in FEATURES:

    data = df[feature].dropna()

    # Exclude extreme values ONLY for visualization
    upper_limit = data.quantile(0.99)

    filtered_data = data[data <= upper_limit]

    plt.figure(figsize=(10, 6))

    plt.hist(filtered_data, bins=40)

    plt.title(f"{feature} Distribution (99th Percentile)")
    plt.xlabel(feature)
    plt.ylabel("Number of Videos")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_FOLDER,
            f"{feature}_distribution_zoomed.png"
        ),
        dpi=300
    )

    plt.show()

# ==================================================
# 6. FEATURE VS DAY 7 VIEWS
# ==================================================

print("\nCreating feature vs views plots...")

df["log_day7_views"] = np.log1p(df[TARGET])

for feature in FEATURES:

    temp = df[[feature, TARGET, "log_day7_views"]].dropna()

    plt.figure(figsize=(10, 6))

    plt.scatter(
        temp[feature],
        temp["log_day7_views"],
        alpha=0.15
    )

    plt.title(f"{feature} vs Day 7 Views")
    plt.xlabel(feature)
    plt.ylabel("Log( Day 7 Views + 1 )")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_FOLDER,
            f"{feature}_vs_views.png"
        ),
        dpi=300
    )

    plt.show()

# ==================================================
# 7. GROUP FEATURES AND COMPARE MEDIAN VIEWS
# ==================================================

print("\nCreating grouped median views plots...")

for feature in FEATURES:

    temp = df[[feature, TARGET]].dropna().copy()

    # Create groups based on quantiles
    try:

        temp["group"] = pd.qcut(
            temp[feature],
            q=5,
            duplicates="drop"
        )

        grouped = temp.groupby(
            "group",
            observed=True
        )[TARGET].median()

        plt.figure(figsize=(10, 6))

        grouped.plot(kind="bar")

        plt.title(f"Median Day 7 Views by {feature}")
        plt.xlabel(feature + " Groups")
        plt.ylabel("Median Day 7 Views")

        plt.xticks(rotation=45)

        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                OUTPUT_FOLDER,
                f"{feature}_grouped_median_views.png"
            ),
            dpi=300
        )

        plt.show()

        print(f"\n{feature} groups:")
        print(grouped)

    except Exception as e:

        print(f"Could not group {feature}: {e}")

# ==================================================
# 8. SUMMARY STATISTICS
# ==================================================

print("\nFeature summary statistics:")

summary = df[FEATURES].describe().T

summary.to_csv(
    os.path.join(OUTPUT_FOLDER, "feature_summary.csv")
)

print(summary)

# ==================================================
# 9. CORRELATION WITH DAY 7 VIEWS
# ==================================================

print("\nCalculating correlations...")

correlation_data = df[FEATURES + [TARGET]].copy()

correlation_data["log_day7_views"] = np.log1p(
    correlation_data[TARGET]
)

correlations = correlation_data[
    FEATURES + ["log_day7_views"]
].corr(method="spearman")

print("\nSpearman Correlations:")
print(correlations["log_day7_views"].sort_values())

correlations.to_csv(
    os.path.join(OUTPUT_FOLDER, "feature_correlations.csv")
)

# ==================================================
# 10. FINAL
# ==================================================

print("\n" + "=" * 50)
print("VISUALIZATION COMPLETED")
print("=" * 50)

print("\nResults saved in:")
print(OUTPUT_FOLDER)
