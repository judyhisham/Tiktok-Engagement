# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 18:46:53 2026

@author: COMPUMARTS
"""



import pyarrow.parquet as pq
import pandas as pd
import numpy as np

# LOAD DATA
# ==========================================

file_path = "merged_tiktok_dataset.parquet"
parquet_file = pq.ParquetFile(file_path)

day0_followers = {}
day7_views = {}

# Read only the columns needed
for batch in parquet_file.iter_batches(
    batch_size=100000,
    columns=[
        "video_id",
        "days_since_post",
        "play_count",
        "follower_count"
    ]
):
    data = batch.to_pandas()

    # Creator followers on Day 0
    day0 = data[data["days_since_post"] == 0]

    for row in day0[["video_id", "follower_count"]].itertuples(index=False):
        if pd.notna(row.follower_count) and row.follower_count > 0:
            day0_followers[row.video_id] = row.follower_count

    # Video views on Day 7
    day7 = data[data["days_since_post"] == 7]

    for row in day7[["video_id", "play_count"]].itertuples(index=False):
        if pd.notna(row.play_count):
            day7_views[row.video_id] = row.play_count


# ==========================================
# MATCH VIDEOS
# ==========================================

common_ids = set(day0_followers) & set(day7_views)

analysis = pd.DataFrame({
    "followers": [day0_followers[v] for v in common_ids],
    "day7_views": [day7_views[v] for v in common_ids]
})

# Calculate Virality Ratio
analysis["virality_ratio"] = (
    analysis["day7_views"] / analysis["followers"]
)


# ==========================================
# BASIC DISTRIBUTIONS
# ==========================================

print("VIDEOS WITH BOTH VALUES:", len(analysis))

print("\nFOLLOWERS DISTRIBUTION:")
print(analysis["followers"].describe())

print("\nDAY 7 VIEWS DISTRIBUTION:")
print(analysis["day7_views"].describe())

print("\nVIRALITY RATIO DISTRIBUTION:")
print(
    analysis["virality_ratio"].describe(
        percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
    )
)


# ==========================================
# RELATIVE REACH TESTS
# ==========================================

print("\nRELATIVE REACH TESTS:")

for threshold in [1, 2, 5, 10]:
    count = (analysis["virality_ratio"] >= threshold).sum()
    percentage = count / len(analysis) * 100

    print(
        f"{threshold}x followers: "
        f"{count:,} videos ({percentage:.2f}%)"
    )


# ==========================================
# VIRALITY RATIO BY CREATOR SIZE
# ==========================================

# Divide creators into follower-size groups
analysis["creator_size"] = pd.cut(
    analysis["followers"],
    bins=[0, 5000, 10000, 50000, 100000, 1000000, np.inf],
    labels=[
        "Small (<=5K)",
        "5K-10K",
        "10K-50K",
        "50K-100K",
        "100K-1M",
        "1M+"
    ]
)

# Analyze each creator group
ratio_analysis = analysis.groupby(
    "creator_size",
    observed=True
).agg(
    video_count=("virality_ratio", "count"),
    median_followers=("followers", "median"),
    median_day7_views=("day7_views", "median"),
    median_virality_ratio=("virality_ratio", "median"),
    mean_virality_ratio=("virality_ratio", "mean"),
    percentage_above_1=(
        "virality_ratio",
        lambda x: (x >= 1).mean() * 100
    ),
    percentage_above_5=(
        "virality_ratio",
        lambda x: (x >= 5).mean() * 100
    )
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n==========================================")
print("VIRALITY RATIO BY CREATOR SIZE")
print("==========================================\n")

print(ratio_analysis.round(3))
# ==========================================
# RELATIONSHIP BETWEEN FOLLOWERS AND VIRALITY
# ==========================================

# Spearman correlation
spearman_corr = analysis["followers"].rank().corr(
    analysis["virality_ratio"].rank()
)

print("\n==========================================")
print("FOLLOWERS VS VIRALITY RATIO")
print("==========================================")

print("Spearman correlation:", round(spearman_corr, 4))


# Pearson correlation using logarithms
positive_data = analysis[
    (analysis["followers"] > 0) &
    (analysis["virality_ratio"] > 0)
].copy()

positive_data["log_followers"] = np.log10(
    positive_data["followers"]
)

positive_data["log_virality_ratio"] = np.log10(
    positive_data["virality_ratio"]
)

pearson_corr = positive_data["log_followers"].corr(
    positive_data["log_virality_ratio"]
)

print("Log-transformed Pearson correlation:", round(pearson_corr, 4))


# ==========================================
# INTERPRETATION
# ==========================================

print("\nNumber of videos used:", len(analysis))
print("Number used in log correlation:", len(positive_data))


# ==========================================
# FOLLOWERS VS ABSOLUTE VIDEO PERFORMANCE
# ==========================================

# Spearman correlation: followers vs Day 7 views
spearman_views = analysis["followers"].rank().corr(
    analysis["day7_views"].rank()
)

# Log-transformed Pearson correlation
positive_views = analysis[
    (analysis["followers"] > 0) &
    (analysis["day7_views"] > 0)
].copy()

positive_views["log_followers"] = np.log10(
    positive_views["followers"]
)

positive_views["log_day7_views"] = np.log10(
    positive_views["day7_views"]
)

pearson_views = positive_views["log_followers"].corr(
    positive_views["log_day7_views"]
)

# Display results
print("\n==========================================")
print("FOLLOWERS VS DAY 7 VIEWS")
print("==========================================")

print("Spearman correlation:", round(spearman_views, 4))
print("Log-transformed Pearson correlation:", round(pearson_views, 4))

print("Videos used:", len(analysis))
print("Videos used in log correlation:", len(positive_views))

# ==========================================
# RESIDUAL-BASED RELATIVE PERFORMANCE
# ==========================================

# Use videos with positive follower counts and views
residual_data = analysis[
    (analysis["followers"] > 0) &
    (analysis["day7_views"] > 0)
].copy()

# Convert followers and views to logarithmic values
residual_data["log_followers"] = np.log10(
    residual_data["followers"]
)

residual_data["log_views"] = np.log10(
    residual_data["day7_views"]
)

# Fit a linear relationship between followers and views
slope, intercept = np.polyfit(
    residual_data["log_followers"],
    residual_data["log_views"],
    1
)

# Calculate expected views
residual_data["predicted_log_views"] = (
    intercept + slope * residual_data["log_followers"]
)

# Calculate performance residual
residual_data["performance_residual"] = (
    residual_data["log_views"] -
    residual_data["predicted_log_views"]
)

# Display results
print("\n==========================================")
print("RESIDUAL-BASED PERFORMANCE ANALYSIS")
print("==========================================")

print("Regression slope:", round(slope, 4))
print("Regression intercept:", round(intercept, 4))

print("\nPERFORMANCE RESIDUAL DISTRIBUTION:")
print(
    residual_data["performance_residual"].describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
)

# Percentage of videos above and below expected performance
above_expected = (
    residual_data["performance_residual"] > 0
).mean() * 100

below_expected = (
    residual_data["performance_residual"] < 0
).mean() * 100

print("\nABOVE EXPECTED PERFORMANCE:", round(above_expected, 2), "%")
print("BELOW EXPECTED PERFORMANCE:", round(below_expected, 2), "%")
print("VIDEOS ANALYZED:", len(residual_data))

# ==========================================
# RESIDUAL PERFORMANCE BY CREATOR SIZE
# ==========================================

residual_group_analysis = residual_data.groupby(
    "creator_size",
    observed=True
).agg(
    video_count=("performance_residual", "count"),
    median_residual=("performance_residual", "median"),
    mean_residual=("performance_residual", "mean"),
    percentage_above_expected=(
        "performance_residual",
        lambda x: (x > 0).mean() * 100
    ),
    percentage_top_10_percent=(
        "performance_residual",
        lambda x: (x >= residual_data["performance_residual"].quantile(0.90)).mean() * 100
    )
)

print("\n==========================================")
print("RESIDUAL PERFORMANCE BY CREATOR SIZE")
print("==========================================\n")

print(residual_group_analysis.round(3))

# ==========================================
# FOLLOWERS VS PERFORMANCE RESIDUAL
# ==========================================

residual_spearman = residual_data["followers"].rank().corr(
    residual_data["performance_residual"].rank()
)

print("\n==========================================")
print("FOLLOWERS VS PERFORMANCE RESIDUAL")
print("==========================================")

print(
    "Spearman correlation:",
    round(residual_spearman, 4)
)

# Average and median residual by creator size
print("\nRESIDUAL SUMMARY BY CREATOR SIZE:")

print(
    residual_data.groupby("creator_size", observed=True)[
        "performance_residual"
    ].agg(["count", "median", "mean"]).round(4)
)
