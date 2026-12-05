# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 23:05:51 2026

@author: COMPUMARTS
"""


# ============================================================
# TIKTOK PROJECT
# MEMORY-EFFICIENT VIDEO FEATURE INSPECTION
# ============================================================

import os
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

PROJECT_FOLDER = r"D:/TikTok AI Project"

INPUT_FILE = os.path.join(
    PROJECT_FOLDER,
    "merged_tiktok_dataset.parquet"
)

OUTPUT_FOLDER = os.path.join(
    PROJECT_FOLDER,
    "06_video_features_results"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ------------------------------------------------------------
# 2. OPEN DATASET
# ------------------------------------------------------------

parquet_file = pq.ParquetFile(INPUT_FILE)

print("=" * 65)
print("MEMORY-EFFICIENT VIDEO FEATURE INSPECTION")
print("=" * 65)

print("Total rows:", parquet_file.metadata.num_rows)
print("Total columns:", len(parquet_file.schema.names))

# ------------------------------------------------------------
# 3. COLUMN INFORMATION
# ------------------------------------------------------------

schema = parquet_file.schema_arrow

columns_df = pd.DataFrame([
    {
        "column": field.name,
        "data_type": str(field.type),
        "nullable": field.nullable
    }
    for field in schema
])

columns_df.to_csv(
    os.path.join(OUTPUT_FOLDER, "01_all_columns.csv"),
    index=False
)

print("\nALL COLUMNS:")
print(columns_df.to_string(index=False))

# ------------------------------------------------------------
# 4. VIDEO FEATURE COLUMNS
# ------------------------------------------------------------

feature_columns = [
    "duration",
    "ratio",
    "desc_language",
    "is_english",
    "desc",
    "sticker_text",
    "hashtags",
    "created_by_ai",
    "is_ads",
    "music_selected_from",
    "music_album",
    "music_author",
    "music_id",
    "music_title",
    "transcript",
    "word_count",
    "emoji_count",
    "question_count",
    "hashtag_count",
    "speaking_rate",
    "gpt_summary",
    "topic",
    "anger",
    "joy",
    "surprise",
    "sadness",
    "disgust",
    "fear",
    "create_time",
    "create_date",
    "date",
    "follower_count",
    "following_count",
    "total_favorited",
    "video_count"
]

feature_columns = [
    c for c in feature_columns
    if c in schema.names
]

# ------------------------------------------------------------
# 5. INSPECT IN SMALL BATCHES
# ------------------------------------------------------------

batch_size = 5000

missing_counts = {c: 0 for c in feature_columns}
unique_values = {c: set() for c in feature_columns}
numeric_parts = {c: [] for c in feature_columns}

total_rows = 0

print("\nReading data in small batches...")

for batch in parquet_file.iter_batches(
    batch_size=batch_size,
    columns=feature_columns
):

    batch_df = batch.to_pandas()
    total_rows += len(batch_df)

    for col in feature_columns:

        series = batch_df[col]

        missing_counts[col] += int(series.isna().sum())

        if col in [
            "desc_language",
            "ratio",
            "is_ads",
            "music_selected_from",
            "music_title",
            "topic"
        ]:

            values = series.dropna().astype(str)

            unique_values[col].update(
                values.value_counts().head(20).index.tolist()
            )

        if pd.api.types.is_numeric_dtype(series):

            numeric_parts[col].append(
                series.describe().to_dict()
            )

    del batch_df

    if total_rows % 500000 == 0:
        print("Rows inspected:", total_rows)

# ------------------------------------------------------------
# 6. MISSING VALUES REPORT
# ------------------------------------------------------------

missing_report = pd.DataFrame([
    {
        "column": col,
        "missing_count": missing_counts[col],
        "missing_percentage": (
            missing_counts[col] / total_rows * 100
        )
    }
    for col in feature_columns
])

missing_report = missing_report.sort_values(
    "missing_percentage",
    ascending=False
)

missing_report.to_csv(
    os.path.join(OUTPUT_FOLDER, "02_missing_values.csv"),
    index=False
)

print("\nMISSING VALUES:")
print(missing_report.to_string(index=False))

# ------------------------------------------------------------
# 7. CATEGORICAL VALUE REPORT
# ------------------------------------------------------------

categorical_report = []

for col, values in unique_values.items():

    if values:

        categorical_report.append({
            "column": col,
            "sample_unique_values": " | ".join(
                sorted(values)[:20]
            )
        })

categorical_df = pd.DataFrame(categorical_report)

categorical_df.to_csv(
    os.path.join(OUTPUT_FOLDER, "03_categorical_values.csv"),
    index=False
)

print("\nCATEGORICAL VALUES:")
print(categorical_df.to_string(index=False))

# ------------------------------------------------------------
# 8. NUMERIC SUMMARY
# ------------------------------------------------------------

numeric_summary = []

for col, parts in numeric_parts.items():

    if parts:

        numeric_summary.append({
            "column": col,
            "batches_with_data": len(parts)
        })

numeric_df = pd.DataFrame(numeric_summary)

numeric_df.to_csv(
    os.path.join(OUTPUT_FOLDER, "04_numeric_columns.csv"),
    index=False
)

# ------------------------------------------------------------
# 9. FINAL REPORT
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("=" * 65)

print("Rows inspected:", total_rows)
print("Feature columns inspected:", len(feature_columns))

print("\nResults saved in:")
print(OUTPUT_FOLDER)

print("\nFiles created:")
print("01_all_columns.csv")
print("02_missing_values.csv")
print("03_categorical_values.csv")
print("04_numeric_columns.csv")
