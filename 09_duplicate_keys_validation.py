# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 17:23:39 2026

@author: COMPUMARTS
"""


# -*- coding: utf-8 -*-
"""
TikTok AI Project
09 - Duplicate Keys Validation
"""

import pandas as pd
from datasets import load_dataset
import os

# ==================================================
# 1. SETTINGS
# ==================================================

DATASET_NAME = "lingbow/tiktok-video-engagement-200k"
OUTPUT_FOLDER = r"D:/TikTok AI Project/09_validation_results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

BATCH_SIZE = 10000

results = []


# ==================================================
# 2. DUPLICATE CHECK FUNCTION
# ==================================================

def check_duplicates(subset_name, key_columns):

    print("\n" + "=" * 60)
    print("CHECKING:", subset_name)
    print("KEYS:", key_columns)
    print("=" * 60)

    dataset = load_dataset(
        DATASET_NAME,
        subset_name,
        split="train",
        streaming=True
    )

    seen_keys = set()

    total_rows = 0
    duplicate_rows = 0
    missing_key_rows = 0

    for batch in dataset.iter(batch_size=BATCH_SIZE):

        df = pd.DataFrame(batch)

        total_rows += len(df)

        # Check that all required key columns exist.
        missing_columns = [
            col for col in key_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {subset_name}: "
                f"{missing_columns}"
            )

        # Remove rows with missing key values.
        valid = df[key_columns].notna().all(axis=1)

        missing_key_rows += int((~valid).sum())

        valid_keys = df.loc[valid, key_columns]

        # Hash the key combinations to save memory.
        hashes = pd.util.hash_pandas_object(
            valid_keys,
            index=False
        )

        for key_hash in hashes:
            key_hash = int(key_hash)

            if key_hash in seen_keys:
                duplicate_rows += 1
            else:
                seen_keys.add(key_hash)

        if total_rows % 500000 < BATCH_SIZE:
            print("Rows checked:", f"{total_rows:,}")

    unique_keys = len(seen_keys)

    print("\nRESULTS")
    print("Total rows:", f"{total_rows:,}")
    print("Unique keys:", f"{unique_keys:,}")
    print("Duplicate rows:", f"{duplicate_rows:,}")
    print("Rows with missing keys:", f"{missing_key_rows:,}")

    results.append({
        "table": subset_name,
        "key_columns": " + ".join(key_columns),
        "total_rows": total_rows,
        "unique_keys": unique_keys,
        "duplicate_rows": duplicate_rows,
        "missing_key_rows": missing_key_rows
    })


# ==================================================
# 3. VIDEOS TABLE
# ==================================================

check_duplicates(
    "videos",
    ["video_id"]
)


# ==================================================
# 4. ENGAGEMENT DAILY TABLE
# ==================================================

# Use video_id + date if date exists.
# Otherwise, use video_id + days_since_post.

engagement_columns = load_dataset(
    DATASET_NAME,
    "engagement_daily",
    split="train",
    streaming=True
).column_names

if "date" in engagement_columns:

    engagement_keys = ["video_id", "date"]

else:

    engagement_keys = [
        "video_id",
        "days_since_post"
    ]

check_duplicates(
    "engagement_daily",
    engagement_keys
)


# ==================================================
# 5. CREATOR DAILY TABLE
# ==================================================

check_duplicates(
    "creator_daily",
    ["author_id", "date"]
)


# ==================================================
# 6. SAVE RESULTS
# ==================================================

results_df = pd.DataFrame(results)

output_path = os.path.join(
    OUTPUT_FOLDER,
    "duplicate_keys_validation.csv"
)

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("DUPLICATE VALIDATION COMPLETED")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nResults saved to:")
print(output_path)
