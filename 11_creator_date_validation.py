# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 17:55:25 2026

@author: COMPUMARTS
"""


import pandas as pd
from datasets import load_dataset
import os

# ==========================================
# 1. SETTINGS
# ==========================================

DATASET_NAME = "lingbow/tiktok-video-engagement-200k"

OUTPUT_FOLDER = "D:/TikTok AI Project/11_creator_date_validation_results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

BATCH_SIZE = 10000

# ==========================================
# 2. LOAD VIDEOS
# ==========================================

print("Loading videos...")

videos = load_dataset(
    DATASET_NAME,
    "videos",
    split="train"
).to_pandas()

# Keep only the required columns
videos = videos[["video_id", "author_id"]].drop_duplicates()

print("Videos loaded:", len(videos))

# ==========================================
# 3. LOAD CREATOR DAILY
# ==========================================

print("\nLoading creator_daily...")

creators = load_dataset(
    DATASET_NAME,
    "creator_daily",
    split="train"
).to_pandas()

creators = creators[[
    "author_id",
    "date"
]].drop_duplicates()

print("Creator records loaded:", len(creators))

# ==========================================
# 4. PREPARE CREATOR LOOKUP
# ==========================================

print("\nPreparing creator lookup...")

creator_keys = set(
    zip(
        creators["author_id"],
        creators["date"]
    )
)

# ==========================================
# 5. CHECK EXACT AUTHOR + DATE MATCHES
# ==========================================

print("\nChecking engagement_daily...")

engagement = load_dataset(
    DATASET_NAME,
    "engagement_daily",
    split="train",
    streaming=True
)

total_rows = 0
matched_rows = 0
unmatched_rows = 0
missing_key_rows = 0

for batch in engagement.iter(batch_size=BATCH_SIZE):

    batch_df = pd.DataFrame(batch)

    # Add author_id using video_id
    batch_df = batch_df.merge(
        videos,
        on="video_id",
        how="left"
    )

    # Check missing keys
    missing_keys = (
        batch_df["author_id"].isna() |
        batch_df["date"].isna()
    )

    missing_key_rows += missing_keys.sum()

    # Check exact author_id + date match
    valid_rows = batch_df.loc[~missing_keys]

    batch_keys = zip(
        valid_rows["author_id"],
        valid_rows["date"]
    )

    batch_matches = sum(
        key in creator_keys for key in batch_keys
    )

    matched_rows += batch_matches
    unmatched_rows += len(valid_rows) - batch_matches

    total_rows += len(batch_df)

    if total_rows % 500000 < BATCH_SIZE:
        print("Rows checked:", total_rows)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 55)
print("CREATOR DATE VALIDATION RESULTS")
print("=" * 55)

print("Total engagement rows:", total_rows)
print("Matched author + date rows:", matched_rows)
print("Unmatched author + date rows:", unmatched_rows)
print("Rows with missing keys:", missing_key_rows)

if total_rows > 0:
    match_percentage = matched_rows / total_rows * 100
    print(f"Match percentage: {match_percentage:.2f}%")

# ==========================================
# 7. SAVE RESULTS
# ==========================================

results = pd.DataFrame([{
    "total_engagement_rows": total_rows,
    "matched_rows": matched_rows,
    "unmatched_rows": unmatched_rows,
    "missing_key_rows": missing_key_rows,
    "match_percentage": (
        matched_rows / total_rows * 100
        if total_rows > 0 else 0
    )
}])

output_path = os.path.join(
    OUTPUT_FOLDER,
    "creator_date_validation.csv"
)

results.to_csv(output_path, index=False)

print("\nResults saved to:")
print(output_path)

print("\nVALIDATION COMPLETED")
