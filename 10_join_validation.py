# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 17:31:15 2026

@author: COMPUMARTS
"""


import pandas as pd
from datasets import load_dataset
import os

# ==========================================
# 1. SETTINGS
# ==========================================

DATASET_NAME = "lingbow/tiktok-video-engagement-200k"

OUTPUT_FOLDER = "D:/TikTok AI Project/10_join_validation_results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

BATCH_SIZE = 10000

# ==========================================
# 2. LOAD VIDEOS
# ==========================================

print("\nLoading videos dataset...")

videos = load_dataset(
    DATASET_NAME,
    "videos",
    split="train"
).to_pandas()

print("Videos rows:", len(videos))
print("Unique video IDs:", videos["video_id"].nunique())

# ==========================================
# 3. VALIDATE ENGAGEMENT DATA
# ==========================================

print("\nChecking engagement_daily...")

engagement = load_dataset(
    DATASET_NAME,
    "engagement_daily",
    split="train",
    streaming=True
)

engagement_rows = 0
engagement_video_ids = set()

for batch in engagement.iter(batch_size=BATCH_SIZE):
    batch_df = pd.DataFrame(batch)

    engagement_rows += len(batch_df)

    engagement_video_ids.update(
        batch_df["video_id"].dropna().unique()
    )

    if engagement_rows % 500000 < BATCH_SIZE:
        print("Engagement rows checked:", engagement_rows)

print("Total engagement rows:", engagement_rows)
print("Unique engagement video IDs:", len(engagement_video_ids))

# ==========================================
# 4. VALIDATE VIDEO MATCHING
# ==========================================

print("\nChecking video matching...")

video_ids = set(videos["video_id"].dropna().unique())

matched_video_ids = video_ids.intersection(engagement_video_ids)

unmatched_video_ids = video_ids - engagement_video_ids

print("Videos in videos table:", len(video_ids))
print("Videos found in engagement:", len(matched_video_ids))
print("Videos not found in engagement:", len(unmatched_video_ids))

# ==========================================
# 5. CHECK CREATOR MATCHING
# ==========================================

print("\nChecking creator_daily...")

creators = load_dataset(
    DATASET_NAME,
    "creator_daily",
    split="train"
).to_pandas()

print("Creator rows:", len(creators))

# Check creator IDs
creator_ids = set(creators["author_id"].dropna().unique())

video_author_ids = set(videos["author_id"].dropna().unique())

matched_creators = video_author_ids.intersection(creator_ids)

unmatched_creators = video_author_ids - creator_ids

print("Unique authors in videos:", len(video_author_ids))
print("Authors found in creator_daily:", len(matched_creators))
print("Authors not found in creator_daily:", len(unmatched_creators))

# ==========================================
# 6. VALIDATE MERGE ROW COUNTS
# ==========================================

print("\nValidating merge row counts...")

# Load engagement data into batches and merge with videos
engagement_dataset = load_dataset(
    DATASET_NAME,
    "engagement_daily",
    split="train",
    streaming=True
)

merged_rows = 0
missing_video_matches = 0

for batch in engagement_dataset.iter(batch_size=BATCH_SIZE):

    batch_df = pd.DataFrame(batch)

    merged_batch = batch_df.merge(
        videos[["video_id"]],
        on="video_id",
        how="left",
        indicator=True
    )

    merged_rows += len(merged_batch)

    missing_video_matches += (
        merged_batch["_merge"] == "left_only"
    ).sum()

print("Engagement rows:", engagement_rows)
print("Rows after joining videos:", merged_rows)
print("Rows without a matching video:", missing_video_matches)

# ==========================================
# 7. SAVE RESULTS
# ==========================================

results = pd.DataFrame([
    {
        "check": "Videos to Engagement",
        "total": len(video_ids),
        "matched": len(matched_video_ids),
        "unmatched": len(unmatched_video_ids)
    },
    {
        "check": "Authors to Creator Daily",
        "total": len(video_author_ids),
        "matched": len(matched_creators),
        "unmatched": len(unmatched_creators)
    },
    {
        "check": "Engagement to Videos Merge",
        "total": engagement_rows,
        "matched": merged_rows - missing_video_matches,
        "unmatched": missing_video_matches
    }
])

output_path = os.path.join(
    OUTPUT_FOLDER,
    "join_validation_results.csv"
)

results.to_csv(output_path, index=False)

print("\n" + "=" * 50)
print("JOIN VALIDATION COMPLETED")
print("=" * 50)

print(results.to_string(index=False))

print("\nResults saved to:")
print(output_path)
