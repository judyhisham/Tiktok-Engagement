# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 18:35:04 2026

@author: COMPUMARTS
"""


import pandas as pd
from datasets import load_dataset

# 1. Load the three datasets
videos = load_dataset(
    "lingbow/tiktok-video-engagement-200k",
    "videos",
    split="train"
).to_pandas()

engagement = load_dataset(
    "lingbow/tiktok-video-engagement-200k",
    "engagement_daily",
    split="train"
).to_pandas()

creators = load_dataset(
    "lingbow/tiktok-video-engagement-200k",
    "creator_daily",
    split="train"
).to_pandas()


# 2. Merge videos with daily engagement
merged = engagement.merge(
    videos,
    on="video_id",
    how="left"
)

# 3. Add creator information using author_id and date
merged = merged.merge(
    creators,
    on=["author_id", "date"],
    how="left"
)


# 4. Check the merged dataset
print("MERGED DATASET SHAPE:", merged.shape)

print("\nFIRST FIVE ROWS:")
print(merged.head())

print("\nMISSING VALUES:")
print(merged.isnull().sum())

# Check duplicate video-day records using their unique keys
print(
    "\nDUPLICATE VIDEO-DAY RECORDS:",
    merged.duplicated(subset=["video_id", "date"]).sum()
)
# Check whether creator information was successfully matched
print(
    "\nMISSING CREATOR MATCHES:",
    merged["follower_count"].isnull().sum()
)

# 5. Save the merged dataset
merged.to_parquet("merged_tiktok_dataset.parquet", index=False)

print("\nMERGED DATASET SAVED SUCCESSFULLY!")
