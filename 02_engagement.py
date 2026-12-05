# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 18:33:56 2026

@author: COMPUMARTS
"""

# ============================================
# TIKTOK AI PROJECT
# LECTURE 2: ENGAGEMENT DATASET
# ============================================

# STEP 1: Import the libraries


import pandas as pd
from datasets import load_dataset

# Load the engagement subset
dataset_name = "lingbow/tiktok-video-engagement-200k"

engagement_dataset = load_dataset(
    dataset_name,
    "engagement_daily",
    split="train",
    streaming=True
)

# Read all records in batches and calculate basic information
total_rows = 0
unique_videos = set()
total_views = 0
total_likes = 0
total_comments = 0
total_shares = 0

for batch in engagement_dataset.iter(batch_size=10000):
    df = pd.DataFrame(batch)

    total_rows += len(df)
    unique_videos.update(df["video_id"].unique())

    total_views += df["play_count"].sum()
    total_likes += df["like_count"].sum()
    total_comments += df["comment_count"].sum()
    total_shares += df["share_count"].sum()

print("TOTAL ENGAGEMENT RECORDS:", total_rows)
print("UNIQUE VIDEOS:", len(unique_videos))
print("TOTAL VIEWS:", total_views)
print("TOTAL LIKES:", total_likes)
print("TOTAL COMMENTS:", total_comments)
print("TOTAL SHARES:", total_shares)

