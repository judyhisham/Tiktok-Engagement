# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 18:31:35 2026

@author: COMPUMARTS
"""


import pandas as pd
from datasets import load_dataset

# Load the creator_daily subset
creators_dataset = load_dataset(
    "lingbow/tiktok-video-engagement-200k",
    "creator_daily",
    split="train"
)

# Convert it to a pandas DataFrame
creators = creators_dataset.to_pandas()

# Display the important information
print("CREATOR DATASET SHAPE:", creators.shape)

print("\nCREATOR COLUMNS:")
print(creators.columns.tolist())

print("\nFIRST FIVE RECORDS:")
print(creators.head())

print("\nDATA TYPES AND MISSING VALUES:")
print(creators.info())

print("\nUNIQUE CREATORS:", creators["author_id"].nunique())
