# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 18:32:29 2026

@author: COMPUMARTS
"""

import pandas as pd
from datasets import load_dataset

# Correct dataset
dataset_name = "lingbow/tiktok-video-engagement-200k"

# Download videos subset
print("Downloading TikTok videos...")

videos_dataset = load_dataset(
    dataset_name,
    "videos",
    split="train"
)

# Convert to Pandas DataFrame
videos = videos_dataset.to_pandas()

# Explore the dataset
print("Download completed!")

print("Number of videos:", len(videos))
print("Number of columns:", len(videos.columns))

print("\nColumn names:")
print(videos.columns.tolist())

print("\nFirst 5 rows:")
print(videos.head())
 
# STEP 6: EXPLORE ALL COLUMNS

print("\nALL DATASET COLUMNS:")
for column in videos.columns:
    print(column)

# STEP 7: DATASET INFORMATION

print("\nDATASET INFORMATION:")
print(videos.info())

# STEP 8: CHECK MISSING VALUES

print("\nMISSING VALUES:")
print(videos.isnull().sum())

# ==========================================
# STEP 9: FIRST DATA VISUALIZATION
# ==========================================

import matplotlib.pyplot as plt

# Count videos in each topic
topic_counts = videos["topic"].value_counts().head(10)

# Create a bar chart
plt.figure(figsize=(12, 6))

topic_counts.plot(kind="bar")

plt.title("Top 10 TikTok Video Topics")
plt.xlabel("Video Topic")
plt.ylabel("Number of Videos")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

# Display the chart
plt.show()
# ==========================================
# STEP 10: IMPROVED TOPIC VISUALIZATION
# ==========================================

plt.figure(figsize=(12, 7))

topic_counts.sort_values().plot(
    kind="barh",
    color="skyblue"
)

plt.title("Top 10 TikTok Video Topics", fontsize=16)

plt.xlabel("Number of Videos", fontsize=12)

plt.ylabel("Video Topic", fontsize=12)

plt.tight_layout()

plt.show()
# ==========================================
# STEP 11: VIDEO DURATION DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

plt.hist(
    videos["duration"].dropna(),
    bins=30,
    edgecolor="black"
)

plt.title("Distribution of TikTok Video Duration")

plt.xlabel("Video Duration (seconds)")

plt.ylabel("Number of Videos")

plt.tight_layout()

plt.show()

# ==========================================
# STEP 12: VIDEO DURATION STATISTICS
# ==========================================

# Select the duration column from our videos table
# dropna() removes missing duration values
duration_data = videos["duration"].dropna()

# Calculate the average video duration
mean_duration = duration_data.mean()

# Calculate the middle video duration
median_duration = duration_data.median()

# Find the shortest video duration
minimum_duration = duration_data.min()

# Find the longest video duration
maximum_duration = duration_data.max()

# Calculate how spread out the durations are
standard_deviation = duration_data.std()

# Display all the calculated results
print("\nVIDEO DURATION STATISTICS")

print("Average:", mean_duration)
print("Median:", median_duration)
print("Minimum:", minimum_duration)
print("Maximum:", maximum_duration)
print("Standard deviation:", standard_deviation)

# ==========================================
# STEP 13: PERCENTILES AND QUARTILES
# ==========================================

# Calculate the 25th percentile
# 25% of video durations are at or below this value
q1 = duration_data.quantile(0.25)

# Calculate the 50th percentile (the median)
q2 = duration_data.quantile(0.50)

# Calculate the 75th percentile
# 75% of video durations are at or below this value
q3 = duration_data.quantile(0.75)

# Calculate the 90th percentile
# 90% of video durations are at or below this value
p90 = duration_data.quantile(0.90)

# Calculate the interquartile range (IQR)
# IQR measures the spread of the middle 50% of values
iqr = q3 - q1

# Display the results
print("\nVIDEO DURATION PERCENTILES")

print("25th percentile:", q1)
print("50th percentile:", q2)
print("75th percentile:", q3)
print("90th percentile:", p90)

print("Interquartile range:", iqr)


