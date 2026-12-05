# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 23:13:03 2026

@author: COMPUMARTS
"""


import os
import re
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ============================================================
# 1. SETTINGS
# ============================================================

INPUT_FILE = r"D:/TikTok AI Project/merged_tiktok_dataset.parquet"

OUTPUT_FOLDER = r"D:/TikTok AI Project/07_video_features_results"

BATCH_SIZE = 5000

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("=" * 65)
print("VIDEO FEATURES VS PERFORMANCE ANALYSIS")
print("=" * 65)


# ============================================================
# 2. SELECT COLUMNS
# ============================================================

columns_needed = [
    "video_id",
    "days_since_post",
    "play_count",
    "follower_count",

    "duration",
    "ratio",
    "desc_language",
    "is_english",
    "hashtags",
    "hashtag_count",

    "created_by_ai",
    "is_ads",

    "music_selected_from",
    "music_title",

    "word_count",
    "emoji_count",
    "question_count",
    "speaking_rate",

    "topic",

    "create_time",
    "create_date"
]

parquet_file = pq.ParquetFile(INPUT_FILE)

available_columns = parquet_file.schema.names

selected_columns = [
    col for col in columns_needed
    if col in available_columns
]

print("\nColumns selected:")
print(selected_columns)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def is_missing(value):
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def extract_hashtags(value):
    """
    Extract hashtag names from the nested hashtags column.
    """

    if is_missing(value):
        return ""

    names = []

    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, dict):
                name = item.get("hashtag_name")

                if name:
                    names.append(str(name))

            elif isinstance(item, str):
                names.append(item)

    return "|".join(names[:20])


def parse_posting_time(data):
    """
    Parse create_time.
    Supports normal date strings and Unix timestamps.
    """

    values = data.astype("string").str.strip()

    numeric_values = pd.to_numeric(values, errors="coerce")

    numeric_percentage = numeric_values.notna().mean()

    if numeric_percentage > 0.80:

        valid_numeric = numeric_values.dropna()

        if len(valid_numeric) > 0:

            median_value = valid_numeric.abs().median()

            if median_value > 1e12:
                unit = "ms"
            else:
                unit = "s"

            parsed = pd.to_datetime(
                numeric_values,
                unit=unit,
                errors="coerce",
                utc=True
            )

        else:
            parsed = pd.to_datetime(
                values,
                errors="coerce",
                utc=True
            )

    else:
        parsed = pd.to_datetime(
            values,
            errors="coerce",
            utc=True
        )

    return parsed


def save_csv(data, filename):
    path = os.path.join(OUTPUT_FOLDER, filename)
    data.to_csv(path, index=False, encoding="utf-8-sig")
    print("Saved:", filename)


def save_plot(filename):
    path = os.path.join(OUTPUT_FOLDER, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plot:", filename)


# ============================================================
# 4. READ DATA IN BATCHES AND KEEP ONE RECORD PER VIDEO
# ============================================================

print("\nReading the merged dataset in batches...")

video_records = {}

total_rows_read = 0

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=selected_columns
):

    batch_df = batch.to_pandas()

    total_rows_read += len(batch_df)

    for row in batch_df.itertuples(index=False):

        row_data = row._asdict()

        video_id = row_data.get("video_id")

        if is_missing(video_id):
            continue

        video_id = str(video_id)

        if video_id not in video_records:

            video_records[video_id] = {
                "video_id": video_id,

                "duration": row_data.get("duration"),
                "ratio": row_data.get("ratio"),
                "desc_language": row_data.get("desc_language"),
                "is_english": row_data.get("is_english"),

                "hashtags": extract_hashtags(
                    row_data.get("hashtags")
                ),

                "hashtag_count": row_data.get("hashtag_count"),

                "created_by_ai": row_data.get("created_by_ai"),
                "is_ads": row_data.get("is_ads"),

                "music_selected_from": row_data.get(
                    "music_selected_from"
                ),

                "music_title": row_data.get("music_title"),

                "word_count": row_data.get("word_count"),
                "emoji_count": row_data.get("emoji_count"),
                "question_count": row_data.get("question_count"),
                "speaking_rate": row_data.get("speaking_rate"),

                "topic": row_data.get("topic"),

                "create_time": row_data.get("create_time"),
                "create_date": row_data.get("create_date"),

                "day0_followers": np.nan,
                "day7_views": np.nan
            }

        record = video_records[video_id]

        # Fill missing metadata if a later snapshot contains it.
        metadata_columns = [
            "duration",
            "ratio",
            "desc_language",
            "is_english",
            "hashtag_count",
            "created_by_ai",
            "is_ads",
            "music_selected_from",
            "music_title",
            "word_count",
            "emoji_count",
            "question_count",
            "speaking_rate",
            "topic",
            "create_time",
            "create_date"
        ]

        for col in metadata_columns:

            new_value = row_data.get(col)

            if is_missing(record.get(col)) and not is_missing(new_value):
                record[col] = new_value

        # Day 0: creator follower count at the beginning.
        if row_data.get("days_since_post") == 0:

            followers = row_data.get("follower_count")

            if not is_missing(followers):
                record["day0_followers"] = followers

        # Day 7: cumulative video views after seven days.
        if row_data.get("days_since_post") == 7:

            views = row_data.get("play_count")

            if not is_missing(views):
                record["day7_views"] = views

    if total_rows_read % 500000 < BATCH_SIZE:
        print("Rows read:", f"{total_rows_read:,}",
              "| Unique videos:", f"{len(video_records):,}")

    del batch_df


# ============================================================
# 5. CREATE ONE-ROW-PER-VIDEO DATAFRAME
# ============================================================

print("\nCreating the video-level dataset...")

video_df = pd.DataFrame.from_dict(
    video_records,
    orient="index"
)

del video_records

print("Unique videos:", f"{len(video_df):,}")

video_df["day0_followers"] = pd.to_numeric(
    video_df["day0_followers"],
    errors="coerce"
)

video_df["day7_views"] = pd.to_numeric(
    video_df["day7_views"],
    errors="coerce"
)

video_df["duration"] = pd.to_numeric(
    video_df["duration"],
    errors="coerce"
)

video_df["hashtag_count"] = pd.to_numeric(
    video_df["hashtag_count"],
    errors="coerce"
)

# Keep videos that have both Day 0 followers and Day 7 views.
analysis_df = video_df[
    (video_df["day0_followers"] > 0) &
    (video_df["day7_views"] >= 0)
].copy()

analysis_df["virality_ratio"] = (
    analysis_df["day7_views"] /
    analysis_df["day0_followers"]
)

analysis_df["log_day7_views"] = np.log1p(
    analysis_df["day7_views"]
)

analysis_df["log_virality_ratio"] = np.log1p(
    analysis_df["virality_ratio"]
)

print("Videos with valid performance data:",
      f"{len(analysis_df):,}")


# Save the video-level dataset.
save_csv(
    analysis_df,
    "01_video_level_analysis_data.csv"
)


# ============================================================
# 6. DURATION ANALYSIS
# ============================================================

print("\nAnalyzing video duration...")

duration_df = analysis_df[
    analysis_df["duration"].notna() &
    (analysis_df["duration"] > 0)
].copy()

duration_df["duration_group"] = pd.qcut(
    duration_df["duration"],
    q=5,
    duplicates="drop"
)

duration_results = duration_df.groupby(
    "duration_group",
    observed=True
).agg(
    video_count=("video_id", "count"),
    median_duration=("duration", "median"),
    median_day7_views=("day7_views", "median"),
    mean_day7_views=("day7_views", "mean"),
    median_virality_ratio=("virality_ratio", "median")
).reset_index()

duration_results["duration_group"] = (
    duration_results["duration_group"].astype(str)
)

save_csv(
    duration_results,
    "02_duration_analysis.csv"
)

plt.figure(figsize=(10, 6))

plt.scatter(
    duration_df["duration"],
    duration_df["log_day7_views"],
    alpha=0.15
)

plt.xlabel("Video Duration (seconds)")
plt.ylabel("Log(1 + Day 7 Views)")
plt.title("Video Duration vs Day 7 Views")

save_plot("02_duration_vs_views.png")


# ============================================================
# 7. TOPIC ANALYSIS
# ============================================================

print("\nAnalyzing content topics...")

topic_df = analysis_df[
    analysis_df["topic"].notna()
].copy()

topic_results = topic_df.groupby(
    "topic"
).agg(
    video_count=("video_id", "count"),
    median_day7_views=("day7_views", "median"),
    mean_day7_views=("day7_views", "mean"),
    median_virality_ratio=("virality_ratio", "median"),
    mean_duration=("duration", "mean")
).reset_index()

topic_results = topic_results.sort_values(
    "median_day7_views",
    ascending=False
)

save_csv(
    topic_results,
    "03_topic_analysis.csv"
)

plt.figure(figsize=(12, 7))

plt.bar(
    topic_results["topic"],
    topic_results["median_day7_views"]
)

plt.xticks(rotation=45, ha="right")
plt.xlabel("Content Topic")
plt.ylabel("Median Day 7 Views")
plt.title("Median Day 7 Views by Topic")

save_plot("03_topic_performance.png")


# ============================================================
# 8. HASHTAG ANALYSIS
# ============================================================

print("\nAnalyzing hashtag counts...")

hashtag_df = analysis_df[
    analysis_df["hashtag_count"].notna()
].copy()

hashtag_df["hashtag_group"] = pd.cut(
    hashtag_df["hashtag_count"],
    bins=[-0.01, 0, 2, 5, 10, np.inf],
    labels=[
        "0",
        "1-2",
        "3-5",
        "6-10",
        "More than 10"
    ]
)

hashtag_results = hashtag_df.groupby(
    "hashtag_group",
    observed=True
).agg(
    video_count=("video_id", "count"),
    median_day7_views=("day7_views", "median"),
    median_virality_ratio=("virality_ratio", "median")
).reset_index()

save_csv(
    hashtag_results,
    "04_hashtag_count_analysis.csv"
)

# Count individual hashtag names.
hashtag_counter = {}

for hashtag_string in analysis_df["hashtags"].dropna():

    if not isinstance(hashtag_string, str):
        continue

    for hashtag in hashtag_string.split("|"):

        hashtag = hashtag.strip()

        if hashtag:
            hashtag_counter[hashtag] = (
                hashtag_counter.get(hashtag, 0) + 1
            )

top_hashtags = pd.DataFrame(
    list(hashtag_counter.items()),
    columns=["hashtag", "video_count"]
)

top_hashtags = top_hashtags.sort_values(
    "video_count",
    ascending=False
).head(50)

save_csv(
    top_hashtags,
    "05_top_50_hashtags.csv"
)


# ============================================================
# 9. MUSIC ANALYSIS
# ============================================================

print("\nAnalyzing music features...")

music_source_df = analysis_df[
    analysis_df["music_selected_from"].notna()
].copy()

music_source_results = music_source_df.groupby(
    "music_selected_from"
).agg(
    video_count=("video_id", "count"),
    median_day7_views=("day7_views", "median"),
    median_virality_ratio=("virality_ratio", "median")
).reset_index()

music_source_results = music_source_results.sort_values(
    "video_count",
    ascending=False
)

save_csv(
    music_source_results,
    "06_music_source_analysis.csv"
)

music_title_df = analysis_df[
    analysis_df["music_title"].notna()
].copy()

music_title_results = music_title_df.groupby(
    "music_title"
).agg(
    video_count=("video_id", "count"),
    median_day7_views=("day7_views", "median"),
    median_virality_ratio=("virality_ratio", "median")
).reset_index()

# Only show music titles used in at least 20 videos.
music_title_results = music_title_results[
    music_title_results["video_count"] >= 20
]

music_title_results = music_title_results.sort_values(
    "video_count",
    ascending=False
).head(100)

save_csv(
    music_title_results,
    "07_music_title_analysis.csv"
)


# ============================================================
# 10. POSTING TIME ANALYSIS
# ============================================================

print("\nAnalyzing posting time...")

analysis_df["parsed_posting_time"] = parse_posting_time(
    analysis_df["create_time"]
)

# Use create_date if create_time could not be parsed.
missing_time = analysis_df["parsed_posting_time"].isna()

if missing_time.any():

    fallback_time = parse_posting_time(
        analysis_df.loc[missing_time, "create_date"]
    )

    analysis_df.loc[
        missing_time,
        "parsed_posting_time"
    ] = fallback_time

analysis_df["posting_hour"] = (
    analysis_df["parsed_posting_time"].dt.hour
)

analysis_df["posting_day"] = (
    analysis_df["parsed_posting_time"].dt.day_name()
)

posting_hour_results = analysis_df[
    analysis_df["posting_hour"].notna()
].groupby(
    "posting_hour"
).agg(
    video_count=("video_id", "count"),
    median_day7_views=("day7_views", "median"),
    median_virality_ratio=("virality_ratio", "median")
).reset_index()

save_csv(
    posting_hour_results,
    "08_posting_hour_analysis.csv"
)

posting_day_results = analysis_df[
    analysis_df["posting_day"].notna()
].groupby(
    "posting_day"
).agg(
    video_count=("video_id", "count"),
    median_day7_views=("day7_views", "median"),
    median_virality_ratio=("virality_ratio", "median")
).reset_index()

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

posting_day_results["posting_day"] = pd.Categorical(
    posting_day_results["posting_day"],
    categories=day_order,
    ordered=True
)

posting_day_results = posting_day_results.sort_values(
    "posting_day"
)

save_csv(
    posting_day_results,
    "09_posting_day_analysis.csv"
)

plt.figure(figsize=(10, 6))

plt.plot(
    posting_hour_results["posting_hour"],
    posting_hour_results["median_day7_views"],
    marker="o"
)

plt.xticks(range(0, 24))
plt.xlabel("Posting Hour")
plt.ylabel("Median Day 7 Views")
plt.title("Posting Hour vs Day 7 Views")

save_plot("04_posting_hour_vs_views.png")


# ============================================================
# 11. LANGUAGE ANALYSIS
# ============================================================

print("\nAnalyzing language...")

language_results = analysis_df[
    analysis_df["desc_language"].notna()
].groupby(
    "desc_language"
).agg(
    video_count=("video_id", "count"),
    median_day7_views=("day7_views", "median"),
    median_virality_ratio=("virality_ratio", "median")
).reset_index()

save_csv(
    language_results,
    "10_language_analysis.csv"
)


# ============================================================
# 12. TEXT FEATURE ANALYSIS
# ============================================================

print("\nAnalyzing text features...")

text_columns = [
    "word_count",
    "emoji_count",
    "question_count",
    "speaking_rate"
]

text_results = []

for col in text_columns:

    if col not in analysis_df.columns:
        continue

    temp = analysis_df[
        analysis_df[col].notna()
    ].copy()

    temp[col] = pd.to_numeric(
        temp[col],
        errors="coerce"
    )

    temp = temp[temp[col].notna()]

    if len(temp) < 10:
        continue

    correlation_views = temp[col].corr(
        temp["log_day7_views"],
        method="spearman"
    )

    correlation_ratio = temp[col].corr(
        temp["log_virality_ratio"],
        method="spearman"
    )

    text_results.append({
        "feature": col,
        "video_count": len(temp),
        "spearman_with_log_day7_views": correlation_views,
        "spearman_with_log_virality_ratio": correlation_ratio
    })

text_results = pd.DataFrame(text_results)

save_csv(
    text_results,
    "11_text_feature_correlations.csv"
)


# ============================================================
# 13. NUMERIC FEATURE CORRELATIONS
# ============================================================

print("\nCalculating numeric feature correlations...")

numeric_features = [
    "duration",
    "hashtag_count",
    "created_by_ai",
    "is_english",
    "word_count",
    "emoji_count",
    "question_count",
    "speaking_rate"
]

correlation_results = []

for col in numeric_features:

    if col not in analysis_df.columns:
        continue

    temp = analysis_df[
        [col, "log_day7_views", "log_virality_ratio"]
    ].copy()

    temp[col] = pd.to_numeric(
        temp[col],
        errors="coerce"
    )

    temp = temp.dropna()

    if len(temp) < 10:
        continue

    correlation_results.append({
        "feature": col,
        "video_count": len(temp),
        "spearman_with_log_day7_views": temp[col].corr(
            temp["log_day7_views"],
            method="spearman"
        ),
        "spearman_with_log_virality_ratio": temp[col].corr(
            temp["log_virality_ratio"],
            method="spearman"
        )
    })

correlation_results = pd.DataFrame(
    correlation_results
)

save_csv(
    correlation_results,
    "12_numeric_feature_correlations.csv"
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

summary = pd.DataFrame({
    "metric": [
        "Total merged rows read",
        "Unique videos",
        "Videos with valid Day 0 followers and Day 7 views",
        "Videos with parsed posting time"
    ],

    "value": [
        total_rows_read,
        len(video_df),
        len(analysis_df),
        analysis_df["parsed_posting_time"].notna().sum()
    ]
})

save_csv(
    summary,
    "13_analysis_summary.csv"
)

print("\n" + "=" * 65)
print("VIDEO FEATURE ANALYSIS COMPLETED")
print("=" * 65)

print("\nTotal rows read:", f"{total_rows_read:,}")
print("Unique videos:", f"{len(video_df):,}")
print("Videos analyzed:", f"{len(analysis_df):,}")

print("\nResults saved in:")
print(OUTPUT_FOLDER)

print("\nYou can now inspect the CSV files and plots.")
