
# ============================================================
# CLASS 12: PREPARE ML DATASET
# TikTok Engagement Prediction
# ============================================================

import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import joblib

from datasets import load_dataset

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


# ============================================================
# 1. SETTINGS
# ============================================================

DATASET_NAME = "lingbow/tiktok-video-engagement-200k"

PROJECT_PATH = r"D:\TikTok AI Project"

MERGED_FILE = os.path.join(
    PROJECT_PATH,
    "merged_tiktok_dataset.parquet"
)

OUTPUT_FOLDER = os.path.join(
    PROJECT_PATH,
    "12_ml_dataset"
)

PREPARATION_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "model_preparation"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(PREPARATION_FOLDER, exist_ok=True)

BATCH_SIZE = 50000

TARGET_COLUMN = "day7_views"


# ============================================================
# 2. SELECT VIDEO FEATURES
# ============================================================

VIDEO_FEATURES = [
    "duration",
    "desc_language",
    "is_english",
    "hashtag_count",
    "created_by_ai",
    "is_ads",
    "music_selected_from",
    "word_count",
    "emoji_count",
    "question_count",
    "speaking_rate",
    "topic"
]


# ============================================================
# 3. SELECT ML FEATURES
# ============================================================

numeric_features = [
    "duration",
    "hashtag_count",
    "word_count",
    "emoji_count",
    "question_count",
    "speaking_rate",
    "day0_followers",
    "day0_following_count",
    "day0_total_favorited",
    "day0_video_count"
]

categorical_features = [
    "desc_language",
    "is_english",
    "created_by_ai",
    "is_ads",
    "music_selected_from",
    "topic"
]


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def normalize_dates(series):

    return (
        pd.to_datetime(series, errors="coerce")
        .dt.strftime("%Y-%m-%d")
        .astype("string")
    )


def add_join_keys(data):

    data = data.copy()

    data["_author_key"] = (
        data["author_id"].astype("string").str.strip()
    )

    data["_date_key"] = normalize_dates(data["date"])

    return data


# ============================================================
# 5. LOAD VIDEO INFORMATION
# ============================================================

print("\nLoading video information...")

videos = load_dataset(
    DATASET_NAME,
    "videos",
    split="train"
).to_pandas()

required_video_columns = [
    "video_id",
    "author_id"
] + VIDEO_FEATURES

missing_columns = [
    col for col in required_video_columns
    if col not in videos.columns
]

if missing_columns:

    raise ValueError(
        f"Missing video columns: {missing_columns}"
    )

videos = videos[required_video_columns].copy()

print("Total videos:", len(videos))

print(
    "Unique video IDs:",
    videos["video_id"].nunique()
)

if videos["video_id"].duplicated().any():

    raise ValueError(
        "Duplicate video IDs found in videos dataset."
    )


# ============================================================
# 6. LOAD CREATOR DAILY INFORMATION
# ============================================================

print("\nLoading creator_daily...")

creators = load_dataset(
    DATASET_NAME,
    "creator_daily",
    split="train"
).to_pandas()

print("Creator dataset shape:", creators.shape)

creator_feature_columns = [
    col for col in creators.columns
    if col not in ["author_id", "date"]
]

if not creator_feature_columns:

    raise ValueError(
        "No creator features were found."
    )

creators = add_join_keys(creators)


# Check duplicate creator-date keys

duplicate_creator_keys = creators.duplicated(
    subset=["_author_key", "_date_key"]
).sum()

print(
    "Duplicate creator-date keys:",
    duplicate_creator_keys
)

if duplicate_creator_keys > 0:

    raise ValueError(
        "Duplicate creator-date records found."
    )


# Rename creator features

creator_rename = {
    col: (
        "day0_followers" if col == "follower_count"
        else f"day0_{col}"
    )
    for col in creator_feature_columns
}

creators = creators[
    ["_author_key", "_date_key"] + creator_feature_columns
].rename(columns=creator_rename)


# ============================================================
# 7. READ ENGAGEMENT DATA IN BATCHES
# ============================================================

print("\nReading merged engagement dataset...")

parquet_file = pq.ParquetFile(MERGED_FILE)

required_columns = [
    "video_id",
    "author_id",
    "date",
    "days_since_post",
    "play_count"
]

available_columns = parquet_file.schema.names

missing_columns = [
    col for col in required_columns
    if col not in available_columns
]

if missing_columns:

    raise ValueError(
        f"Missing merged columns: {missing_columns}"
    )


day0_parts = []
day7_parts = []

total_rows = 0


for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=required_columns
):

    batch_df = batch.to_pandas()

    total_rows += len(batch_df)

    # Extract Day 0 records

    day0 = batch_df[
        batch_df["days_since_post"] == 0
    ][
        ["video_id", "author_id", "date"]
    ].copy()

    if not day0.empty:

        day0 = add_join_keys(day0)

        day0_parts.append(
            day0[
                ["video_id", "_author_key", "_date_key"]
            ]
        )


    # Extract Day 7 views independently

    day7 = batch_df[
        batch_df["days_since_post"] == 7
    ][
        ["video_id", "play_count"]
    ].copy()

    if not day7.empty:

        day7_parts.append(day7)


    if total_rows % 500000 < BATCH_SIZE:

        print("Rows processed:", total_rows)


# ============================================================
# 8. COMBINE DAY 0 AND DAY 7 RECORDS
# ============================================================

print("\nCombining Day 0 and Day 7 records...")

if not day0_parts or not day7_parts:

    raise ValueError(
        "Day 0 or Day 7 records were not found."
    )

day0_data = pd.concat(
    day0_parts,
    ignore_index=True
)

day7_data = pd.concat(
    day7_parts,
    ignore_index=True
)


# Check duplicate records

if day0_data["video_id"].duplicated().any():

    raise ValueError(
        "Duplicate Day 0 video records found."
    )

if day7_data["video_id"].duplicated().any():

    raise ValueError(
        "Duplicate Day 7 video records found."
    )


# Rename target

day7_data = day7_data.rename(
    columns={"play_count": TARGET_COLUMN}
)

print("Day 0 records:", len(day0_data))
print("Day 7 records:", len(day7_data))


# ============================================================
# 9. ADD CREATOR FEATURES TO DAY 0 RECORDS
# ============================================================

print("\nAdding Day 0 creator features...")

day0_data = day0_data.merge(
    creators,
    on=["_author_key", "_date_key"],
    how="left",
    validate="many_to_one"
)

print("Day 0 records after creator merge:", len(day0_data))


# Remove temporary columns

day0_data = day0_data.drop(
    columns=["_author_key", "_date_key"]
)


# ============================================================
# 10. CREATE COMPLETE ML DATASET
# ============================================================

print("\nCombining video, creator and target information...")

ml_data = videos.merge(
    day0_data,
    on="video_id",
    how="inner",
    validate="one_to_one"
)

ml_data = ml_data.merge(
    day7_data,
    on="video_id",
    how="inner",
    validate="one_to_one"
)

print("Combined dataset shape:", ml_data.shape)


# ============================================================
# 11. CLEAN INVALID TARGET VALUES
# ============================================================

print("\nCleaning target values...")

before_cleaning = len(ml_data)

ml_data[TARGET_COLUMN] = pd.to_numeric(
    ml_data[TARGET_COLUMN],
    errors="coerce"
)

# The target must exist because we cannot train
# a supervised model without the correct answer.

ml_data = ml_data.dropna(
    subset=[TARGET_COLUMN]
)

# Remove impossible negative view counts

ml_data = ml_data[
    ml_data[TARGET_COLUMN] >= 0
].copy()

removed_rows = before_cleaning - len(ml_data)

print("Rows before cleaning:", before_cleaning)
print("Rows removed:", removed_rows)
print("Final videos:", len(ml_data))


# ============================================================
# 12. CHECK AND SAVE THE ML DATASET
# ============================================================

print("\nChecking final ML dataset...")

print("Dataset shape:", ml_data.shape)

print("\nMissing values:")

print(
    ml_data.isnull().sum()
    .sort_values(ascending=False)
    .to_string()
)

print(
    "\nDuplicate video IDs:",
    ml_data["video_id"].duplicated().sum()
)

print("\nTarget statistics:")

print(ml_data[TARGET_COLUMN].describe())


# Save dataset

DATASET_PATH = os.path.join(
    OUTPUT_FOLDER,
    "tiktok_ml_dataset.parquet"
)

ml_data.to_parquet(
    DATASET_PATH,
    index=False
)

print("\nML dataset saved:")
print(DATASET_PATH)


# ============================================================
# 13. DEFINE FEATURES AND TARGET
# ============================================================

print("\nPreparing features and target...")

# Remove IDs and the completely missing creator feature

columns_to_drop = [
    "video_id",
    "author_id",
    "day0_enterprise_verified"
]

df = ml_data.drop(
    columns=columns_to_drop,
    errors="ignore"
).copy()


# Target

y_original = pd.to_numeric(
    df[TARGET_COLUMN],
    errors="coerce"
)

# Log transformation

y = np.log1p(y_original)


# Features

X = df.drop(
    columns=[TARGET_COLUMN]
).copy()


# Keep only the selected features that exist

numeric_features = [
    col for col in numeric_features
    if col in X.columns
]

categorical_features = [
    col for col in categorical_features
    if col in X.columns
]


# Check that all selected columns exist

selected_features = (
    numeric_features + categorical_features
)

if not selected_features:

    raise ValueError(
        "No valid ML features were found."
    )

X = X[selected_features].copy()


# Convert numerical columns

for column in numeric_features:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

# Convert categorical columns to consistent strings.
# Keep missing values as NaN so the imputer can replace them.

for column in categorical_features:

    X[column] = X[column].apply(
        lambda value: str(value) if pd.notna(value) else np.nan
    )



print("\nNumerical features:")
print(numeric_features)

print("\nCategorical features:")

print(categorical_features)

print("\nTotal selected features:", X.shape[1])


# ============================================================
# 14. TRAIN / TEST SPLIT
# ============================================================

print("\nSplitting data...")

indices = np.arange(len(X))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42
)

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()

y_train_original = y_original.iloc[train_indices].copy()
y_test_original = y_original.iloc[test_indices].copy()


print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# ============================================================
# 15. PREPROCESSING PIPELINES
# ============================================================

# Numerical features:
# Replace missing values with the median.

numeric_pipeline = Pipeline(steps=[

    (
        "imputer",
        SimpleImputer(strategy="median")
    )

])


# Categorical features:
# 1. Replace missing values with "Missing".
# 2. Apply Ordinal Encoding.

categorical_pipeline = Pipeline(steps=[

    (
        "imputer",
        SimpleImputer(
            strategy="constant",
            fill_value="Missing"
        )
    ),

    (
        "encoder",
        OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
    )

])


# Combine both pipelines

preprocessor = ColumnTransformer(
    transformers=[

        (
            "num",
            numeric_pipeline,
            numeric_features
        ),

        (
            "cat",
            categorical_pipeline,
            categorical_features
        )

    ],

    remainder="drop"
)


# ============================================================
# 16. FIT PREPROCESSING ON TRAINING DATA
# ============================================================

print("\nFitting preprocessing pipeline...")

X_train_processed = preprocessor.fit_transform(
    X_train
)

# Apply the already-fitted preprocessing to test data

X_test_processed = preprocessor.transform(
    X_test
)


X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32
)


# ============================================================
# 17. SAVE PREPROCESSOR AND PREPARED DATA
# ============================================================

print("\nSaving prepared data...")

# Save preprocessing pipeline

joblib.dump(
    preprocessor,
    os.path.join(
        PREPARATION_FOLDER,
        "preprocessor.joblib"
    )
)


# Save raw train/test features.
# These are important for proper cross-validation later.

X_train.to_parquet(
    os.path.join(
        PREPARATION_FOLDER,
        "X_train_raw.parquet"
    ),
    index=False
)

X_test.to_parquet(
    os.path.join(
        PREPARATION_FOLDER,
        "X_test_raw.parquet"
    ),
    index=False
)


# Save prepared numerical arrays

feature_names = preprocessor.get_feature_names_out()

np.savez_compressed(

    os.path.join(
        PREPARATION_FOLDER,
        "prepared_ml_data.npz"
    ),

    X_train=X_train_processed,
    X_test=X_test_processed,

    y_train=y_train.to_numpy(dtype=np.float32),
    y_test=y_test.to_numpy(dtype=np.float32),

    y_train_original=y_train_original.to_numpy(),
    y_test_original=y_test_original.to_numpy(),

    feature_names=feature_names

)


# Save target values separately

pd.DataFrame({
    "y_train_log": y_train.to_numpy(),
    "y_train_original": y_train_original.to_numpy()
}).to_csv(
    os.path.join(
        PREPARATION_FOLDER,
        "y_train.csv"
    ),
    index=False
)

pd.DataFrame({
    "y_test_log": y_test.to_numpy(),
    "y_test_original": y_test_original.to_numpy()
}).to_csv(
    os.path.join(
        PREPARATION_FOLDER,
        "y_test.csv"
    ),
    index=False
)


# Save split information

split_info = pd.DataFrame({

    "row_index": np.concatenate([
        train_indices,
        test_indices
    ]),

    "split": (
        ["train"] * len(train_indices)
        + ["test"] * len(test_indices)
    )

})

split_info.to_csv(
    os.path.join(
        PREPARATION_FOLDER,
        "split_information.csv"
    ),
    index=False
)


# ============================================================
# 18. FINAL REPORT
# ============================================================

print("\n" + "=" * 60)

print("TIKTOK ML DATA PREPARATION COMPLETED")

print("=" * 60)

print("\nOriginal ML dataset:", ml_data.shape)

print("Selected features:", X.shape[1])

print("Training X:", X_train_processed.shape)

print("Testing X:", X_test_processed.shape)

print("Training Y:", y_train.shape)

print("Testing Y:", y_test.shape)

print("\nTarget: day7_views")

print("Target transformation: log1p(day7_views)")

print("\nNumerical missing values: Median Imputation")

print('Categorical missing values: "Missing"')

print("Categorical encoding: Ordinal Encoding")

print("\nSaved files:")

print("- tiktok_ml_dataset.parquet")

print("- preprocessor.joblib")

print("- prepared_ml_data.npz")

print("- X_train_raw.parquet")

print("- X_test_raw.parquet")

print("- y_train.csv")

print("- y_test.csv")

print("- split_information.csv")

print("\nAll files saved successfully!")

print("=" * 60)
