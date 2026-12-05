# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 23:20:50 2026

@author: COMPUMARTS
"""


import os
import pandas as pd

# Folder containing the analysis results
FOLDER = r"D:/TikTok AI Project/07_video_features_results"

# Files we need to review
files = {
    "Duration": "02_duration_analysis.csv",
    "Topics": "03_topic_analysis.csv",
    "Hashtag Count": "04_hashtag_count_analysis.csv",
    "Music Sources": "06_music_source_analysis.csv",
    "Posting Hours": "08_posting_hour_analysis.csv",
    "Posting Days": "09_posting_day_analysis.csv",
    "Language": "10_language_analysis.csv",
    "Text Correlations": "11_text_feature_correlations.csv",
    "Numeric Correlations": "12_numeric_feature_correlations.csv",
    "Summary": "13_analysis_summary.csv"
}

output_file = os.path.join(
    FOLDER,
    "TikTok_Analysis_Review.xlsx"
)

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:

    for sheet_name, filename in files.items():

        path = os.path.join(FOLDER, filename)

        if os.path.exists(path):

            data = pd.read_csv(path)

            data.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )

            print("Added:", filename)

        else:
            print("MISSING FILE:", filename)

print("\nExcel review file created successfully:")
print(output_file)
