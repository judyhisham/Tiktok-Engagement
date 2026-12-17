# ==========================================
# TIKTOK AI PROJECT - STEP 12b (FAST, for Google Colab / Kaggle GPU)
# Same outputs as the local script:
#   desc_embeddings.npy, summary_embeddings.npy, mixed_embeddings.npy, video_ids.csv
# Row order = tiktok_ml_dataset.parquet
# ==========================================

import os, time
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

# ------------------------------------------
# 1. SETTINGS (Colab paths)
# ------------------------------------------
DATASET_NAME = "lingbow/tiktok-video-engagement-200k"
ML_DATASET = "/content/tiktok_ml_dataset.parquet"   # upload this file to Colab
OUT = "/content/text_embeddings"
os.makedirs(OUT, exist_ok=True)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_CHARS = 2000
BATCH = 256

assert torch.cuda.is_available(), "No GPU! Runtime > Change runtime type > T4 GPU"
print("GPU:", torch.cuda.get_device_name(0))
t0 = time.time()

# ------------------------------------------
# 2. LOAD + ALIGN TEXT TO THE ML DATASET ORDER
# ------------------------------------------
ml = pd.read_parquet(ML_DATASET, columns=["video_id"])
ml["video_id"] = ml["video_id"].astype(str)

videos = load_dataset(DATASET_NAME, "videos", split="train").to_pandas()
videos = videos[["video_id", "desc", "gpt_summary"]].copy()
videos["video_id"] = videos["video_id"].astype(str)
videos = videos.drop_duplicates("video_id")

df = ml.merge(videos, on="video_id", how="left")
assert len(df) == len(ml), "Row count changed!"
print("Rows:", len(df), f"| {(time.time()-t0)/60:.1f} min")

# ------------------------------------------
# 3. MODEL (half precision = faster on GPU)
# ------------------------------------------
model = SentenceTransformer(MODEL_NAME, device="cuda")
model.half()

def encode_column(series, name):
    texts = (series.fillna("").astype(str)
             .str.slice(0, MAX_CHARS).str.strip().to_numpy())
    uniq, inverse = np.unique(texts, return_inverse=True)   # encode each text once
    print(f"{name}: {len(texts)} rows -> {len(uniq)} unique texts")
    emb = model.encode(uniq.tolist(), batch_size=BATCH, show_progress_bar=True,
                       convert_to_numpy=True).astype(np.float32)
    print(f"{name} done | {(time.time()-t0)/60:.1f} min")
    return emb[inverse]

desc_emb = encode_column(df["desc"], "desc")
summary_emb = encode_column(df["gpt_summary"], "summary")
mixed_emb = np.hstack([desc_emb, summary_emb]).astype(np.float32)

# ------------------------------------------
# 4. SAVE
# ------------------------------------------
np.save(f"{OUT}/desc_embeddings.npy", desc_emb)
np.save(f"{OUT}/summary_embeddings.npy", summary_emb)
np.save(f"{OUT}/mixed_embeddings.npy", mixed_emb)
df[["video_id"]].to_csv(f"{OUT}/video_ids.csv", index=False)

print("Shapes:", desc_emb.shape, summary_emb.shape, mixed_emb.shape)
print(f"DONE in {(time.time()-t0)/60:.1f} min")

