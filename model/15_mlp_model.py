# ==========================================
# TIKTOK AI PROJECT - MLP MODEL (simplified)
# Predicts log1p(day7_views)
# ==========================================

import os, json, joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# ------------------------------------------
# 1. SETTINGS
# ------------------------------------------
BASE_PATH = r"E:\El-Wattaneya\Documents\TikTok AI Project\12_ml_dataset\model_preparation"
SEED = 42
VALIDATION_SIZE = 0.20
EPOCHS = 200
BATCH_SIZE = 256
LEARNING_RATE = 0.001

np.random.seed(SEED)
tf.random.set_seed(SEED)

def path(name):
    return os.path.join(BASE_PATH, name)

# ------------------------------------------
# 2. LOAD DATA (target is already log1p)
# ------------------------------------------
X_train = pd.read_parquet(path("X_train_raw.parquet"))
X_test = pd.read_parquet(path("X_test_raw.parquet"))
y_train = pd.read_csv(path("y_train.csv"))["y_train_log"].to_numpy(dtype=np.float32)
y_test = pd.read_csv(path("y_test.csv"))["y_test_log"].to_numpy(dtype=np.float32)

# Split training data into train part + validation part
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=VALIDATION_SIZE, random_state=SEED
)
print("Train:", X_tr.shape, "| Validation:", X_val.shape, "| Test:", X_test.shape)

# ------------------------------------------
# 3. PREPROCESSING (made for neural networks)
# ------------------------------------------
numeric = ["duration", "hashtag_count", "word_count", "emoji_count",
           "question_count", "speaking_rate", "day0_followers",
           "day0_following_count", "day0_total_favorited", "day0_video_count"]
categorical = ["desc_language", "is_english", "created_by_ai",
               "is_ads", "music_selected_from", "topic"]

# Numbers: fill missing -> log (shrinks huge values) -> scale to mean 0, std 1
num_steps = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ("scale", StandardScaler()),
])

# Categories: fill missing -> one-hot (no fake ordering between categories)
cat_steps = Pipeline([
    ("fill", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.001,
                             sparse_output=False)),
])

preprocessor = ColumnTransformer([("num", num_steps, numeric),
                                  ("cat", cat_steps, categorical)])

# Fit ONLY on the training part, then apply to validation and test
X_tr = preprocessor.fit_transform(X_tr).astype(np.float32)
X_val = preprocessor.transform(X_val).astype(np.float32)
X_test = preprocessor.transform(X_test).astype(np.float32)
print("Processed shapes:", X_tr.shape, X_val.shape, X_test.shape)

# ------------------------------------------
# 4. BUILD + COMPILE MODEL
# ------------------------------------------
model = Sequential([
    Input(shape=(X_tr.shape[1],)),
    Dense(128, activation="relu"), Dropout(0.30),
    Dense(64, activation="relu"),  Dropout(0.20),
    Dense(32, activation="relu"),  Dropout(0.10),
    Dense(1, activation="linear"),
])
model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
              loss="mean_squared_error", metrics=["mae", "mse"])
model.summary()

# ------------------------------------------
# 5. TRAIN (halve the learning rate when stuck, stop early if no progress)
# ------------------------------------------
callbacks = [
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5,
                      min_lr=1e-6, verbose=1),
    EarlyStopping(monitor="val_loss", patience=10,
                  restore_best_weights=True, verbose=1),
]
history = model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                    epochs=EPOCHS, batch_size=BATCH_SIZE,
                    callbacks=callbacks, verbose=1)

# ------------------------------------------
# 6. EVALUATE (log scale)
# ------------------------------------------
def evaluate(X, y):
    pred = model.predict(X, verbose=0).flatten()
    return {"R2": r2_score(y, pred),
            "MAE": mean_absolute_error(y, pred),
            "MSE": mean_squared_error(y, pred)}

results = {"Train": evaluate(X_tr, y_tr),
           "Validation": evaluate(X_val, y_val),
           "Test": evaluate(X_test, y_test)}

for name, metrics in results.items():
    print(f"\n========== {name.upper()} RESULTS - LOG SCALE ==========")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

# ------------------------------------------
# 7. SAVE EVERYTHING
# ------------------------------------------
pd.DataFrame(history.history).to_csv(path("mlp_training_history.csv"), index=False)

pd.DataFrame([{"Dataset": n, **m} for n, m in results.items()]).to_csv(
    path("mlp_train_validation_test_results.csv"), index=False)

plt.figure(figsize=(10, 6))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("MLP Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(path("mlp_training_validation_loss.png"), dpi=300)
plt.show()

model.save(path("mlp_best_model.keras"))
joblib.dump(preprocessor, path("mlp_preprocessor.joblib"))

params = {
    "model": "Multi-Layer Perceptron",
    "hidden_layers": [128, 64, 32],
    "activation": "ReLU",
    "output_activation": "Linear",
    "optimizer": "Adam",
    "initial_learning_rate": LEARNING_RATE,
    "scheduler": "ReduceLROnPlateau",
    "scheduler_monitor": "val_loss",
    "scheduler_factor": 0.5,
    "scheduler_patience": 5,
    "validation_size": VALIDATION_SIZE,
    "early_stopping_patience": 10,
    "dropout_rates": [0.30, 0.20, 0.10],
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "random_state": SEED,
    "target_transformation": "log1p",
    "epochs_completed": len(history.history["loss"]),
    "best_validation_loss": float(min(history.history["val_loss"])),
}
with open(path("mlp_best_parameters.json"), "w") as f:
    json.dump(params, f, indent=4)

print("\nMLP TRAINING COMPLETED! Files saved in:", BASE_PATH)