# make_dataset.py

import os
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from preprocess import clean_text

# ================== CONFIGURATION ==================
# The raw text data lives inside data.zip.POSTaqgging/data/<author>/
# Each author subfolder contains .txt files of their works.
# If you have a different data folder, change DATA_ROOT below.
DATA_ROOT_CANDIDATES = [
    "data_ocean",                       # original expected path
    os.path.join("data.zip.POSTaqgging", "data"),  # actual path in this repo
    "data",                             # fallback
]

DATA_ROOT = None
for candidate in DATA_ROOT_CANDIDATES:
    if os.path.isdir(candidate):
        DATA_ROOT = candidate
        break

if DATA_ROOT is None:
    print("ERROR: Could not find the data directory.")
    print("Looked in:", DATA_ROOT_CANDIDATES)
    print("Please place author folders (each containing .txt files) in one of the above paths.")
    exit(1)

print(f"Using data from: {DATA_ROOT}")

OUTPUT_DIR = "dataset"

CHUNK_SIZE = 300
MIN_WORDS = 120

texts = []
labels = []

for author in os.listdir(DATA_ROOT):
    author_path = os.path.join(DATA_ROOT, author)

    if os.path.isdir(author_path):
        print(f"Processing author: {author}")

        for file in os.listdir(author_path):
            if file.endswith(".txt"):
                file_path = os.path.join(author_path, file)

                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read().strip()

                    # Clean text first
                    content = clean_text(content)

                    words = content.split()

                    # Create chunks
                    for i in range(0, len(words), CHUNK_SIZE):
                        chunk_words = words[i:i + CHUNK_SIZE]

                        if len(chunk_words) >= MIN_WORDS:
                            chunk = " ".join(chunk_words)
                            texts.append(chunk)
                            labels.append(author.lower())

                except Exception as e:
                    print(f"Error reading {file_path}: {e}")

print(f"\nTotal samples created: {len(texts)}")

if len(texts) == 0:
    print("ERROR: No text samples were created. Check your data directory.")
    exit(1)

# Check we have at least 2 classes
unique_labels = set(labels)
if len(unique_labels) < 2:
    print(f"ERROR: Need at least 2 authors/classes, found {len(unique_labels)}: {unique_labels}")
    exit(1)

# Shuffle before split
combined = list(zip(texts, labels))
random.shuffle(combined)
texts, labels = zip(*combined)

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Check if stratified split is possible (need at least 2 samples per class)
label_counts = df["label"].value_counts()
min_count = label_counts.min()

if min_count < 2:
    print(f"Warning: Some authors have only {min_count} sample(s). Using non-stratified split.")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
else:
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

train_df.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)

print("\n[DONE] Dataset created in /dataset folder")
print(f"   Train samples: {len(train_df)}")
print(f"   Test samples:  {len(test_df)}")
print("\nSamples per author (train set):")
print(train_df["label"].value_counts())