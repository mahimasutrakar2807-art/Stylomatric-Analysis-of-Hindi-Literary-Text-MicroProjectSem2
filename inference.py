import os
import sys

# ── Check for pos_model before importing pos_tagger ──────────────────
# pos_tagger.py loads the model at import time, so we must check first.
POS_MODEL_DIR = "pos_model"
if not os.path.isdir(POS_MODEL_DIR):
    print("=" * 60)
    print("ERROR: pos_model/ directory not found!")
    print("=" * 60)
    print()
    print("The POS tagger requires a trained MuRIL model saved in")
    print("the 'pos_model/' directory. This model is not included")
    print("in the repository (it's in .gitignore).")
    print()
    print("To fix this, you have two options:")
    print("  1. Train the model using the ACL_POS_Tagger.ipynb notebook")
    print("     and save it to pos_model/")
    print("  2. Download a pre-trained MuRIL model and fine-tune it")
    print()
    print("The pos_model/ folder should contain:")
    print("  - config.json")
    print("  - model.safetensors (or pytorch_model.bin)")
    print("  - tokenizer.json, vocab.txt, etc.")
    sys.exit(1)

from preprocess import load_all_text, split_sentences
from pos_tagger import predict_pos

OUTPUT_FILE = os.environ.get("POS_OUTPUT_FILE", "results/predictions.txt")

output_dir = os.path.dirname(OUTPUT_FILE) or "results"
os.makedirs(output_dir, exist_ok=True)

# ── Choose method from ACL paper ─────────────────────────────────────
# "zero_shot"           → raw prediction, no fix
# "lookback"            → basic look-back fix (paper Section 4.3)
# "lookback_with_score" → best method from paper (+1% F1 over look-back)
METHOD = os.environ.get("POS_METHOD", "lookback_with_score")

# ── Determine data directory ─────────────────────────────────────────
DATA_DIR_CANDIDATES = [
    "data",
    os.path.join("data.zip.POSTaqgging", "data"),
]
DATA_DIR = None
for candidate in DATA_DIR_CANDIDATES:
    if os.path.isdir(candidate):
        DATA_DIR = candidate
        break

if DATA_DIR is None:
    print("ERROR: No data directory found!")
    print("Please create a 'data/' folder with .txt files.")
    sys.exit(1)

print(f"Running inference with method : {METHOD}")
print(f"Reading data from             : {DATA_DIR}")
print(f"Output will be saved to       : {OUTPUT_FILE}\n")

# ── Load all text files from data folder ─────────────────────────────
texts = load_all_text(DATA_DIR)

if not texts:
    print(f"No .txt files found in {DATA_DIR}/ folder.")
    print("Please add Hindi .txt files inside the data/ folder and try again.")
    exit()

total_sentences = 0
total_words     = 0

# ── Run POS tagging ──────────────────────────────────────────────────
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    for text_idx, text in enumerate(texts):

        print(f"Processing file {text_idx + 1} of {len(texts)}...")

        sentences = split_sentences(text)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            # predict POS tags using chosen method
            results = predict_pos(sent, method=METHOD)

            # write word TAB tag per line
            for word, tag in results:
                f.write(f"{word}\t{tag}\n")
                total_words += 1

            # blank line between sentences
            f.write("\n")
            total_sentences += 1

# ── Summary ──────────────────────────────────────────────────────────
print("\nInference completed!")
print(f"Total files processed  : {len(texts)}")
print(f"Total sentences tagged : {total_sentences}")
print(f"Total words tagged     : {total_words}")
print(f"Predictions saved to   : {OUTPUT_FILE}")
