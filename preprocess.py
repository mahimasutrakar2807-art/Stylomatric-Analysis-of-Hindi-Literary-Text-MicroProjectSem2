# preprocess.py

import re
import os


def clean_text(text):
    """
    Basic text normalization for stylometry.
    Works safely for Hindi + English text.
    """
    text = text.lower()

    # remove numbers
    text = re.sub(r'\d+', ' ', text)

    # remove punctuation but keep Hindi characters
    text = re.sub(r'[^\w\s\u0900-\u097F]', ' ', text)

    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def load_all_text(data_dir="data"):
    """
    Load all .txt files from the given directory (recursively).
    Returns a list of strings, one per file.
    """
    texts = []

    if not os.path.isdir(data_dir):
        print(f"Warning: Directory '{data_dir}' does not exist.")
        return texts

    for root, dirs, files in os.walk(data_dir):
        for fname in sorted(files):
            if fname.endswith(".txt"):
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read().strip()
                    if content:
                        texts.append(content)
                except Exception as e:
                    print(f"Error reading {fpath}: {e}")

    return texts


def split_sentences(text):
    """
    Split text into sentences.
    Handles Hindi sentence-ending markers (purna viram ।) and
    standard punctuation (. ! ?).
    """
    # Split on Hindi purna viram (।), period, exclamation, question mark
    sentences = re.split(r'[।.!?]+', text)
    # Strip whitespace and filter empty strings
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences