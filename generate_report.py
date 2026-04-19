"""
Stylometric Analysis Project - PDF Report Generator
Generates a comprehensive, professional PDF report of the entire project.
"""

import os
import sys

# ── Check for fpdf2 ──────────────────────────────────────────────────
try:
    from fpdf import FPDF
except ImportError:
    print("Installing fpdf2 for PDF generation...")
    os.system(sys.executable + " -m pip install fpdf2")
    from fpdf import FPDF

import pandas as pd
from datetime import datetime


# ══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════
RESULTS_DIR = "results/20260419_153407"   # latest run
TRAIN_PATH  = "dataset/train.csv"
TEST_PATH   = "dataset/test.csv"
OUTPUT_PDF  = "Stylometric_Analysis_Report.pdf"

# Models & N-grams used
MODELS = ["LogisticRegression", "LinearSVM", "RandomForest", "KNN", "XGBoost"]
NGRAMS = ["Unigram", "Bigram", "Trigram"]

# ══════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

train_df['word_count'] = train_df['text'].apply(lambda x: len(str(x).split()))
test_df['word_count']  = test_df['text'].apply(lambda x: len(str(x).split()))

authors = sorted(train_df['label'].unique())
num_authors = len(authors)

# Build accuracy table from CSV reports
accuracy_data = []
for model in MODELS:
    row = {"Model": model}
    for ngram in NGRAMS:
        csv_path = os.path.join(RESULTS_DIR, "report_{}_{}.csv".format(model, ngram))
        report_df = pd.read_csv(csv_path, index_col=0)
        acc = report_df.loc['accuracy', 'precision']
        row[ngram] = round(acc * 100, 2)
    accuracy_data.append(row)

acc_df = pd.DataFrame(accuracy_data)

# Find best model
best_acc = 0
best_combo = ""
for _, r in acc_df.iterrows():
    for ng in NGRAMS:
        if r[ng] > best_acc:
            best_acc = r[ng]
            best_combo = "{} + {}".format(r['Model'], ng)

# Build detailed per-class reports for top 3
detail_reports = {}
for model in MODELS:
    for ngram in NGRAMS:
        txt_path = os.path.join(RESULTS_DIR, "report_{}_{}.txt".format(model, ngram))
        with open(txt_path, 'r') as f:
            detail_reports["{}_{}".format(model, ngram)] = f.read()


# ══════════════════════════════════════════════════════════════════════
# PDF CLASS
# ══════════════════════════════════════════════════════════════════════
class StylometryReport(FPDF):

    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=25)

    # ── Header ────────────────────────────────────────────────────────
    def header(self):
        if self.page_no() == 1:
            return  # title page has its own header
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, "Stylometric Analysis of Hindi Literary Texts", align="L")
        self.ln(4)
        self.set_draw_color(0, 102, 204)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)

    # ── Footer ────────────────────────────────────────────────────────
    def footer(self):
        self.set_y(-20)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, "Page {}".format(self.page_no()), align="C")

    # ── Title Page ────────────────────────────────────────────────────
    def title_page(self):
        self.add_page()
        self.ln(40)

        # Main title
        self.set_font("Helvetica", "B", 28)
        self.set_text_color(0, 51, 102)
        self.multi_cell(0, 14, "Stylometric Analysis\nof Hindi Literary Texts", align="C")
        self.ln(5)

        # Subtitle
        self.set_font("Helvetica", "", 14)
        self.set_text_color(80, 80, 80)
        self.cell(0, 10, "Author Attribution using Machine Learning & NLP", align="C")
        self.ln(20)

        # Decorative line
        self.set_draw_color(0, 102, 204)
        self.set_line_width(1)
        self.line(60, self.get_y(), 150, self.get_y())
        self.ln(20)

        # Project details
        self.set_font("Helvetica", "", 12)
        self.set_text_color(60, 60, 60)
        self.cell(0, 8, "Project Type: Computational Linguistics / NLP", align="C")
        self.ln(8)
        self.cell(0, 8, "Language: Hindi (Devanagari Script)", align="C")
        self.ln(8)
        self.cell(0, 8, "Report Generated: {}".format(datetime.now().strftime("%B %d, %Y")), align="C")
        self.ln(30)

        # Tech stack
        self.set_font("Helvetica", "I", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "Built with: Python | Scikit-learn | XGBoost | Matplotlib | Pandas", align="C")

    # ── Section heading ───────────────────────────────────────────────
    def section_title(self, num, title):
        self.ln(6)
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(0, 51, 102)
        self.cell(0, 10, "{}. {}".format(num, title))
        self.ln(4)
        self.set_draw_color(0, 102, 204)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)

    # ── Subsection heading ────────────────────────────────────────────
    def sub_section(self, title):
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(51, 51, 51)
        self.cell(0, 8, title)
        self.ln(8)

    # ── Body text ─────────────────────────────────────────────────────
    def body_text(self, text):
        self.set_font("Helvetica", "", 11)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 6, text)
        self.ln(2)

    # ── Bullet point ──────────────────────────────────────────────────
    def bullet(self, text, indent=15):
        self.set_font("Helvetica", "", 11)
        self.set_text_color(40, 40, 40)
        x = self.get_x()
        self.cell(indent)
        self.cell(5, 6, chr(8226))  # bullet character
        self.multi_cell(0, 6, text)
        self.ln(1)

    # ── Bold text label ───────────────────────────────────────────────
    def bold_label(self, label, value):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(40, 40, 40)
        self.cell(55, 7, label + ":")
        self.set_font("Helvetica", "", 11)
        self.cell(0, 7, str(value))
        self.ln(7)

    # ── Table ─────────────────────────────────────────────────────────
    def data_table(self, headers, rows, col_widths=None, highlight_max_col=None):
        if col_widths is None:
            col_widths = [190 // len(headers)] * len(headers)

        # Header row
        self.set_font("Helvetica", "B", 10)
        self.set_fill_color(0, 51, 102)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 8, str(h), border=1, fill=True, align="C")
        self.ln()

        # Find max values per column for highlighting
        max_vals = {}
        if highlight_max_col:
            for ci in highlight_max_col:
                vals = []
                for r in rows:
                    try:
                        vals.append(float(r[ci]))
                    except (ValueError, IndexError):
                        vals.append(-1)
                if vals:
                    max_vals[ci] = max(vals)

        # Data rows
        self.set_font("Helvetica", "", 10)
        for ri, row in enumerate(rows):
            if ri % 2 == 0:
                self.set_fill_color(240, 245, 255)
            else:
                self.set_fill_color(255, 255, 255)

            for ci, val in enumerate(row):
                # Highlight best values
                if ci in max_vals:
                    try:
                        if float(val) == max_vals[ci]:
                            self.set_font("Helvetica", "B", 10)
                            self.set_text_color(0, 128, 0)
                        else:
                            self.set_font("Helvetica", "", 10)
                            self.set_text_color(40, 40, 40)
                    except ValueError:
                        self.set_font("Helvetica", "", 10)
                        self.set_text_color(40, 40, 40)
                else:
                    self.set_font("Helvetica", "", 10)
                    self.set_text_color(40, 40, 40)

                self.cell(col_widths[ci], 7, str(val), border=1, fill=True, align="C")
            self.ln()
        self.set_text_color(40, 40, 40)
        self.ln(4)

    # ── Info box ──────────────────────────────────────────────────────
    def info_box(self, title, text, color=(230, 240, 255)):
        self.set_fill_color(*color)
        self.set_draw_color(0, 102, 204)
        self.set_line_width(0.3)

        y_start = self.get_y()
        self.rect(10, y_start, 190, 20, style="DF")

        self.set_xy(15, y_start + 2)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(0, 51, 102)
        self.cell(0, 7, title)

        self.set_xy(15, y_start + 10)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.cell(0, 7, text)

        self.set_y(y_start + 24)


# ══════════════════════════════════════════════════════════════════════
# BUILD THE REPORT
# ══════════════════════════════════════════════════════════════════════
pdf = StylometryReport()

# ── Title page ────────────────────────────────────────────────────────
pdf.title_page()

# ══════════════════════════════════════════════════════════════════════
# TABLE OF CONTENTS
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title("", "Table of Contents")
toc_items = [
    ("1.", "Introduction & Motivation"),
    ("2.", "Problem Statement"),
    ("3.", "Dataset Description"),
    ("4.", "Project Architecture & File Structure"),
    ("5.", "Methodology"),
    ("6.", "Feature Extraction (N-gram + TF-IDF)"),
    ("7.", "Machine Learning Models"),
    ("8.", "Preprocessing Pipeline"),
    ("9.", "Results & Analysis"),
    ("10.", "Accuracy Comparison Table"),
    ("11.", "Confusion Matrix Analysis"),
    ("12.", "Best Model Discussion"),
    ("13.", "POS Tagging Component"),
    ("14.", "Conclusion"),
    ("15.", "Future Work"),
    ("16.", "References & Technologies"),
]
for num, title in toc_items:
    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(15, 8, num)
    pdf.cell(0, 8, title)
    pdf.ln(8)


# ══════════════════════════════════════════════════════════════════════
# 1. INTRODUCTION
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(1, "Introduction & Motivation")

pdf.body_text(
    "Stylometry is the quantitative study of literary style through computational analysis of "
    "linguistic features in written text. It is based on the premise that every author has a unique, "
    "measurable 'writing fingerprint' - a distinctive combination of vocabulary preferences, sentence "
    "structures, and grammatical patterns that distinguish their work from others."
)

pdf.body_text(
    "This project applies stylometric techniques to Hindi literary texts written in the Devanagari "
    "script. Unlike English, Hindi presents unique challenges for computational analysis due to its "
    "complex morphological structure, agglutinative nature, and relatively fewer NLP resources available."
)

pdf.body_text(
    "The primary motivation behind this project is to demonstrate that machine learning models, when "
    "combined with appropriate text preprocessing and feature extraction techniques, can successfully "
    "identify the authorship of Hindi literary works. This has practical applications in:"
)

pdf.bullet("Digital forensics and plagiarism detection in Hindi literature")
pdf.bullet("Authentication of disputed literary manuscripts")
pdf.bullet("Computational literary studies and digital humanities")
pdf.bullet("Understanding writing style patterns across different Hindi authors")
pdf.bullet("Building a foundation for Hindi NLP research in stylistic analysis")


# ══════════════════════════════════════════════════════════════════════
# 2. PROBLEM STATEMENT
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(2, "Problem Statement")

pdf.body_text(
    "Given a text passage in Hindi, the task is to correctly identify which author wrote it. "
    "This is a multi-class classification problem where:"
)

pdf.bullet("Input: A chunk of Hindi text (~300 words)")
pdf.bullet("Output: The predicted author label (one of {} authors)".format(num_authors))
pdf.bullet("Approach: Extract n-gram features using TF-IDF vectorization and classify using multiple ML models")

pdf.ln(5)
pdf.body_text(
    "The challenge lies in the fact that all five authors belong to the same literary tradition "
    "(modern Hindi literature), making it harder to distinguish their styles compared to authors "
    "from different genres or time periods."
)


# ══════════════════════════════════════════════════════════════════════
# 3. DATASET DESCRIPTION
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(3, "Dataset Description")

pdf.sub_section("3.1 Raw Data Source")
pdf.body_text(
    "The raw data consists of Hindi literary texts from 5 renowned authors of modern Hindi literature. "
    "Each author's works are stored as separate .txt files in the data directory."
)

pdf.ln(2)
pdf.sub_section("3.2 Authors in the Dataset")

# Author table
author_headers = ["#", "Author Name", "Raw Files", "Train Samples", "Test Samples"]
author_rows = []
raw_counts = {
    "agyaya": 10, "jainendra kumar": 9,
    "jaishankar prasad": 11, "munshi premchand": 10,
    "phanishwar nath renu": 10
}
train_counts = train_df['label'].value_counts()
test_counts = test_df['label'].value_counts()

for i, a in enumerate(authors):
    author_rows.append([
        str(i+1),
        a.title(),
        str(raw_counts.get(a, "N/A")),
        str(train_counts.get(a, 0)),
        str(test_counts.get(a, 0))
    ])
author_rows.append(["", "TOTAL", "50", str(len(train_df)), str(len(test_df))])

pdf.data_table(author_headers, author_rows, col_widths=[10, 55, 30, 40, 40])

pdf.sub_section("3.3 Dataset Statistics")
pdf.bold_label("Total samples", len(train_df) + len(test_df))
pdf.bold_label("Training samples", len(train_df))
pdf.bold_label("Testing samples", len(test_df))
pdf.bold_label("Train/Test split", "80% / 20% (stratified)")
pdf.bold_label("Avg words per sample", round(train_df['word_count'].mean(), 1))
pdf.bold_label("Chunk size", "300 words")
pdf.bold_label("Min chunk threshold", "120 words")

pdf.ln(3)
pdf.sub_section("3.4 About the Authors")
pdf.body_text(
    "1. Agyeya (S.H. Vatsyayan) - Pioneer of the 'Nai Kavita' movement, known for modernist experimental prose."
)
pdf.body_text(
    "2. Jainendra Kumar - Prominent psychological novelist, known for introspective writing style."
)
pdf.body_text(
    "3. Jaishankar Prasad - Major Chhayavaad poet and dramatist, known for romantic and idealistic prose."
)
pdf.body_text(
    "4. Munshi Premchand - Father of modern Hindi literature, known for realist fiction and social commentary."
)
pdf.body_text(
    "5. Phanishwar Nath Renu - Regionalist novelist, known for vivid depictions of rural Bihar."
)


# ══════════════════════════════════════════════════════════════════════
# 4. PROJECT ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(4, "Project Architecture & File Structure")

pdf.sub_section("4.1 File Structure")
files_info = [
    ("main.py", "Main training & evaluation pipeline. Trains all model + n-gram combinations, saves reports, confusion matrices, and accuracy comparison chart."),
    ("make_dataset.py", "Reads raw .txt files, cleans text, chunks into ~300 word samples, and creates train/test CSV splits."),
    ("preprocess.py", "Text preprocessing functions: clean_text() for normalization, load_all_text() for file I/O, split_sentences() for sentence segmentation."),
    ("prepare_dataset.py", "Loads CSV data, applies preprocessing, and creates TF-IDF / BoW feature vectors using n-gram vectorizers."),
    ("evaluate.py", "Utility functions for model evaluation and result visualization."),
    ("inference.py", "POS tagging inference script using trained MuRIL transformer model."),
    ("pos_tagger.py", "POS tag prediction with zero-shot, lookback, and lookback-with-score methods."),
    ("lookback.py", "Implementation of look-back correction methods for subword tokenization in POS tagging."),
    ("requirements.txt", "Project dependencies: pandas, scikit-learn, matplotlib, xgboost, etc."),
]

for fname, desc in files_info:
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(0, 51, 102)
    pdf.cell(40, 7, fname)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    pdf.multi_cell(0, 6, desc)
    pdf.ln(2)

pdf.sub_section("4.2 Directory Structure")
pdf.set_font("Courier", "", 10)
pdf.set_text_color(40, 40, 40)
dir_text = (
    "stylomatric-analysis-main/\n"
    "  main.py                   # Entry point\n"
    "  make_dataset.py           # Dataset creator\n"
    "  preprocess.py             # Text cleaning\n"
    "  prepare_dataset.py        # Feature extraction\n"
    "  evaluate.py               # Evaluation utils\n"
    "  inference.py              # POS inference\n"
    "  pos_tagger.py             # POS model\n"
    "  lookback.py               # Subword correction\n"
    "  requirements.txt          # Dependencies\n"
    "  dataset/\n"
    "    train.csv               # 476 training samples\n"
    "    test.csv                # 120 testing samples\n"
    "  data.zip.POSTaqgging/\n"
    "    data/                   # Raw author texts\n"
    "      agyaya/               # 10 files\n"
    "      jainendra kumar/      # 9 files\n"
    "      jaishankar prasad/    # 11 files\n"
    "      munshi premchand/     # 10 files\n"
    "      Phanishwar Nath Renu/ # 10 files\n"
    "  results/                  # Output directory\n"
    "    YYYYMMDD_HHMMSS/        # Timestamped runs\n"
)
pdf.multi_cell(0, 5, dir_text)
pdf.set_font("Helvetica", "", 11)


# ══════════════════════════════════════════════════════════════════════
# 5. METHODOLOGY
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(5, "Methodology")

pdf.body_text("The project follows a systematic machine learning pipeline:")
pdf.ln(2)

steps = [
    ("Step 1: Data Collection", "Hindi literary texts from 5 renowned authors are collected and organized into author-specific folders. Each author has 9-11 text files of their literary works."),
    ("Step 2: Text Preprocessing", "Raw text is cleaned using the preprocess.py module: converted to lowercase, numbers removed, punctuation removed (preserving Hindi Unicode characters U+0900-U+097F), and extra whitespace normalized."),
    ("Step 3: Chunking", "Each cleaned text file is divided into chunks of ~300 words with a minimum threshold of 120 words. This creates uniform-sized samples for fair comparison across authors."),
    ("Step 4: Train/Test Split", "The chunked data is split into 80% training (476 samples) and 20% testing (120 samples) using stratified sampling to maintain author distribution."),
    ("Step 5: Feature Extraction", "TF-IDF (Term Frequency-Inverse Document Frequency) vectorization is applied with three n-gram configurations: Unigram (1,1), Bigram (1,2), and Trigram (1,3)."),
    ("Step 6: Model Training", "Five different classification models are trained on each n-gram feature set, producing 15 model+feature combinations."),
    ("Step 7: Evaluation", "Each model is evaluated using accuracy, precision, recall, F1-score, and confusion matrices on the held-out test set."),
]

for title, desc in steps:
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(0, 102, 153)
    pdf.cell(0, 7, title)
    pdf.ln(7)
    pdf.body_text(desc)
    pdf.ln(1)


# ══════════════════════════════════════════════════════════════════════
# 6. FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(6, "Feature Extraction (N-gram + TF-IDF)")

pdf.sub_section("6.1 What are N-grams?")
pdf.body_text(
    "N-grams are contiguous sequences of N items (words) from a given text. They capture "
    "local word patterns and co-occurrences that are characteristic of an author's style."
)

pdf.bullet("Unigram (n=1): Individual words. Captures vocabulary preference.")
pdf.bullet("Bigram (n=1,2): Single words + word pairs. Captures phrase patterns.")
pdf.bullet("Trigram (n=1,3): Single words + pairs + triplets. Captures longer syntactic patterns.")

pdf.ln(3)
pdf.sub_section("6.2 TF-IDF Vectorization")
pdf.body_text(
    "TF-IDF (Term Frequency-Inverse Document Frequency) assigns weights to n-grams based on "
    "how important they are to a document relative to the entire corpus. Words that appear "
    "frequently in one author's text but rarely in others receive higher weights, making them "
    "more useful for distinguishing authorship."
)

pdf.body_text("TF-IDF = TF(t,d) x IDF(t,D)")
pdf.bullet("TF(t,d) = frequency of term t in document d")
pdf.bullet("IDF(t,D) = log(N / df(t)), where N = total documents, df(t) = documents containing t")

pdf.ln(3)
pdf.sub_section("6.3 Vocabulary Statistics")
vocab_headers = ["N-gram Type", "N-gram Range", "Vocabulary Size"]
vocab_rows = []
for ng in NGRAMS:
    vpath = os.path.join(RESULTS_DIR, "vocabulary_{}.txt".format(ng))
    with open(vpath, 'r', encoding='utf-8') as f:
        vcount = sum(1 for _ in f)
    rng = {"Unigram": "(1,1)", "Bigram": "(1,2)", "Trigram": "(1,3)"}[ng]
    vocab_rows.append([ng, rng, "{:,}".format(vcount)])

pdf.data_table(vocab_headers, vocab_rows, col_widths=[50, 45, 60])


# ══════════════════════════════════════════════════════════════════════
# 7. MACHINE LEARNING MODELS
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(7, "Machine Learning Models Used")

model_descs = [
    ("Logistic Regression", "A linear classifier that models the probability of class membership using the logistic function. It works well with high-dimensional sparse features like TF-IDF vectors. Configured with max_iter=300 for convergence."),
    ("Linear SVM (Support Vector Machine)", "Finds the optimal hyperplane that maximally separates classes in feature space. LinearSVC is used for computational efficiency with large feature vectors. Known for strong performance on text classification tasks."),
    ("Random Forest", "An ensemble of decision trees that reduces overfitting through bagging (bootstrap aggregation). Each tree votes on the class and majority wins. Works well with diverse features but may struggle with very high-dimensional sparse data."),
    ("K-Nearest Neighbors (KNN)", "A non-parametric algorithm that classifies samples based on the majority class among the K closest training examples. Uses distance metrics in the TF-IDF feature space. Simple but effective for stylometric patterns."),
    ("XGBoost (Extreme Gradient Boosting)", "A gradient boosting framework that builds an ensemble of weak decision trees sequentially. Each new tree corrects errors of previous ones. Configured with logloss evaluation metric for multi-class classification."),
]

for name, desc in model_descs:
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 51, 102)
    pdf.cell(0, 8, name)
    pdf.ln(8)
    pdf.body_text(desc)
    pdf.ln(3)


# ══════════════════════════════════════════════════════════════════════
# 8. PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(8, "Preprocessing Pipeline")

pdf.body_text(
    "The preprocessing pipeline is implemented in preprocess.py and is specifically designed "
    "to handle Hindi (Devanagari) text while preserving stylistic features important for "
    "author attribution."
)

pdf.ln(3)
pdf.sub_section("8.1 Text Cleaning Steps")

cleaning_steps = [
    ("Lowercase Conversion", "All text is converted to lowercase to normalize case variations."),
    ("Number Removal", r"All digits are replaced with spaces using regex pattern \d+"),
    ("Punctuation Removal", "Special characters are removed while preserving Hindi Devanagari characters (Unicode range U+0900-U+097F) and standard alphanumeric characters."),
    ("Whitespace Normalization", "Multiple consecutive spaces are collapsed into a single space, and leading/trailing whitespace is stripped."),
]

for title, desc in cleaning_steps:
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, title)
    pdf.ln(7)
    pdf.body_text(desc)

pdf.ln(3)
pdf.sub_section("8.2 Sentence Splitting")
pdf.body_text(
    "For the POS tagging component, text is split into sentences using Hindi purna viram "
    "(full stop) character, along with standard punctuation marks (., !, ?)."
)

pdf.ln(3)
pdf.sub_section("8.3 Chunking Strategy")
pdf.body_text(
    "During dataset creation, each text file is divided into chunks of 300 words. "
    "Only chunks with at least 120 words are retained to ensure sufficient text for "
    "meaningful feature extraction. This approach normalizes sample length across "
    "different authors and works."
)


# ══════════════════════════════════════════════════════════════════════
# 9. RESULTS & ANALYSIS
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(9, "Results & Analysis")

pdf.body_text(
    "All 5 models were trained and evaluated with 3 different n-gram settings, "
    "resulting in 15 total experiments. Below is a comprehensive analysis of the results."
)

pdf.ln(3)
pdf.sub_section("9.1 Detailed Classification Reports")

# Print detailed reports for all combos
for model in MODELS:
    for ngram in NGRAMS:
        key = "{}_{}".format(model, ngram)
        report_text = detail_reports[key]

        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(0, 102, 153)

        # Check if we need a new page
        if pdf.get_y() > 220:
            pdf.add_page()

        pdf.cell(0, 7, "{} + {}".format(model.replace("_", " "), ngram))
        pdf.ln(8)

        # Parse the report into a table
        lines = report_text.strip().split('\n')
        report_rows = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 5 and parts[-1].replace('.', '').isdigit():
                # This is a data row
                support = parts[-1]
                f1 = parts[-2]
                recall = parts[-3]
                precision = parts[-4]
                name = ' '.join(parts[:-4])
                report_rows.append([name.title(), precision, recall, f1, support])

        if report_rows:
            r_headers = ["Class", "Precision", "Recall", "F1-Score", "Support"]
            pdf.data_table(r_headers, report_rows, col_widths=[55, 30, 30, 30, 30])


# ══════════════════════════════════════════════════════════════════════
# 10. ACCURACY COMPARISON
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(10, "Accuracy Comparison Table")

pdf.body_text(
    "The table below summarizes the accuracy (%) of each model across all three n-gram settings. "
    "The highest accuracy in each column is highlighted in green bold."
)
pdf.ln(3)

acc_headers = ["Model", "Unigram (%)", "Bigram (%)", "Trigram (%)"]
acc_rows = []
for _, r in acc_df.iterrows():
    acc_rows.append([r['Model'], str(r['Unigram']), str(r['Bigram']), str(r['Trigram'])])

pdf.data_table(acc_headers, acc_rows, col_widths=[55, 40, 42, 42], highlight_max_col=[1, 2, 3])

pdf.ln(3)
pdf.info_box(
    "Best Result",
    "{} achieved the highest accuracy of {:.2f}%".format(best_combo, best_acc),
    color=(220, 255, 220)
)

pdf.ln(5)
pdf.sub_section("10.1 Key Observations")
pdf.bullet("Linear SVM consistently achieves the highest or near-highest accuracy across all n-gram settings.")
pdf.bullet("Bigram features (1,2) generally outperform pure unigrams for most models, suggesting word pairs capture important stylistic patterns.")
pdf.bullet("Random Forest and XGBoost show declining performance with higher n-grams, likely due to feature sparsity in high-dimensional trigram space.")
pdf.bullet("KNN shows robust performance across all n-gram types, suggesting stylistic patterns are well-captured by distance-based similarity.")
pdf.bullet("Logistic Regression performs excellently with unigrams but degrades with trigrams, indicating potential overfitting with very large feature spaces.")

# ── Accuracy Comparison Chart ─────────────────────────────────────────
acc_img = os.path.join(RESULTS_DIR, "accuracy_comparison.png")
if os.path.exists(acc_img):
    pdf.add_page()
    pdf.sub_section("10.2 Accuracy Comparison Chart")
    pdf.image(acc_img, x=10, w=190)


# ══════════════════════════════════════════════════════════════════════
# 11. CONFUSION MATRICES
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(11, "Confusion Matrix Analysis")

pdf.body_text(
    "Confusion matrices visualize the classification performance for each model-ngram combination. "
    "The diagonal elements represent correct predictions, while off-diagonal elements show "
    "misclassifications between authors. Below are the confusion matrices for the top-performing "
    "configurations."
)

# Show confusion matrices for top models
top_combos = [
    ("LinearSVM", "Bigram", "Best overall - 92.5%"),
    ("LogisticRegression", "Unigram", "Joint 2nd - 90.83%"),
    ("LinearSVM", "Unigram", "Joint 2nd - 90.83%"),
    ("LinearSVM", "Trigram", "Strong trigram - 90.83%"),
    ("KNN", "Trigram", "Best KNN - 84.17%"),
    ("RandomForest", "Unigram", "Best RF - 75.0%"),
]

for model, ngram, desc in top_combos:
    img_name = "confusion_matrix_{}_{}.png".format(model, ngram)
    img_path = os.path.join(RESULTS_DIR, img_name)
    if os.path.exists(img_path):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(0, 51, 102)
        pdf.cell(0, 8, "{} + {} ({})".format(model, ngram, desc))
        pdf.ln(10)
        pdf.image(img_path, x=25, w=160)


# ══════════════════════════════════════════════════════════════════════
# 12. BEST MODEL DISCUSSION
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(12, "Best Model Discussion")

pdf.info_box(
    "Winner: Linear SVM + Bigram TF-IDF",
    "Accuracy: 92.5% | Macro F1: 0.93 | Weighted F1: 0.93",
    color=(220, 255, 220)
)

pdf.ln(5)
pdf.body_text(
    "The Linear SVM model with Bigram (1,2) TF-IDF features achieved the best performance "
    "with 92.5% accuracy on the test set. This result is significant for several reasons:"
)

pdf.ln(2)
pdf.bullet("SVM is known to excel in high-dimensional text classification because it finds the maximum margin hyperplane, which generalizes well even with many features.")
pdf.bullet("Bigram features capture two-word phrases that reflect authorial style (common word collocations, habitual phrases) while keeping the feature space manageable.")
pdf.bullet("The model achieved high precision (0.81-1.00) and recall (0.88-1.00) across all five authors, indicating consistent performance without significant author bias.")
pdf.bullet("Agyeya's texts were easiest to classify (100% recall), likely due to his distinctly modernist experimental writing style.")
pdf.bullet("The model shows near-perfect precision for Jaishankar Prasad (1.00) and Phanishwar Nath Renu (1.00), meaning predictions for these authors are highly reliable.")

pdf.ln(3)
pdf.sub_section("12.1 Per-Author Performance (Best Model)")

best_headers = ["Author", "Precision", "Recall", "F1-Score", "Support"]
best_rows = [
    ["Agyeya", "0.81", "1.00", "0.90", "30"],
    ["Jainendra Kumar", "0.94", "0.89", "0.91", "18"],
    ["Jaishankar Prasad", "1.00", "0.88", "0.94", "25"],
    ["Munshi Premchand", "0.96", "0.96", "0.96", "23"],
    ["Phanishwar Nath Renu", "1.00", "0.88", "0.93", "24"],
]
pdf.data_table(best_headers, best_rows, col_widths=[50, 30, 28, 28, 28])

pdf.sub_section("12.2 Why SVM Outperforms Others")
pdf.body_text(
    "Linear SVM outperforms other models primarily because: (1) It handles high-dimensional sparse "
    "TF-IDF features naturally without dimensionality reduction. (2) The maximum margin objective "
    "provides good generalization even with limited training data per class. (3) Linear kernels "
    "are well-suited for text classification where the data is often linearly separable in "
    "high-dimensional space."
)


# ══════════════════════════════════════════════════════════════════════
# 13. POS TAGGING COMPONENT
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(13, "POS Tagging Component")

pdf.body_text(
    "In addition to the author attribution pipeline, this project includes a Part-of-Speech (POS) "
    "tagging module based on the MuRIL (Multilingual Representations for Indian Languages) "
    "transformer model. This component is documented in the ACL_POS_Tagger.ipynb notebook."
)

pdf.ln(3)
pdf.sub_section("13.1 Architecture")
pdf.bullet("Base Model: MuRIL (Google's multilingual BERT variant for Indian languages)")
pdf.bullet("Task: Token classification for POS tagging")
pdf.bullet("Labels: 17 Universal POS tags (ADJ, ADP, ADV, AUX, CCONJ, DET, INTJ, NOUN, NUM, PART, PRON, PROPN, PUNCT, SCONJ, SYM, VERB, X)")

pdf.ln(3)
pdf.sub_section("13.2 Look-back Correction Methods")
pdf.body_text(
    "When tokenizers split words into subword tokens, each subword gets its own POS tag prediction, "
    "causing inconsistencies. The project implements two correction methods from the ACL paper:"
)

pdf.bullet("Look-back: All subword tokens of a word inherit the POS tag of the FIRST subword token.")
pdf.bullet("Look-back-with-score: All subword tokens inherit the tag of the MOST CONFIDENT subword (highest softmax probability). This method achieves +1% F1 improvement over basic look-back.")

pdf.ln(3)
pdf.sub_section("13.3 Usage")
pdf.body_text(
    "The POS tagger requires a trained model saved in the pos_model/ directory (not included in "
    "the repository due to size). It can be trained using the ACL_POS_Tagger.ipynb notebook. "
    "The inference script (inference.py) processes text files and outputs word-tag pairs."
)


# ══════════════════════════════════════════════════════════════════════
# 14. CONCLUSION
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(14, "Conclusion")

pdf.body_text(
    "This project successfully demonstrates that machine learning models can effectively "
    "identify the authorship of Hindi literary texts with high accuracy. The key findings are:"
)

pdf.ln(2)
pdf.bullet("Linear SVM with Bigram TF-IDF features achieves the best accuracy of 92.5%, proving that author attribution is feasible for Hindi literature.")
pdf.bullet("TF-IDF combined with n-gram features effectively captures the writing style of Hindi authors, even when the authors belong to the same literary tradition.")
pdf.bullet("Bigram features provide the best balance between capturing stylistic patterns and avoiding feature space explosion, outperforming both pure unigrams and trigrams.")
pdf.bullet("Linear models (SVM, Logistic Regression) significantly outperform ensemble models (Random Forest, XGBoost) for this task, likely due to the high-dimensional sparse nature of TF-IDF features.")
pdf.bullet("The project provides a complete end-to-end pipeline from raw text to classification results, including preprocessing, dataset creation, training, evaluation, and visualization.")

pdf.ln(3)
pdf.body_text(
    "The 92.5% accuracy achieved with just 5 authors and relatively modest training data (~476 samples) "
    "indicates strong potential for scaling this approach to larger corpora and more authors."
)


# ══════════════════════════════════════════════════════════════════════
# 15. FUTURE WORK
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(15, "Future Work")

pdf.bullet("Incorporate deep learning models (LSTM, BERT-based) for automatic feature learning from Hindi text.")
pdf.bullet("Add more authors and larger text corpora to test scalability.")
pdf.bullet("Explore character-level n-grams which may capture Hindi morphological patterns better.")
pdf.bullet("Integrate POS tag distributions as additional stylometric features alongside TF-IDF.")
pdf.bullet("Implement cross-genre evaluation (prose vs. poetry vs. drama) for the same author.")
pdf.bullet("Build a web-based interface for real-time author attribution of Hindi text.")
pdf.bullet("Investigate the effect of text length on classification accuracy.")
pdf.bullet("Add stylometric features like sentence length distribution, vocabulary richness, and hapax legomena.")


# ══════════════════════════════════════════════════════════════════════
# 16. REFERENCES
# ══════════════════════════════════════════════════════════════════════
pdf.add_page()
pdf.section_title(16, "References & Technologies")

pdf.sub_section("16.1 Libraries & Frameworks")

tech_headers = ["Technology", "Version", "Purpose"]
tech_rows = [
    ["Python", "3.14", "Programming language"],
    ["pandas", ">= 1.5.0", "Data manipulation & CSV handling"],
    ["scikit-learn", ">= 1.2.0", "ML models, TF-IDF, evaluation metrics"],
    ["matplotlib", ">= 3.6.0", "Visualization & plotting"],
    ["seaborn", ">= 0.12.0", "Statistical visualization"],
    ["XGBoost", ">= 1.7.0", "Gradient boosting classifier"],
    ["PyTorch", ">= 2.0.0", "Deep learning framework (POS tagger)"],
    ["Transformers", ">= 4.30.0", "MuRIL model loading (POS tagger)"],
    ["fpdf2", "latest", "PDF report generation"],
]
pdf.data_table(tech_headers, tech_rows, col_widths=[45, 35, 95])

pdf.sub_section("16.2 Academic References")
pdf.body_text("1. Stamatatos, E. (2009). A Survey of Modern Authorship Attribution Methods. Journal of the American Society for Information Science and Technology.")
pdf.body_text("2. Koppel, M., Schler, J., & Argamon, S. (2009). Computational Methods in Authorship Attribution. Journal of the American Society for Information Science and Technology.")
pdf.body_text("3. Khanuja, S., et al. (2021). MuRIL: Multilingual Representations for Indian Languages. Google Research India.")
pdf.body_text("4. Universal Dependencies Project - Universal POS Tag Set (17 tags).")

pdf.ln(10)
pdf.set_font("Helvetica", "I", 10)
pdf.set_text_color(120, 120, 120)
pdf.cell(0, 8, "--- End of Report ---", align="C")


# ══════════════════════════════════════════════════════════════════════
# SAVE PDF
# ══════════════════════════════════════════════════════════════════════
pdf.output(OUTPUT_PDF)
print("PDF report generated successfully: {}".format(os.path.abspath(OUTPUT_PDF)))
