# CORD19_analysis.py
"""
Complete pipeline:
- Load metadata.csv
- Basic exploration
- Cleaning & preparation
- Analysis & visualizations
- Save cleaned data and figures for Streamlit
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import nltk
from collections import Counter
import re

# If you haven't downloaded NLTK stopwords yet, uncomment:
# import nltk
# nltk.download('stopwords')

from nltk.corpus import stopwords

# ----- Configuration -----
DATA_PATH = "metadata.csv"   # change if your file is in a subfolder
CLEANED_PATH = "clean_metadata.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# ----- Helper functions -----
def safe_read_csv(path, nrows=None):
    """Read CSV safely. If very large, you can pass nrows to inspect."""
    return pd.read_csv(path, low_memory=False, nrows=nrows)

def show_basic_info(df):
    print("SHAPE:", df.shape)
    print("\nINFO():")
    print(df.info())
    print("\nHEAD():")
    print(df.head())
 
    print("\nMissing values (top 30):")
    print(df.isnull().sum().sort_values(ascending=False).head(30))
    print("\nNumeric description:")
    print(df.describe(include=[np.number]).T)

def simple_tokenize(text):
    if not isinstance(text, str):
        return []
    # remove punctuation and split
    text = re.sub(r"[^\w\s]", " ", text.lower())
    tokens = text.split()
    return tokens

# ----- Part 1: Load and explore -----
print("1) Loading sample (first 2000 rows) to inspect file structure...")
try:
    df_sample = safe_read_csv(DATA_PATH, nrows=2000)
except FileNotFoundError:
    raise SystemExit(f"File not found: {DATA_PATH}. Put metadata.csv in the project root or update DATA_PATH.")
except Exception as e:
    raise SystemExit(f"Error reading CSV: {e}")

show_basic_info(df_sample)

# If file is huge, you might want to load with chunksize. We'll try to load entirely (if memory allows).
print("\nAttempting to load full dataset (may take some time/memory)...")
try:
    df = safe_read_csv(DATA_PATH)
    print("Full dataset loaded.")
except Exception as e:
    print("Failed to load full dataset in memory. You can use chunked processing. Error:", e)
    # Fallback: keep sample
    df = df_sample.copy()
    print("Proceeding with sample for development (change to full data when running on a machine with more RAM).")

# ----- Part 2: Cleaning & Preparation -----
print("\n2) Cleaning & preparing data...")

# Typical column names: 'paper_id', 'title', 'abstract', 'publish_time', 'journal', 'authors', 'source_x' or 'source'
# Inspect columns to pick important ones
print("Columns available:", df.columns.tolist())

# Choose columns we consider important if they exist
candidate_cols = ['paper_id', 'cord_uid', 'title', 'abstract', 'publish_time', 'journal', 'journal_iso', 'authors', 'source_x', 'source_y']
existing_cols = [c for c in candidate_cols if c in df.columns]
print("Selected columns to keep:", existing_cols)

# Create a working df with selected columns (fall back to all if minimal)
if existing_cols:
    work = df[existing_cols].copy()
else:
    work = df.copy()

# Standardize column names
work = work.rename(columns={
    'publish_time': 'publish_time',
    'source_x': 'source',
    'source_y': 'source_alt',
    'cord_uid': 'cord_uid'
})

# Convert publish_time to datetime where possible
print("Converting publish_time to datetime (coerce errors)...")
if 'publish_time' in work.columns:
    work['publish_time'] = pd.to_datetime(work['publish_time'], errors='coerce')
    # Extract year
    work['year'] = work['publish_time'].dt.year
else:
    print("No publish_time column found; creating NaT column.")
    work['publish_time'] = pd.NaT
    work['year'] = np.nan

# Create title & abstract word counts
print("Creating title and abstract word counts...")
work['title_word_count'] = work['title'].astype(str).apply(lambda t: len(simple_tokenize(t)))
work['abstract_word_count'] = work['abstract'].astype(str).apply(lambda a: len(simple_tokenize(a)))

# Drop duplicates (prefer by 'cord_uid' or 'paper_id' if available)
if 'cord_uid' in work.columns:
    before = work.shape[0]
    work = work.drop_duplicates(subset=['cord_uid'])
    print(f"Dropped {before - work.shape[0]} duplicate rows by cord_uid")
elif 'paper_id' in work.columns:
    before = work.shape[0]
    work = work.drop_duplicates(subset=['paper_id'])
    print(f"Dropped {before - work.shape[0]} duplicate rows by paper_id")
else:
    # fallback: drop exact duplicates across all columns
    before = work.shape[0]
    work = work.drop_duplicates()
    print(f"Dropped {before - work.shape[0]} exact duplicate rows")

# Identify columns with many missing values
missing_pct = (work.isnull().sum() / work.shape[0]).sort_values(ascending=False)
print("\nColumns by missing % (top 20):")
print((missing_pct * 100).head(20).round(2))

# Decide removal threshold: drop columns >80% missing
drop_threshold = 0.8
cols_to_drop = missing_pct[missing_pct > drop_threshold].index.tolist()
print("Dropping columns with >80% missing:", cols_to_drop)
work = work.drop(columns=cols_to_drop, errors='ignore')

# Create a cleaned dataset for analysis (optionally fill small missing values)
clean_df = work.copy()
# Example: fill missing journal names with 'Unknown'
if 'journal' in clean_df.columns:
    clean_df['journal'] = clean_df['journal'].fillna('Unknown')

# Save cleaned CSV for Streamlit
clean_df.to_csv(CLEANED_PATH, index=False)
print(f"Saved cleaned data to {CLEANED_PATH}, shape: {clean_df.shape}")

# ----- Part 3: Analysis & Visualizations -----
print("\n3) Analysis & visualizations...")

# 3.1 Publications by year
if clean_df['year'].notna().any():
    year_counts = clean_df['year'].value_counts().sort_index()
    plt.figure(figsize=(8,4))
    plt.bar(year_counts.index.astype(int), year_counts.values)
    plt.xlabel('Year')
    plt.ylabel('Number of publications')
    plt.title('Publications by Year')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'publications_by_year.png'))
    plt.close()
    print("Saved figure publications_by_year.png")
else:
    print("No year data available; skipping publications by year.")

# 3.2 Top journals
if 'journal' in clean_df.columns:
    top_journals = clean_df['journal'].value_counts().head(20)
    plt.figure(figsize=(10,6))
    top_journals.plot(kind='bar')
    plt.title('Top 20 Journals by Number of Papers')
    plt.xlabel('Journal')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'top_journals.png'))
    plt.close()
    print("Saved figure top_journals.png")
else:
    print("No journal column; skipping top journals plot.")

# 3.3 Most frequent words in titles
print("Computing most frequent words in titles...")
stops = set(stopwords.words('english'))
all_title_tokens = []
for t in clean_df['title'].astype(str).fillna(''):
    toks = simple_tokenize(t)
    toks = [w for w in toks if w not in stops and not w.isdigit()]
    all_title_tokens.extend(toks)

title_counter = Counter(all_title_tokens)
most_common = title_counter.most_common(50)
print("Top 20 title words:", most_common[:20])

# Save top title words to CSV
pd.DataFrame(most_common, columns=['word','count']).to_csv(os.path.join(FIG_DIR,'top_title_words.csv'), index=False)

# Word cloud for titles
print("Generating word cloud for titles (saved to figures/title_wordcloud.png)...")
wc = WordCloud(width=1200, height=600, background_color='white', collocations=False)
wc.generate_from_frequencies(dict(title_counter))
wc.to_file(os.path.join(FIG_DIR, 'title_wordcloud.png'))
print("Saved title_wordcloud.png")

# 3.4 Distribution by source (if available)
if 'source' in clean_df.columns:
    source_counts = clean_df['source'].value_counts().head(20)
    plt.figure(figsize=(10,6))
    source_counts.plot(kind='bar')
    plt.title('Top 20 Sources')
    plt.xlabel('Source')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'top_sources.png'))
    plt.close()
    print("Saved figure top_sources.png")

# Save a small CSV sample for quick preview in Streamlit
clean_df.head(100).to_csv(os.path.join(FIG_DIR,'sample_head_100.csv'), index=False)

print("\nAll analysis figures saved to", FIG_DIR)
print("You can now run the Streamlit app (app.py).")

# Optional: show top results in console
print("\nTop journals (top 10):")
if 'journal' in clean_df.columns:
    print(clean_df['journal'].value_counts().head(10))
else:
    print("No journal column available.")
