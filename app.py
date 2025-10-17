# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os

# Configuration
CLEANED_PATH = "clean_metadata.csv"
FIG_DIR = "figures"

st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")

st.title("CORD-19 Data Explorer")
st.markdown("""
Simple interactive explorer for the CORD-19 `metadata.csv`.
Use the controls in the sidebar to filter and explore the data.
""")

@st.cache_data
def load_data(path):
    df = pd.read_csv(path, low_memory=False, parse_dates=['publish_time'], infer_datetime_format=True)
    return df

# Load data
if os.path.exists(CLEANED_PATH):
    df = load_data(CLEANED_PATH)
    st.sidebar.success(f"Loaded cleaned data: {CLEANED_PATH} (rows: {df.shape[0]})")
else:
    st.sidebar.error(f"Cleaned data not found at {CLEANED_PATH}. Run the analysis script first.")
    st.stop()

# Sidebar filters
years = df['year'].dropna().astype(int).unique()
if len(years) > 0:
    min_year = int(df['year'].min())
    max_year = int(df['year'].max())
    year_range = st.sidebar.slider("Select year range", min_year, max_year, (min_year, max_year))
else:
    year_range = (1900, 2100)

journal_options = ['All'] + list(df['journal'].dropna().unique()[:200])  # limit long lists
journal_choice = st.sidebar.selectbox("Filter by journal (top results shown)", journal_options)

# Apply filters
filtered = df.copy()
if 'year' in filtered.columns and not filtered['year'].isna().all():
    filtered = filtered[(filtered['year'] >= year_range[0]) & (filtered['year'] <= year_range[1])]

if journal_choice != 'All':
    filtered = filtered[filtered['journal'] == journal_choice]

# Main panels
st.header("Summary statistics")
col1, col2, col3 = st.columns(3)
col1.metric("Total papers (filtered)", filtered.shape[0])
col2.metric("Unique journals", filtered['journal'].nunique() if 'journal' in filtered.columns else "N/A")
col3.metric("Avg abstract words", int(filtered['abstract_word_count'].mean()) if 'abstract_word_count' in filtered.columns else "N/A")

st.header("Publications by Year")
# Try to show the saved figure if it exists, otherwise plot
year_fig_path = os.path.join(FIG_DIR, 'publications_by_year.png')
if os.path.exists(year_fig_path):
    st.image(year_fig_path, use_column_width=True)
else:
    if 'year' in filtered.columns:
        year_counts = filtered['year'].value_counts().sort_index()
        fig, ax = plt.subplots()
        ax.bar(year_counts.index.astype(int), year_counts.values)
        ax.set_xlabel('Year'); ax.set_ylabel('Count'); ax.set_title('Publications by Year')
        st.pyplot(fig)

st.header("Top Journals")
top_j = filtered['journal'].value_counts().head(15)
st.bar_chart(top_j)

st.header("Title Word Cloud")
wc_path = os.path.join(FIG_DIR, 'title_wordcloud.png')
if os.path.exists(wc_path):
    st.image(wc_path, use_column_width=True)
else:
    # regenerate small wordcloud from filtered titles
    titles = filtered['title'].dropna().astype(str).tolist()
    text = " ".join(titles)
    wc = WordCloud(width=800, height=400, background_color='white', collocations=False)
    wc.generate(text)
    fig_wc, ax_wc = plt.subplots(figsize=(10,5))
    ax_wc.imshow(wc, interpolation='bilinear')
    ax_wc.axis('off')
    st.pyplot(fig_wc)

st.header("Data sample")
st.dataframe(filtered.sample(min(len(filtered), 10)))

st.markdown("---")
st.caption("Note: This app uses preprocessed `clean_metadata.csv`. Run the analysis script if you need to recreate it.")
