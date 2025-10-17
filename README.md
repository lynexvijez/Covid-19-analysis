# CORD-19 Data Explorer

## 📘 Overview

This project explores the **CORD-19 (COVID-19 Open Research Dataset)** metadata to understand trends in global COVID-19 research.
It demonstrates a complete data science workflow, including:

* Data loading and inspection
* Cleaning and preparation (handling missing values, extracting publication years, computing word counts)
* Visualization (publications over time, top journals, title word cloud)
* An interactive **Streamlit** app for exploration

---

## 📂 Files Included

* `CORD19_analysis.py` — main script for data analysis and cleaning
* `app.py` — Streamlit dashboard for interactive visualization
* `figures/` — folder for saving generated plots
* `README.md` — this documentation file

> ⚠️ **Raw and cleaned datasets are not included** in this repository.
> The analysis script automatically generates the cleaned data from the raw `metadata.csv` when available locally.

---

## 📥 How to Get the Data

The raw dataset is publicly available from the official source:

**Download Link:**
[CORD-19 Research Challenge on Kaggle](https://www.kaggle.com/datasets/allen-institute-for-ai/CORD-19-research-challenge)

**Steps to Prepare the Data:**

1. Download the dataset ZIP file from the link above.
2. Extract it and locate the file named `metadata.csv`.
3. Move `metadata.csv` into the **root folder** of this project (same level as `CORD19_analysis.py`).

---

## 🧹 Data Cleaning and Preparation

All preprocessing steps are handled **automatically** by the `CORD19_analysis.py` script.
When executed, the script will:

1. Load the raw `metadata.csv` file
2. Inspect and handle missing values
3. Convert and extract publication year
4. Add new features (e.g., abstract word count)
5. Generate visualizations and temporary cleaned data **in memory**
6. Save optional figures (charts, word clouds) into the `figures/` folder

> 💡 You don’t need to save or upload any data files — just ensure `metadata.csv` is locally available before running the script.

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies

Install all required packages with:

```bash
pip install pandas matplotlib seaborn streamlit jupyter wordcloud nltk scikit-learn plotly altair
```

## Generated plots

Below are sample  showing the generated plots:
![publications_by_year](figures/publications_by_year.png)

![top_journals](figures/top_journals.png)
### 2️⃣ Run the Analysis Script

Run the full analysis and cleaning pipeline:

```bash
python CORD19_analysis.py
```

This performs all data processing and generates visualizations.

### 3️⃣ Launch the Streamlit Dashboard

Start the interactive app:

```bash
streamlit run app.py
```

The app opens in your browser and allows you to:

* Explore publications by year
* View top journals
* See frequent keywords through a word cloud
* Filter and interact with the cleaned dataset

---

## 🧠 Reflection

This project highlights the full lifecycle of a data science task — from raw data collection to interactive reporting.
It helped reinforce key skills in:

* Data wrangling with **pandas**
* Visualization with **matplotlib**, **seaborn**, and **wordcloud**
* Deployment of an interactive dashboard using **Streamlit**

---

## 👤 Author

Created by **Lynex Vijez**

For educational and research purposes.

