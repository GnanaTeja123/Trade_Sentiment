import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data_processing import preprocess_and_merge
from src.eda import run_eda
from src.modeling import train_models
from src.insights import generate_insights

st.title("Trade Sentiment Analysis")

# Cache decorator to load and preprocess uploaded files
@st.cache_data(show_spinner=False)
def load_and_preprocess(historical_file, sentiment_file):
    historical_df = pd.read_csv(historical_file)
    sentiment_df = pd.read_csv(sentiment_file)
    merged_df = preprocess_and_merge(historical_df, sentiment_df)
    return merged_df

# Cache decorator to load cached processed data from disk if exists
@st.cache_data(show_spinner=False)
def load_cached_data(cache_path='outputs/merged.pkl'):
    if os.path.exists(cache_path):
        return pd.read_pickle(cache_path)
    return None

# Try to load cached merged data first
merged_df = load_cached_data()

if merged_df is None:
    st.info("Please upload your CSV files for analysis.")
    uploaded_historical = st.file_uploader("Upload historical_data.csv", type="csv")
    uploaded_sentiment = st.file_uploader("Upload fear_greed_index.csv", type="csv")

    if uploaded_historical and uploaded_sentiment:
        with st.spinner("Loading and preprocessing data..."):
            merged_df = load_and_preprocess(uploaded_historical, uploaded_sentiment)
            os.makedirs('outputs', exist_ok=True)
            merged_df.to_pickle('outputs/merged.pkl')
        st.success("Data loaded and cached locally!")
else:
    st.success("Loaded cached data from outputs/merged.pkl")

if merged_df is not None:
    st.write("### Sample merged data")
    st.dataframe(merged_df.head())

    if not os.path.exists('outputs/figures'):
        os.makedirs('outputs/figures')

    st.write("### Running EDA...")
    run_eda(merged_df, output_dir='outputs/figures', show_plots=True)

    st.write("### Training Models...")
    clf_report, conf_matrix, reg_metrics = train_models(merged_df)

    st.write("### Classification Report")
    st.text(clf_report)

    st.write("### Confusion Matrix")
    st.write(conf_matrix)

    st.write("### Regression Metrics")
    st.write(reg_metrics)

    st.write("### Automated Insights")
    insights = generate_insights(merged_df, clf_report)
    st.text(insights)

    st.markdown(
        """
        ### 📂 Output Folder Notice
        All generated graphs and insights are saved in the **`outputs/figures/`** folder.
        Please check this folder in your project directory to find the visualizations and report files.
        """
    )

# Optional: Button to reset cache and force upload
if st.button("Reset cached data"):
    if os.path.exists('outputs/merged.pkl'):
        os.remove('outputs/merged.pkl')
        st.experimental_rerun()
