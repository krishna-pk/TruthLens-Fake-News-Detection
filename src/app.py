import streamlit as st
import pandas as pd
import pickle
import re
import string
import os

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# Text preprocessing 
def wordopt(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W"," ",text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n','',text)
    text = re.sub('\w*\d\w*','',text)
    return text

@st.cache_resource
def load_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(BASE_DIR, "model.pkl")
    vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")

    with open(model_path, "rb") as f:
        log_model = pickle.load(f)

    with open(vectorizer_path, "rb") as f:
        tfidf = pickle.load(f)

    return log_model, tfidf
log_model, tfidf = load_model()

# ---------------- UI ----------------
st.title("📰 Fake News Detection")
st.markdown(
    "Enter a news article or headline below to check whether it is **Fake** or **Real**."
)

news_text = st.text_area(
    "Enter news article or headline:",
    height=200,
    placeholder="Paste your news article or headline here..."
)


if st.button(" Check Article", type="primary"):
    if news_text.strip() == "":
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing..."):
           
            df = pd.DataFrame({"text": [news_text]})
            df["text"] = df["text"].apply(wordopt)

            vect_text = tfidf.transform(df["text"])
            prediction = log_model.predict(vect_text)[0]
            probability = log_model.predict_proba(vect_text)[0]

            st.divider()
            st.subheader("Analysis Results")

            col1, col2 = st.columns(2)

            if prediction == 0:
                with col1:
                    st.error(" Prediction: FAKE NEWS")
                with col2:
                    st.metric("Confidence", f"{probability[0]:.2%}")
            else:
                with col1:
                    st.success(" Prediction: REAL NEWS")
                with col2:
                    st.metric("Confidence", f"{probability[1]:.2%}")

            st.info(
                "⚠️ Note: This is a machine learning prediction. "
                "Always verify news from multiple reliable sources."
            )

#sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This app uses **Machine Learning (TF-IDF + Logistic Regression)**  
    to detect potentially fake news articles.
    
    **How to use:**
    1. Paste a news article or headline  
    2. Click **Check Article**  
    3. Review the prediction  

    **Disclaimer:**  
    Predictions are based on text patterns, not facts.
    """)

    st.header("Tips")
    st.markdown("""
    - Longer articles give better results  
    - Cross-check with trusted sources  
    - Check author & publication date  
    - Beware of sensational headlines  
    """)

