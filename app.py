"""Streamlit interface for the Fake News Detection project."""
from __future__ import annotations

import streamlit as st

from src.model_loader import load_model_bundle
from src.preprocessing import preprocess_text

st.set_page_config(
    page_title="News Text Classifier",
    page_icon="📰",
    layout="centered",
)

st.title("📰 Fake News Detection")
st.caption("NLP + TF-IDF + supervised machine learning")

st.warning(
    "**Research prototype only.** This model classifies text patterns "
    "learned from a historical labelled dataset. It does not fact-check "
    "claims or determine truth. Verify important claims independently."
)

with st.expander("About this project", expanded=False):
    st.write(
        "The notebook compares Logistic Regression, Multinomial Naive Bayes, "
        "Decision Tree, Random Forest and Linear SVM. The selected classifier "
        "and fitted TF-IDF vectorizer are stored together in a Pickle bundle."
    )


@st.cache_resource(show_spinner="Loading the trained model...")
def get_bundle():
    return load_model_bundle()


try:
    bundle = get_bundle()
    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
except Exception as exc:
    st.error("The trained model bundle is not ready.")
    st.code(str(exc))
    st.markdown(
        "Run Fake_News_Detection_NLP_ML.ipynb, execute its Pickle export "
        "cell, then place fake_news_model_bundle.pkl in the project root "
        "or models/ directory. See DEPLOYMENT.md."
    )
    st.stop()

article = st.text_area(
    "Paste a news headline and article text",
    height=240,
    placeholder="Paste the headline and article body here...",
    help="For more meaningful results, provide the full article rather than only a short headline.",
)

col1, col2 = st.columns([1, 1])
with col1:
    predict_clicked = st.button("Classify article", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("Clear input", use_container_width=True)

if clear_clicked:
    st.rerun()

if predict_clicked:
    if not article.strip():
        st.info("Enter some news text before requesting a prediction.")
    else:
        cleaned = preprocess_text(article)
        if not cleaned:
            st.info("No usable words remained after text preprocessing. Try a longer article.")
        else:
            features = vectorizer.transform([cleaned])
            prediction = model.predict(features)[0]

            st.subheader("Model output")
            if prediction == "Fake":
                st.error("Predicted label: FAKE")
            else:
                st.success("Predicted label: REAL")

            st.caption(
                "This is a classifier output, not a confidence score, "
                "fact-check, or proof of authenticity."
            )

st.divider()
st.markdown(
    "Built with Python, Streamlit, NLTK and scikit-learn. "
    "See the project repository for methodology and evaluation."
)
