import streamlit as st
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🔎",
    layout="centered"
)

# Website heading
st.title("🔎 TruthLens AI")
st.subheader("Fake News Detection Using Machine Learning")

st.write(
    "Enter a news article or statement below. "
    "Our machine learning model will analyse the text."
)

# Load the model
@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="dhruvpal/fake-news-bert"
    )

# News input
news_text = st.text_area(
    "Enter News Content",
    height=200,
    placeholder="Paste your news article here..."
)

# Prediction button
if st.button("Analyse News", use_container_width=True):

    if len(news_text.strip()) < 20:
        st.warning("Please enter a longer news text.")

    else:
        with st.spinner("Analysing news... Please wait."):

            try:
                classifier = load_model()

                results = classifier(
                    news_text,
                    truncation=True,
                    max_length=512
                )[0]

                label = results["label"]
                confidence = results["score"] * 100

                # Model card mapping:
                # LABEL_1 = Fake
                # LABEL_0 = Real

                if label == "LABEL_1":
                    st.error("⚠️ Prediction: LIKELY FAKE NEWS")

                elif label == "LABEL_0":
                    st.success("✅ Prediction: LIKELY REAL NEWS")

                else:
                    st.warning("Unknown model classification label.")
                    st.write("Raw model output:", results)

                if label in ["LABEL_0", "LABEL_1"]:
                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.caption(
                        "Confidence represents the model's "
                        "classification score, not proof of truth."
                    )

            except Exception as e:
                st.error("Unable to analyse the news.")
                st.write("Error:", str(e))

# Disclaimer
st.divider()

st.subheader("About TruthLens AI")

st.write(
    "TruthLens AI uses a DistilBERT-based machine learning "
    "model for text classification."
)

st.info(
    "Disclaimer: This tool provides an automated prediction. "
    "It does not independently verify facts. Always cross-check "
    "news with reliable sources."
)

st.caption("Developed by Farhana Sana")
