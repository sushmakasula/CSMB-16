import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Content Authenticity",
    page_icon="🔍",
    layout="wide"
)

# -----------------------------
# CSS
# -----------------------------
st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #666;
    font-size: 18px;
    margin-bottom: 30px;
}

.result {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    margin: 15px 0;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD MODEL
# -----------------------------
MODEL_PATH = "./models/roberta_final"

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    return tokenizer, model


tokenizer, model = load_model()

# -----------------------------
# HEADER
# -----------------------------
st.markdown(
    '<div class="main-title">🔍 AI Content Authenticity Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Detect whether content is Human-written or AI-generated'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# -----------------------------
# INPUT
# -----------------------------
st.subheader("📝 Enter Content")

text = st.text_area(
    "Paste your content below",
    height=250,
    placeholder="Enter at least 20 characters..."
)

st.caption(f"Characters: {len(text)}")

# -----------------------------
# ANALYZE
# -----------------------------
if st.button(
    "🔎 ANALYZE CONTENT",
    use_container_width=True
):

    if len(text.strip()) < 20:

        st.warning(
            "Please enter at least 20 characters."
        )

    else:

        with st.spinner("Analyzing with RoBERTa..."):

            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            )

            with torch.no_grad():

                outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )[0]

            human_probability = probabilities[0].item()
            ai_probability = probabilities[1].item()

        # -----------------------------
        # RESULT
        # -----------------------------
        if ai_probability > human_probability:

            st.error("🤖 AI-GENERATED CONTENT")

            confidence = ai_probability
            result = "AI-Generated"

        else:

            st.success("👤 HUMAN-WRITTEN CONTENT")

            confidence = human_probability
            result = "Human-Written"

        # -----------------------------
        # METRICS
        # -----------------------------
        st.subheader("📊 Prediction Analysis")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Human Probability",
                f"{human_probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "AI Probability",
                f"{ai_probability * 100:.2f}%"
            )

        with col3:
            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

        # -----------------------------
        # PROBABILITY
        # -----------------------------
        st.subheader("📈 Probability")

        st.write("Human")

        st.progress(human_probability)

        st.write("AI")

        st.progress(ai_probability)

        # -----------------------------
        # CONFIDENCE
        # -----------------------------
        st.subheader("🎯 Confidence Level")

        if confidence >= 0.90:

            st.success("High Confidence")

        elif confidence >= 0.70:

            st.warning("Moderate Confidence")

        else:

            st.info("Low Confidence")

        # -----------------------------
        # MODEL DETAILS
        # -----------------------------
        st.divider()

        st.subheader("🤖 Model Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.write("**Model**")
            st.write("RoBERTa")

        with col2:
            st.write("**Test Accuracy**")
            st.write("99.18%")

        with col3:
            st.write("**F1 Score**")
            st.write("98.77%")

        st.caption(
            "Classification is based on the trained HC3 dataset model."
        )