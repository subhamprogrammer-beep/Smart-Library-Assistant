import streamlit as st
from PIL import Image
import os

from core.vision import extract_text_from_cover
from core.rag_engine import LibraryRAGEngine
from core.predictor import DemandPredictor

st.set_page_config(page_title="Smart Library Assistant", layout="wide")
st.title("📚 Smart Library Assistant")
st.markdown("---")

@st.cache_resource
def load_engines():
    rag = LibraryRAGEngine()
    predictor = DemandPredictor()
    if os.path.exists("data/borrowing_history.csv"):
        predictor.train("data/borrowing_history.csv")
    return rag, predictor

rag_engine, demand_predictor = load_engines()

with st.sidebar:
    st.header("Admin Controls")
    if st.button("Re-index Library Catalog"):
        if os.path.exists("data/catalog.txt"):
            msg = rag_engine.ingest_document("data/catalog.txt")
            st.success(msg)
        else:
            st.error("catalog.txt not found!")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("📷 Identify Book")
    uploaded_file = st.file_uploader("Upload a Book Cover Image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Book Cover", use_container_width=True)
        
        # --- FIX: Convert RGBA/Transparency to RGB to prevent JPEG compression crash ---
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
            
        temp_path = "data/covers/temp_upload.jpg"
        img.save(temp_path)
        
        with st.spinner("OCR Processing..."):
            extracted_text = extract_text_from_cover(temp_path)
            st.subheader("Extracted Text:")
            st.code(extracted_text)

with col2:
    st.header("🤖 Assistant Q&A")
    user_question = st.text_input("Ask a question about this book:")
    if st.button("Ask Assistant"):
        if user_question:
            with st.spinner("Searching..."):
                context = rag_engine.retrieve_context(user_question)
                st.subheader("Library Records Found:")
                st.info(context)

    st.markdown("---")
    st.header("📈 Demand Prediction")
    recent_checkouts = st.slider("Recent checkouts (last 30 days)", 0, 50, 10)
    relevance = st.slider("Course relevance score (1-10)", 1, 10, 5)
    
    if st.button("Predict Demand"):
        prediction = demand_predictor.predict_demand([4, 2, 1, recent_checkouts, relevance])
        if prediction["high_demand"]:
            st.error(f"Prediction: HIGH DEMAND (Confidence: {prediction['probability_score']})")
        else:
            st.success(f"Prediction: STABLE DEMAND")