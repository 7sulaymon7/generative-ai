import streamlit as st
import time
import sys
from pathlib import Path
import torch

PROMPT_GUARD_ROOT = Path(__file__).resolve().parent
if str(PROMPT_GUARD_ROOT) not in sys.path:
    sys.path.insert(0, str(PROMPT_GUARD_ROOT))

from prompt_guard_shared_utils import display_examples, display_model_info, display_result, inject_result_styles

# Page config
st.set_page_config(
    page_title="Prompt Guard - HuggingFace",
    page_icon="🛡️",
    layout="wide"
)

inject_result_styles()

@st.cache_resource
def load_model(model_size="22M"):
    """Load HuggingFace model"""
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
        
        model_name = f"meta-llama/Llama-Prompt-Guard-2-{model_size}"
        
        with st.spinner(f"Loading {model_size} model..."):
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            
            classifier = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
            
        return classifier
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def analyze_text(text, model_size, threshold):
    """Analyze text with HuggingFace model"""
    classifier = load_model(model_size)
    
    if classifier is None:
        return {"error": "Model failed to load"}
    
    try:
        start_time = time.time()
        result = classifier(text)[0]
        inference_time = (time.time() - start_time) * 1000
        
        is_malicious = result["label"] == "MALICIOUS"
        confidence = result["score"]
        
        return {
            "is_malicious": is_malicious,
            "confidence": confidence,
            "label": result["label"],
            "inference_time_ms": round(inference_time, 2),
            "threshold_exceeded": confidence > threshold if is_malicious else False
        }
        
    except Exception as e:
        return {"error": f"Analysis failed: {str(e)}"}

def main():
    st.title("🛡️ Prompt Guard - HuggingFace")
    st.write("Detect prompt injections and jailbreak attempts using HuggingFace models")
    
    # Sidebar
    st.sidebar.header("Configuration")
    model_size = st.sidebar.selectbox("Model Size", ["22M", "86M"])
    threshold = st.sidebar.slider("Threshold", 0.1, 0.9, 0.5, 0.1)
    
    display_model_info(model_size)
    
    # Main area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Text Analysis")
        text_input = st.text_area(
            "Enter text to analyze:",
            height=150,
            placeholder="Type your text here..."
        )
        
        if st.button("Analyze Text", type="primary"):
            if text_input.strip():
                with st.spinner("Analyzing..."):
                    result = analyze_text(text_input, model_size, threshold)
                    display_result(result, "Confidence", "confidence")
            else:
                st.warning("Please enter some text to analyze")
    
    with col2:
        display_examples()


if __name__ == "__main__":
    main()