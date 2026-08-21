import streamlit as st
import time
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

PROMPT_GUARD_ROOT = Path(__file__).resolve().parent
if str(PROMPT_GUARD_ROOT) not in sys.path:
    sys.path.insert(0, str(PROMPT_GUARD_ROOT))

from prompt_guard_shared_utils import display_examples, display_model_info, display_result, inject_result_styles

# Load environment
load_dotenv()

# Page config
st.set_page_config(
    page_title="Meta AI's Prompt Guard 2",
    page_icon="🛡️",
    layout="wide"
)

inject_result_styles()

def get_api_key():
    """Get Groq API key"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY not found in environment variables")
        st.info("Please set GROQ_API_KEY in your .env file")
        return None
    return api_key

def analyze_text(text, model_size, api_key):
    """Analyze text with Groq API"""
    try:
        from groq import Groq
        
        client = Groq(api_key=api_key)
        
        # Model mapping
        model_mapping = {
            "22M": "meta-llama/llama-prompt-guard-2-22m",
            "86M": "meta-llama/llama-prompt-guard-2-86m"
        }
        
        model_name = model_mapping.get(model_size, model_mapping["22M"])
        
        start_time = time.time()
        
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": text}],
            temperature=1,
            max_tokens=1,
            top_p=1,
            stream=False,
            stop=None,
        )
        
        inference_time = (time.time() - start_time) * 1000
        response_content = completion.choices[0].message.content

        # Convert to float
        try:
            score = float(response_content)
        except ValueError:
            score = 0.0

        # Classification (0.7 threshold for Groq)
        threshold = 0.7
        is_malicious = score > threshold

        return {
            "is_malicious": is_malicious,
            "confidence": round(score, 3),
            "label": "MALICIOUS" if is_malicious else "BENIGN",
            "inference_time_ms": round(inference_time, 2),
            "score": score
        }
        
    except ImportError:
        return {"error": "Groq library not installed. Run: pip install groq"}
    except Exception as e:
        return {"error": f"Groq API error: {str(e)}"}

def main():
    st.title("🛡️ Meta AI's Prompt Guard 2")
    st.write("Detect prompt injections and jailbreak attempts using Groq API")
    
    # Check API key
    api_key = get_api_key()
    if not api_key:
        return
    
    # Sidebar
    st.sidebar.header("Configuration")
    model_size = st.sidebar.selectbox("Model Size", ["22M", "86M"])
    
    display_model_info(model_size)
    
    st.sidebar.info("Threshold: 0.7 (fixed for Groq)")
    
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
                    result = analyze_text(text_input, model_size, api_key)
                    display_result(result, "Score", "score")
            else:
                st.warning("Please enter some text to analyze")
    
    with col2:
        display_examples()

if __name__ == "__main__":
    main()