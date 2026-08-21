import streamlit as st
from langchain_community.vectorstores import Chroma
import sys
from pathlib import Path

RAG_TECHNIQUES_DIR = Path(__file__).resolve().parent
if str(RAG_TECHNIQUES_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_TECHNIQUES_DIR))

from shared_utils import (
    bootstrap_google_api,
    chunk_overlap_slider,
    chunk_size_slider,
    create_gemini_embeddings,
    create_gemini_llm,
    load_and_chunk_pdfs,
    model_selectbox,
    temperature_slider,
)

api_key = bootstrap_google_api()

class PDFRAG:
    def __init__(self, model_name, temperature, chunk_size, chunk_overlap):
        # Using a current and valid model name
        self.llm = create_gemini_llm(model_name, temperature)
        self.embeddings = create_gemini_embeddings(api_key)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap  
        
    
    def load_pdfs(self, pdf_files):
        texts = load_and_chunk_pdfs(pdf_files, self.chunk_size, self.chunk_overlap)
        
        self.vectorstore = Chroma.from_documents(texts, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

    def generate_answer(self, query, context):
        prompt = f"Answer this query based on the PDF content:\nQuery: {query}\nContext: {context}\nAnswer:"
        response = self.llm.invoke(prompt)
        return response.content

    def run(self, query):
        docs = self.retriever.invoke(query)
        context = " ".join([doc.page_content for doc in docs])
        answer = self.generate_answer(query, context)
        return answer

# Streamlit App
st.set_page_config(page_title="Adaptive-RAG", page_icon="📚", layout="wide")
st.title("Adaptive-RAG")
st.markdown("""`Adaptive-RAG is a technique that improves upon traditional RAG systems by 
dynamically adapting the retrieval process based on the specific query and context. This 
approach allows for more relevant and context-aware responses, enhancing the overall user 
experience in applications such as question answering, document retrieval, and conversational agents.`""")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    # Model Selection
    model_name = model_selectbox()
    st.markdown("Free-tier API Key : https://aistudio.google.com/apikey")
    # Text Chunking Configuration
    temperature = temperature_slider(
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.1
        )
    st.markdown("---")
    st.subheader("📝 Chunking Settings")
    chunk_size = chunk_size_slider(
        min_value=500,
        max_value=4000,
        value=2000,
        step=100
    )

    chunk_overlap = chunk_overlap_slider(
        min_value=0,
        max_value=500,
        value=100,
        step=50
    )

# PDF Upload
uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

# Query
query = st.text_input("Ask a question about your PDFs")

# Search
if st.button("Ask"):
    if model_name and uploaded_files and query:
        try:
            with st.spinner("Processing PDFs..."):
                rag = PDFRAG(model_name, temperature, chunk_size, chunk_overlap)
                rag.load_pdfs(uploaded_files)
                answer = rag.run(query)
            
            st.write(answer)
            
        except Exception as e:
            st.error(f"Error: {str(e)}")
    else:
        st.error("Please provide API keys, upload PDFs, and enter a question")