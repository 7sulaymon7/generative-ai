import os
import tempfile

import nest_asyncio
import streamlit as st
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings


GOOGLE_MODEL_OPTIONS = [
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.0-pro"
]
EMBEDDING_MODEL = "models/gemini-embedding-001"
GOOGLE_API_KEY_ERROR = "GOOGLE_API_KEY environment variable is not set. Please set it at .env file before running the app."


def bootstrap_google_api():
    """Load Google API configuration and enable nested event loops."""
    nest_asyncio.apply()
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(GOOGLE_API_KEY_ERROR)
    os.environ["GOOGLE_API_KEY"] = api_key
    return api_key


def create_gemini_llm(model_name, temperature):
    """Create a Gemini chat model."""
    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)


def create_gemini_embeddings(api_key):
    """Create the shared Gemini embedding model."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key
    )


def load_and_chunk_pdfs(pdf_files, chunk_size, chunk_overlap, add_metadata_ids=False):
    """Load uploaded PDFs and split their text into chunks."""
    all_docs = []
    for pdf_file in pdf_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf_file.read())
            tmp_file_path = tmp_file.name

        loader = PyPDFLoader(tmp_file_path)
        docs = loader.load()
        all_docs.extend([doc.page_content for doc in docs])
        os.unlink(tmp_file_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    texts = text_splitter.create_documents(all_docs)

    if add_metadata_ids:
        for idx, text in enumerate(texts):
            text.metadata["id"] = idx

    return texts


def display_docs(docs, title):
    """Display documents and their metadata."""
    st.subheader(title)
    for i, doc in enumerate(docs):
        with st.expander(f"Document {i + 1}"):
            st.write(f"**Content:**\n{doc.page_content}")
            if hasattr(doc, 'metadata') and doc.metadata:
                st.write("**Metadata:**")
                for key, value in doc.metadata.items():
                    st.write(f"  {key}: {value}")


def model_selectbox(options=GOOGLE_MODEL_OPTIONS):
    return st.selectbox("Model Name", options)


def temperature_slider(**kwargs):
    return st.slider("Temperature", **kwargs)


def chunk_size_slider(**kwargs):
    return st.slider("Chunk Size", **kwargs)


def chunk_overlap_slider(**kwargs):
    return st.slider("Chunk Overlap", **kwargs)


def top_k_slider(**kwargs):
    return st.slider("Top-K Documents", **kwargs)
