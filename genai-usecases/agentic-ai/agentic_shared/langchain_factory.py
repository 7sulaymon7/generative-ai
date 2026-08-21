import os

from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None


def create_langchain_llm(
    provider,
    model,
    temperature=0.3,
    base_url=None,
    timeout=120
):
    """Create a LangChain chat model for the selected provider."""
    if provider == "Ollama" and ChatOllama:
        return ChatOllama(
            model=model,
            base_url=base_url or 'http://localhost:11434',
            temperature=temperature,
            timeout=timeout
        )
    elif provider == "Gemini":
        return ChatGoogleGenerativeAI(
            model=model,
            api_key=os.getenv("GEMINI_API_KEY"),
            temperature=temperature
        )
    elif provider == "Groq":
        return ChatGroq(
            model=model,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=temperature
        )
    elif provider == "Anthropic":
        return ChatAnthropic(
            model=model,
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            temperature=temperature
        )
    elif provider == "OpenAI":
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=temperature
        )
    raise ValueError(f"Unsupported provider: {provider}")
