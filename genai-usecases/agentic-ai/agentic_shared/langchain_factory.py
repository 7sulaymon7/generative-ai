import os

def create_langchain_llm(
    provider,
    model,
    temperature=0.3,
    base_url=None,
    timeout=120,
    ollama_available=True,
    raise_on_unknown=False
):
    """Create a LangChain chat model for the selected provider."""
    if provider == "Ollama" and ollama_available:
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            ChatOllama = None
        if ChatOllama:
            return ChatOllama(
                model=model,
                base_url=base_url or 'http://localhost:11434',
                temperature=temperature,
                timeout=timeout
            )
    elif provider == "Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model,
            api_key=os.getenv("GEMINI_API_KEY"),
            temperature=temperature
        )
    elif provider == "Groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=temperature
        )
    elif provider == "Anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            temperature=temperature
        )
    elif provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=temperature
        )
    elif raise_on_unknown:
        raise ValueError(f"Unsupported provider: {provider}")


def create_support_llm(provider: str, model: str, **kwargs):
    return create_langchain_llm(provider, model, **kwargs)


def create_document_llm(provider: str, model: str, **kwargs):
    kwargs.setdefault("temperature", 0.1)
    return create_langchain_llm(provider, model, **kwargs)


def create_planning_llm(provider: str, model: str, **kwargs):
    return create_langchain_llm(provider, model, **kwargs)
