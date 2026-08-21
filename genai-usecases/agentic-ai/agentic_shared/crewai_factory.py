import os

from crewai import LLM


PROVIDER_API_KEYS = {
    "Gemini": "GEMINI_API_KEY",
    "Groq": "GROQ_API_KEY",
    "Anthropic": "ANTHROPIC_API_KEY",
    "OpenAI": "OPENAI_API_KEY"
}
PROVIDER_PREFIXES = {
    "Ollama": "ollama",
    "Gemini": "gemini",
    "Groq": "groq",
    "Anthropic": "anthropic",
    "OpenAI": "openai"
}


def create_crewai_llm(
    provider,
    model,
    temperature=0.7,
    timeout=None,
    max_tokens=None,
    case_insensitive=False,
    api_key_mode="none",
    include_api_key=False,
    extra_excluded=None,
    **kwargs
):
    """Create a CrewAI LLM while preserving provider-specific defaults."""
    comparison_provider = provider.lower() if case_insensitive else provider
    canonical_provider = next(
        (
            name for name in PROVIDER_PREFIXES
            if (name.lower() if case_insensitive else name) == comparison_provider
        ),
        None
    )

    key_name = PROVIDER_API_KEYS.get(canonical_provider)
    api_key_value = None
    if key_name:
        api_key_value = os.getenv(key_name)
        if api_key_mode == "strict":
            if api_key_value:
                os.environ[key_name] = api_key_value
            elif comparison_provider.lower() != "ollama":
                raise ValueError(f"Missing API key: {key_name} is not set in environment variables. Please set it to use {provider} models.")
        elif api_key_mode == "guarded_set" and api_key_value:
            os.environ[key_name] = api_key_value
        elif api_key_mode == "unguarded_set":
            os.environ[key_name] = api_key_value

    if canonical_provider:
        formatted_model = f"{PROVIDER_PREFIXES[canonical_provider]}/{model}"
    else:
        formatted_model = model

    llm_params = {
        "model": formatted_model,
        "temperature": temperature
    }
    if timeout is not None:
        llm_params["timeout"] = timeout
    if max_tokens is not None:
        llm_params["max_tokens"] = max_tokens
    if include_api_key and api_key_value:
        llm_params["api_key"] = api_key_value
    if canonical_provider == "Ollama" and "base_url" in kwargs:
        llm_params["base_url"] = kwargs["base_url"]

    exclusions = set(extra_excluded or ())
    for key, value in kwargs.items():
        if key not in exclusions:
            llm_params[key] = value

    return LLM(**llm_params)
