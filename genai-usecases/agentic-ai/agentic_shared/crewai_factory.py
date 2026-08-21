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
    require_api_key=False,
    **extra_params
):
    """Create a CrewAI LLM while preserving provider-specific defaults."""
    comparison_provider = provider.lower()
    canonical_provider = next(
        (
            name for name in PROVIDER_PREFIXES
            if name.lower() == comparison_provider
        ),
        None
    )

    key_name = PROVIDER_API_KEYS.get(canonical_provider)
    api_key_value = None
    if key_name:
        api_key_value = os.getenv(key_name)
        if api_key_value:
            os.environ[key_name] = api_key_value
        elif require_api_key and comparison_provider != "ollama":
            raise ValueError(f"Missing API key: {key_name} is not set in environment variables. Please set it to use {provider} models.")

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
    if canonical_provider == "Ollama" and "base_url" in extra_params:
        llm_params["base_url"] = extra_params["base_url"]

    consumed_params = {"temperature", "timeout", "max_tokens", "model", "base_url", "api_key"}
    for key, value in extra_params.items():
        if key not in consumed_params:
            llm_params[key] = value

    return LLM(**llm_params)
