PROVIDER_OPTIONS = ["Gemini", "Ollama", "Groq", "Anthropic", "OpenAI"]

MODEL_OPTIONS = {
    # Ollama: Free Open Models, runs on your local system (no API key required)
    "Ollama": ["llama3.2:1b", "llama3.2:3b", "llama3.1:8b", "gemma2:2b", "gemma2:9b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b", "codestral:22b", "deepseek-coder:1.3b"],
    # Gemini: Google's Gemini models (requires API key)
    "Gemini": ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-2.0-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"],
    # Groq: Open Models (requires API key)
    "Groq": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "openai/gpt-oss-120b"],
    # Anthropic: Claude AI models, good at reasoning & Coding (requires API key)
    "Anthropic": ["claude-sonnet-4-20250514", "claude-opus-4-1-20250805", "claude-opus-4-20250514", "claude-3-7-sonnet-latest", "claude-3-5-haiku-latest"],
    # OpenAI: ChatGPT and GPT models, good at reasoning(requires API key)
    "OpenAI": ["gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o", "gpt-5", "gpt-5-mini", "gpt-5-nano"]
}
