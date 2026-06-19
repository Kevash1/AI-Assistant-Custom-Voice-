import ollama
import openai
import config

# ─────────────────────────────────────────
# CLOUD CLIENTS
# ─────────────────────────────────────────
_groq_client = None
_gemini_client = None

def _get_groq():
    global _groq_client
    if _groq_client is None and config.GROQ_API_KEY:
        _groq_client = openai.OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=config.GROQ_API_KEY
        )
    return _groq_client

def _get_gemini():
    global _gemini_client
    if _gemini_client is None and config.GEMINI_API_KEY:
        _gemini_client = openai.OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=config.GEMINI_API_KEY
        )
    return _gemini_client


# ─────────────────────────────────────────
# LOCAL INFERENCE
# ─────────────────────────────────────────
def _local_chat(messages, heavy=True):
    """Call Ollama locally."""
    model = config.LOCAL_MODEL_HEAVY if heavy else config.LOCAL_MODEL_LIGHT
    r = ollama.chat(model=model, messages=messages)
    return r['message']['content']


# ─────────────────────────────────────────
# CLOUD INFERENCE
# ─────────────────────────────────────────
def _cloud_chat(messages, heavy=True):
    """Call cloud provider (Groq or Gemini)."""
    if config.CLOUD_PROVIDER == "groq":
        client = _get_groq()
        if not client:
            raise ConnectionError("Groq API key not set.")
        model = config.GROQ_MODEL_HEAVY if heavy else config.GROQ_MODEL_LIGHT
    elif config.CLOUD_PROVIDER == "gemini":
        client = _get_gemini()
        if not client:
            raise ConnectionError("Gemini API key not set.")
        model = config.GEMINI_MODEL
    else:
        raise ValueError(f"Unknown cloud provider: {config.CLOUD_PROVIDER}")

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=1024,
        temperature=0.7
    )
    return response.choices[0].message.content


# ─────────────────────────────────────────
# UNIFIED ENTRY POINT
# ─────────────────────────────────────────
def chat(messages, heavy=True):
    """
    Send messages to the LLM. Routes based on config.INFERENCE_MODE.
    Falls back to local if cloud fails.

    Args:
        messages: list of {"role": ..., "content": ...}
        heavy:    True for main thinking, False for routing decisions
    Returns:
        str — the model's response text
    """
    if config.INFERENCE_MODE == "cloud":
        try:
            return _cloud_chat(messages, heavy)
        except Exception as e:
            print(f"[LLM] Cloud error: {e}. Falling back to local.")
            return _local_chat(messages, heavy)
    else:
        return _local_chat(messages, heavy)
