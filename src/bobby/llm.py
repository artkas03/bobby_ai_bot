import litellm

from .config import settings

litellm.suppress_debug_info = True

# Retries smooth over short provider outages such as Gemini "high demand" 503s.
NUM_RETRIES = 2

EMBEDDING_MODEL = "gemini/gemini-embedding-001"
# Must match the vector(...) size in sql/schema.sql.
EMBEDDING_DIMENSIONS = 768

# Shortcuts accepted by /set_key. Any other value is used as a raw LiteLLM model id.
PROVIDER_MODELS = {
    "gemini": "gemini/gemini-3.8-flash",
    "claude": "anthropic/claude-sonnet-5-5",
    "openai": "gpt-6.2-sol",
    "opensource": "openrouter/deepseek/deepseek-chat:free",
}


def resolve_model(provider: str) -> str:
    return PROVIDER_MODELS.get(provider, provider)


async def embed(text: str) -> list[float]:
    res = await litellm.aembedding(
        model=EMBEDDING_MODEL,
        input=[text],
        dimensions=EMBEDDING_DIMENSIONS,
        api_key=settings.embedding_key,
    )
    return res["data"][0]["embedding"]


async def complete(model: str, api_key: str, system_prompt: str, user_message: str) -> str:
    response = await litellm.acompletion(
        model=model,
        api_key=api_key,
        num_retries=NUM_RETRIES,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content or ""
