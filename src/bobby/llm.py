import base64
import json
from dataclasses import dataclass, field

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

SAVE_TO_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "save_to_memory",
        "description": (
            "Save facts to the team's long-term project memory. Call it only when a user asks you to "
            "remember something or to add files to the project knowledge. Each fact must be one "
            "self-contained statement that makes sense without the original message or file."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "facts": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["facts"],
        },
    },
}


@dataclass
class Completion:
    text: str
    facts_to_save: list[str] = field(default_factory=list)


def resolve_model(provider: str) -> str:
    return PROVIDER_MODELS.get(provider, provider)


async def embed_many(texts: list[str]) -> list[list[float]]:
    res = await litellm.aembedding(
        model=EMBEDDING_MODEL,
        input=texts,
        dimensions=EMBEDDING_DIMENSIONS,
        api_key=settings.embedding_key,
    )
    return [item["embedding"] for item in res["data"]]


async def embed(text: str) -> list[float]:
    return (await embed_many([text]))[0]


def binary_part(mime_type: str, data: bytes, name: str) -> dict:
    """Message part for an image or a PDF, in the OpenAI format LiteLLM translates per provider."""
    url = f"data:{mime_type};base64,{base64.b64encode(data).decode()}"
    if mime_type.startswith("image/"):
        return {"type": "image_url", "image_url": {"url": url}}
    return {"type": "file", "file": {"file_data": url, "filename": name}}


def _supports_tools(model: str) -> bool:
    try:
        return litellm.supports_function_calling(model=model)
    except Exception:
        return False


async def complete(model: str, api_key: str, system_prompt: str, user_content: list[dict]) -> Completion:
    kwargs = {}
    if _supports_tools(model):
        kwargs["tools"] = [SAVE_TO_MEMORY_TOOL]
    response = await litellm.acompletion(
        model=model,
        api_key=api_key,
        num_retries=NUM_RETRIES,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        **kwargs,
    )
    message = response.choices[0].message
    facts = []
    for call in message.tool_calls or []:
        if call.function.name == "save_to_memory":
            args = json.loads(call.function.arguments or "{}")
            facts += [f.strip() for f in args.get("facts", []) if isinstance(f, str) and f.strip()]
    return Completion(text=message.content or "", facts_to_save=facts)
