import base64
import json
import logging
from dataclasses import dataclass, field

import litellm

from .config import settings

log = logging.getLogger(__name__)

litellm.suppress_debug_info = True

# Retries per model; after that the next fallback model is tried.
NUM_RETRIES = 1

# Used when FALLBACK_MODELS is not set. Only models of the main model's provider are tried.
DEFAULT_FALLBACK_MODELS = [
    "gemini/gemini-3.8-flash",
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.1-flash-lite",
]

# Errors that mean "try another model", as opposed to a bad key or a bad request.
OVERLOAD_ERRORS = (
    litellm.ServiceUnavailableError,
    litellm.RateLimitError,
    litellm.InternalServerError,
    litellm.BadGatewayError,
    litellm.Timeout,
    litellm.APIConnectionError,
)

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


class ModelsUnavailableError(Exception):
    def __init__(self, models: list[str]):
        super().__init__(f"All models unavailable: {', '.join(models)}")
        self.models = models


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


def model_chain(model: str) -> list[str]:
    """The main model followed by fallbacks from the same provider."""
    provider = model.split("/", 1)[0] if "/" in model else ""
    fallbacks = settings.fallback_models or DEFAULT_FALLBACK_MODELS
    same_provider = [m for m in fallbacks if provider and m.startswith(f"{provider}/") and m != model]
    return [model, *same_provider]


async def complete(model: str, api_key: str, system_prompt: str, user_content: list[dict]) -> Completion:
    """Ask the model, falling back to other models of the same provider when it is overloaded."""
    chain = model_chain(model)
    for candidate in chain:
        try:
            return await _complete_once(candidate, api_key, system_prompt, user_content)
        except OVERLOAD_ERRORS as error:
            log.warning("Model %s unavailable (%s), trying the next one", candidate, type(error).__name__)
    raise ModelsUnavailableError(chain)


async def _complete_once(model: str, api_key: str, system_prompt: str, user_content: list[dict]) -> Completion:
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
