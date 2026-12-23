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

def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


REPLACES_PARAM = {
    "type": "array",
    "items": {"type": "integer"},
    "description": "Ids (#N) of memory entries this makes outdated; they are hidden from now on",
}

SAVE_TO_MEMORY_TOOL = _tool(
    "save_to_memory",
    "Save facts to the team's long-term project memory. Each fact must be one self-contained "
    "statement that makes sense without the original message or file. If a fact changes an "
    "earlier entry, list that entry's id in replaces.",
    {"facts": {"type": "array", "items": {"type": "string"}}, "replaces": REPLACES_PARAM},
    ["facts"],
)

START_DISCUSSION_TOOL = _tool(
    "start_discussion",
    "Open a discussion in this chat, only when a user explicitly asks to discuss something or "
    "shares a list of questions to go through; never on your own initiative. List every question "
    "to go through, in order, each one self-contained (prefix it with its section if the list has "
    "sections). Skip questions that project memory already answers.",
    {
        "topic": {"type": "string", "description": "Short name of the discussion"},
        "questions": {"type": "array", "items": {"type": "string"}},
    },
    ["topic", "questions"],
)

RESOLVE_QUESTION_TOOL = _tool(
    "resolve_question",
    "Record the team's answer to the current discussion question, save it to memory and move to "
    "the next question, all in one step. Call it whenever a message gives the answer to the current "
    "question or asks to remember it and move on. Put the full answer in one decision.",
    {
        "decision": {"type": "string", "description": "The agreed answer, self-contained"},
        "replaces": REPLACES_PARAM,
    },
    ["decision"],
)

END_DISCUSSION_TOOL = _tool(
    "end_discussion",
    "End the whole discussion early, when users say so or move on to something else.",
    {"summary": {"type": "string"}},
    ["summary"],
)

SAVE_UNRELATED_TO_MEMORY_TOOL = _tool(
    "save_to_memory",
    "Save facts that are NOT the answer to the current discussion question, e.g. from a shared file. "
    "Never use it for the current question: resolve_question saves that answer itself.",
    {"facts": {"type": "array", "items": {"type": "string"}}, "replaces": REPLACES_PARAM},
    ["facts"],
)

CREATE_FILE_TOOL = _tool(
    "create_file",
    "Create a file and send it to the chat, when a user asks for a file or a document. Any text "
    "format works (txt, md, csv, json, html, ...) and PDF. For PDF write the content as Markdown: "
    "# headings, - bullets, **bold**, __italic__.",
    {
        "filename": {"type": "string", "description": "File name with extension, e.g. summary.pdf"},
        "content": {"type": "string", "description": "Full file content"},
    },
    ["filename", "content"],
)

# A discussion can't be restarted while one is open, so a long question list isn't lost by accident.
TOOLS_WITHOUT_DISCUSSION = [SAVE_TO_MEMORY_TOOL, START_DISCUSSION_TOOL, CREATE_FILE_TOOL]
TOOLS_IN_DISCUSSION = [RESOLVE_QUESTION_TOOL, END_DISCUSSION_TOOL, SAVE_UNRELATED_TO_MEMORY_TOOL, CREATE_FILE_TOOL]


class ModelsUnavailableError(Exception):
    def __init__(self, models: list[str]):
        super().__init__(f"All models unavailable: {', '.join(models)}")
        self.models = models


@dataclass
class Completion:
    text: str
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)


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


async def complete(model: str, api_key: str, system_prompt: str, user_content: list[dict],
                   tools: list[dict] | None = None) -> Completion:
    """Ask the model, falling back to other models of the same provider when it is overloaded."""
    chain = model_chain(model)
    for candidate in chain:
        try:
            return await _complete_once(candidate, api_key, system_prompt, user_content, tools)
        except OVERLOAD_ERRORS as error:
            log.warning("Model %s unavailable (%s), trying the next one", candidate, type(error).__name__)
    raise ModelsUnavailableError(chain)


async def _complete_once(model: str, api_key: str, system_prompt: str, user_content: list[dict],
                         tools: list[dict] | None = None) -> Completion:
    kwargs = {}
    if tools and _supports_tools(model):
        kwargs["tools"] = tools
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
    calls = []
    for call in message.tool_calls or []:
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            log.warning("Ignoring malformed arguments for tool %s", call.function.name)
            continue
        calls.append((call.function.name, args))
    return Completion(text=message.content or "", tool_calls=calls)
