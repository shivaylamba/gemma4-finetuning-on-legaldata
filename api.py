"""
FastAPI server for legal questions answered by Gemma.

Finds the passages of legislation that match a question (legal_search.py) and sends
them with the question to an OpenAI-compatible backend such as vLLM or Ollama.

Start with:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

from legal_search import DEFAULT_PATH, LegalSearch, Passage, build_prompt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8100/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "legal-lora")

# Legislation search: how many passages to give the model (0 turns the search off), and the file to search.
SEARCH_PASSAGES = int(os.getenv("SEARCH_PASSAGES", "3"))
LEGISLATION_PATH = os.getenv("LEGISLATION_PATH", str(DEFAULT_PATH))

# Used by /v1/legal/analyze when the search is off; with the search on, build_prompt() has the instructions.
LEGAL_SYSTEM_PROMPT = os.getenv(
    "LEGAL_SYSTEM_PROMPT",
    "You are a legal expert AI assistant specialised in UK legislation. "
    "Answer the user's question directly in clear prose or bullet points. "
    "Do not repeat, quote back, or paraphrase the question as your answer. "
    "Begin with substantive analysis. Cite sections or provisions when relevant.",
)

DEFAULT_MAX_TOKENS = int(os.getenv("DEFAULT_MAX_TOKENS", "1024"))
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.3"))

# Optional extra user preamble. Leave empty for QA / RAG–style fine-tunes — a long prefix here
# is often echoed or causes repetition loops with vLLM.
USER_QUERY_PREFIX = os.getenv("USER_QUERY_PREFIX", "")

# Sampling: reduce degenerate repetition of the question (OpenAI-compatible params for vLLM).
# Not used when passages are given: a good answer repeats the Act's own words.
FREQUENCY_PENALTY = float(os.getenv("FREQUENCY_PENALTY", "0.35"))
PRESENCE_PENALTY = float(os.getenv("PRESENCE_PENALTY", "0.15"))

# CORS allowed origins. Set CORS_ORIGINS to a comma-separated list of origins to restrict access
# (e.g. "https://myapp.example.com,https://staging.example.com").
# Defaults to localhost only; set to "*" only if the API is on a fully private network.
_cors_origins_env = os.getenv("CORS_ORIGINS", "http://localhost:3000")
CORS_ORIGINS: list[str] = [o.strip() for o in _cors_origins_env.split(",") if o.strip()]


def _strip_instruction_echo(text: str, prefix: str) -> str:
    if not prefix or not text:
        return text
    p = prefix.strip()
    t = text
    for _ in range(3):
        if t.startswith(p):
            t = t[len(p) :].lstrip()
        else:
            break
    return t


def _strip_leading_system_echo(text: str, system: str | None) -> str:
    """Gemma/vLLM sometimes prepends a verbatim copy of the system message before the answer."""
    if not text or not system:
        return text
    s = system.strip()
    if not s:
        return text
    t = text.lstrip()
    if t.startswith(s):
        rest = t[len(s) :]
        return rest.lstrip().lstrip("\n")
    return text


def _strip_repeated_question_paragraphs(text: str, query: str) -> str:
    """Drop paragraphs that are exactly the question (model stuck in a copy loop)."""
    q = query.strip()
    if not q:
        return text
    parts: list[str] = []
    for block in text.split("\n\n"):
        b = block.strip()
        if not b:
            continue
        if b == q:
            continue
        parts.append(block.strip())
    out = "\n\n".join(parts).strip()
    return out


def _strip_echoed_query(text: str, query: str) -> str:
    """Final guardrails after vLLM returns text."""
    if not text or not query:
        return text
    text = _strip_repeated_question_paragraphs(text, query)
    if not text.strip():
        return (
            "(Model only repeated the question. Try lower max_tokens, higher FREQUENCY_PENALTY, "
            "or temperature ~0.2.)"
        )
    if text.strip() == query.strip():
        return (
            "(Model returned no separate answer — it repeated the question. "
            "Try lowering temperature or adjusting sampling penalties.)"
        )
    if len(query) > 20 and text.startswith(query):
        rest = text[len(query) :].lstrip().lstrip("\n")
        return rest if rest else text
    return text

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

client: AsyncOpenAI | None = None
legal_search: LegalSearch | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global client, legal_search
    if SEARCH_PASSAGES > 0:
        legal_search = LegalSearch(LEGISLATION_PATH)  # takes a few seconds
    client = AsyncOpenAI(
        base_url=VLLM_BASE_URL,
        api_key="unused",
    )
    yield
    await client.close()


app = FastAPI(
    title="Legal AI API",
    description="Answers questions about UK legislation with Gemma, using passages found in the Acts",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    query: str = Field(..., description="Legal question or text to analyze")
    max_tokens: int = Field(DEFAULT_MAX_TOKENS, ge=1, le=4096)
    temperature: float = Field(DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    system_prompt: str | None = Field(
        None, description="Override the default legal system prompt"
    )
    use_search: bool = Field(True, description="Find passages of legislation and answer from them")
    top_k: int | None = Field(
        None, ge=1, le=5, description="How many passages to use (default: SEARCH_PASSAGES)"
    )
    stream: bool = Field(False, description="Stream the response via SSE")


class Source(BaseModel):
    title: str
    label: str = Field(..., description='For example "Section 5"; empty when unknown')
    url: str
    text: str
    ocr: bool = Field(..., description="Read from a scanned PDF, so it may contain mistakes")


class AnalyzeResponse(BaseModel):
    answer: str
    sources: list[Source] = Field([], description="The passages given to the model, best match first")
    model: str
    usage: dict | None = None


class ChatMessage(BaseModel):
    role: str = Field(..., description="One of: system, user, assistant")
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    max_tokens: int = Field(DEFAULT_MAX_TOKENS, ge=1, le=4096)
    temperature: float = Field(DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    stream: bool = Field(False, description="Stream the response via SSE")


class ChatResponse(BaseModel):
    message: ChatMessage
    model: str
    usage: dict | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    """Check that the vLLM backend is reachable and healthy."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as http:
            resp = await http.get(f"{VLLM_BASE_URL}/models")
            resp.raise_for_status()
        return {
            "status": "healthy",
            "vllm": "reachable",
            "model": MODEL_NAME,
            "search": "on" if legal_search else "off",
        }
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"vLLM backend not reachable: {exc}",
        )


@app.post("/v1/legal/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    """
    Answer a legal question from the legislation.

    Finds the passages that match the question, asks the model to answer from them, and
    returns both the answer and the passages. With `use_search=false` the model answers
    from memory instead.
    Supports optional SSE streaming when `stream=true`; the passages then come first,
    as one event named `sources`.

    Note: when `stream=true` the echo-stripping post-processing applied to
    non-streaming responses is not performed (tokens arrive one at a time).
    """
    if client is None:
        raise HTTPException(status_code=503, detail="LLM client not initialised.")

    searching = legal_search is not None and req.use_search
    passages: list[Passage] = []
    prefix = USER_QUERY_PREFIX
    if searching:
        passages = [p for _, p in legal_search.search(req.query, req.top_k or SEARCH_PASSAGES)]
        system = req.system_prompt
        user_body = prefix + build_prompt(req.query, passages)
    else:
        system = req.system_prompt or LEGAL_SYSTEM_PROMPT
        user_body = prefix + req.query
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": user_body})
    sources = [Source(title=p.title, label=p.label, url=p.url, text=p.text, ocr=p.ocr) for p in passages]
    penalties = (0.0, 0.0) if searching else (FREQUENCY_PENALTY, PRESENCE_PENALTY)

    if req.stream:
        return StreamingResponse(
            _stream_chat(messages, req.max_tokens, req.temperature, penalties, sources),
            media_type="text/event-stream",
        )

    completion = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        frequency_penalty=penalties[0],
        presence_penalty=penalties[1],
    )

    choice = completion.choices[0]
    raw = (choice.message.content or "").strip()
    raw = _strip_instruction_echo(raw, prefix)
    raw = _strip_leading_system_echo(raw, system)
    answer = _strip_echoed_query(raw, req.query.strip())
    return AnalyzeResponse(
        answer=answer,
        sources=sources,
        model=completion.model,
        usage=completion.usage.model_dump() if completion.usage else None,
    )


@app.post("/v1/legal/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Pass-through chat completions with the model pre-selected. Does not search the legislation.

    Accepts an arbitrary message list (system/user/assistant turns).
    Supports optional SSE streaming when `stream=true`.

    Note: when `stream=true` the echo-stripping post-processing applied to
    non-streaming responses is not performed (tokens arrive one at a time).
    """
    if client is None:
        raise HTTPException(status_code=503, detail="LLM client not initialised.")

    messages = [m.model_dump() for m in req.messages]

    if req.stream:
        return StreamingResponse(
            _stream_chat(messages, req.max_tokens, req.temperature),
            media_type="text/event-stream",
        )

    completion = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        frequency_penalty=FREQUENCY_PENALTY,
        presence_penalty=PRESENCE_PENALTY,
    )

    choice = completion.choices[0]
    content_raw = (choice.message.content or "").strip()
    sys_parts = [m.content for m in req.messages if m.role == "system"]
    sys_text = "\n\n".join(sys_parts) if sys_parts else None
    content_raw = _strip_leading_system_echo(content_raw, sys_text)
    last_user = next(
        (m.content for m in reversed(req.messages) if m.role == "user"),
        "",
    )
    content = _strip_echoed_query(content_raw, last_user.strip()) if last_user else content_raw
    return ChatResponse(
        message=ChatMessage(
            role=choice.message.role,
            content=content,
        ),
        model=completion.model,
        usage=completion.usage.model_dump() if completion.usage else None,
    )


async def _stream_chat(
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    penalties: tuple[float, float] = (FREQUENCY_PENALTY, PRESENCE_PENALTY),
    sources: list[Source] | None = None,
) -> AsyncIterator[str]:
    """Yield SSE-formatted chunks from the vLLM streaming response.

    Note: echo-stripping (_strip_echoed_query etc.) is intentionally skipped here
    because tokens arrive incrementally and cannot be inspected as a whole until
    the stream ends.  If echo removal is critical, use the non-streaming endpoints.
    """
    if client is None:
        raise HTTPException(status_code=503, detail="LLM client not initialised.")

    stream = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        frequency_penalty=penalties[0],
        presence_penalty=penalties[1],
        stream=True,
    )

    if sources:
        yield f"event: sources\ndata: {json.dumps([s.model_dump() for s in sources])}\n\n"

    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            token = chunk.choices[0].delta.content
            yield f"data: {token}\n\n"

    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Run directly: python api.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=int(os.getenv("API_PORT", "8000")),
        log_level="info",
    )
