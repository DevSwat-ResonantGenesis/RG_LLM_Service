"""LLM Service API routes."""

import json
import os
import time
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from .agent import Agent
from .config import settings
from .context_injector import context_injector
from .models import (
    AgentRequest,
    AgentResponse,
    ChatCompletionRequest,
    ChatCompletionResponse,
    AgentRouteQueryRequest,
    StreamChunk,
    Tool,
)
from .providers.openai_provider import OpenAIProvider
from .providers.anthropic_provider import AnthropicProvider
from .providers.ollama_provider import OllamaProvider
from .multi_provider.multi_ai_router import MultiAIRouter
from .tool_executor import tool_registry
from rg_llm.providers import BUILTIN_PROVIDERS


router = APIRouter(prefix="/llm", tags=["llm"])
multi_router = MultiAIRouter()

# ── Live provider-catalog cache ───────────────────────────────────────
# The per-provider liveness ping + /v1/models fetch is user-agnostic and
# expensive (5 real HTTP round-trips), so cache it briefly. Per-user BYOK
# status is NOT cached — it's merged fresh on every request.
_PROBE_TTL_SECONDS = 120.0
_provider_probe_cache: dict = {"ts": 0.0, "data": None}

# Substrings that mark a NON-chat model returned by a provider's /models
# endpoint (embeddings, audio, image, moderation, etc.). Everything else a
# live provider reports is surfaced — the catalog is no longer capped to a
# hand-maintained whitelist, so newly-released models appear organically.
_NON_CHAT_MODEL_MARKERS = (
    "embed", "embedding", "whisper", "tts", "text-to-speech", "speech",
    "transcribe", "dall-e", "dalle", "-image", "image-", "imagen",
    "moderation", "rerank", "-audio", "audio-", "-video", "video-",
    "guard", "-vision-", "aqa", "bison", "gecko",
)


def _is_chat_model(model_id: str) -> bool:
    """True if a provider-reported model id looks like a usable chat/completions
    model (not an embedding/audio/image/moderation model). Provider-agnostic;
    replaces the old static-whitelist membership check so live discovery is the
    source of truth."""
    if not model_id:
        return False
    mid = model_id.lower()
    return not any(marker in mid for marker in _NON_CHAT_MODEL_MARKERS)


def get_provider(provider_name: Optional[str] = None):
    """Get the appropriate LLM provider."""
    provider = provider_name or settings.DEFAULT_PROVIDER

    if provider == "anthropic":
        if not settings.ANTHROPIC_API_KEY:
            raise HTTPException(status_code=400, detail="Anthropic API key not configured")
        return AnthropicProvider()
    elif provider == "ollama" or provider == "local":
        return OllamaProvider(model="llama3.1:8b")
    elif provider == "codellama":
        return OllamaProvider(model="codellama:13b")
    else:
        if not settings.OPENAI_API_KEY:
            raise HTTPException(status_code=400, detail="OpenAI API key not configured")
        return OpenAIProvider()


# ── Model → provider: every service can choose any provider and model ──
def infer_provider(model: Optional[str]) -> Optional[str]:
    """The provider a model name belongs to (None when it can't be told)."""
    m = (model or "").lower().split("/")[-1]
    if not m:
        return None
    if m.startswith(("gpt-", "o1", "o3", "o4", "chatgpt", "text-embedding")):
        return "openai"
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith("gemini"):
        return "multi_router_gemini"
    if m.startswith(("llama", "mixtral", "gemma", "qwen", "deepseek")):
        return "multi_router_groq"
    return None


def _usable_default() -> str:
    """The platform default provider, or the first one that has a platform key (no wasted call to a keyless one)."""
    d = settings.DEFAULT_PROVIDER
    has = {"anthropic": bool(settings.ANTHROPIC_API_KEY), "openai": bool(settings.OPENAI_API_KEY)}
    if has.get(d, True):
        return d
    return next((p for p, ok in has.items() if ok), d)


def _family(provider_name: str) -> str:
    return {"multi_router_groq": "groq", "multi_router_gemini": "gemini"}.get(provider_name, provider_name)


def for_provider(req, provider_name: str):
    """The request as this provider gets it: the requested model only if it belongs to this provider, otherwise the
    provider's own default (never another provider's model name)."""
    owner = infer_provider(req.model)
    if req.model and owner and _family(owner) != _family(provider_name):
        return req.model_copy(update={"model": None})
    if req.model and "/" in req.model and owner == provider_name:      # "openai/gpt-5.4" -> "gpt-5.4"
        return req.model_copy(update={"model": req.model.split("/")[-1]})
    return req



@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
):
    """Generate a chat completion with automatic provider fallback."""
    # Get user context from headers
    user_id = http_request.headers.get("x-user-id") or request.user_id

    # Inject context if requested
    messages = request.messages
    if request.inject_memory or request.inject_cognitive:
        messages = await context_injector.inject_context(
            messages=messages,
            user_id=user_id,
            conversation_id=request.conversation_id,
            inject_memory=request.inject_memory,
            inject_cognitive=request.inject_cognitive,
        )

    # Update request with enriched messages
    enriched_request = request.model_copy(update={"messages": messages})

    # Check for user custom API keys (BYOK)
    user_keys = request.user_api_keys or {}
    
    # Build provider fallback order
    # the provider asked for, else the one the requested model belongs to, else the platform default
    preferred = request.provider or infer_provider(request.model) or _usable_default()
    fallback_order = []
    
    # If user has custom keys, prioritize those providers
    if user_keys.get("openai"):
        fallback_order.append("openai")
    if user_keys.get("anthropic"):
        fallback_order.append("anthropic")
    if user_keys.get("groq"):
        fallback_order.append("multi_router_groq")
    if user_keys.get("google"):
        fallback_order.append("multi_router_gemini")
    
    # Add preferred provider first if specified
    if preferred == "anthropic" and settings.ANTHROPIC_API_KEY and "anthropic" not in fallback_order:
        fallback_order.insert(0, "anthropic")
    elif preferred == "openai" and settings.OPENAI_API_KEY and "openai" not in fallback_order:
        fallback_order.insert(0, "openai")
    elif preferred == "tokenrouter" and settings.ANTHROPIC_BASE_URL and settings.ANTHROPIC_API_KEY:
        fallback_order.insert(0, "anthropic")
    elif preferred in ("multi_router_gemini", "multi_router_groq") and preferred not in fallback_order:
        fallback_order.insert(0, preferred)       # a Gemini / Groq model was asked for: its provider first
    
    # Add Groq as fallback only if not already added and no preferred provider
    if "multi_router_groq" not in fallback_order and not preferred:
        fallback_order.append("multi_router_groq")
    
    # Add other system providers as fallbacks
    if "openai" not in fallback_order and settings.OPENAI_API_KEY:
        fallback_order.append("openai")
    if "anthropic" not in fallback_order and settings.ANTHROPIC_API_KEY:
        fallback_order.append("anthropic")
    
    # Also try multi-provider router as last resort (has groq, gemini)
    if "multi_router" not in fallback_order:
        fallback_order.append("multi_router")
    
    if request.stream:
        # For streaming, try providers in order
        for provider_name in fallback_order:
            try:
                if provider_name == "multi_router":
                    # Multi-router doesn't support streaming, skip
                    continue
                provider = get_provider(provider_name)
                
                async def generate():
                    async for chunk in provider.chat_completion_stream(for_provider(enriched_request, provider_name)):
                        yield f"data: {chunk.model_dump_json()}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(
                    generate(),
                    media_type="text/event-stream",
                )
            except Exception:
                continue
        raise HTTPException(status_code=503, detail="All providers failed")
    else:
        # Non-streaming: try providers with fallback
        last_error = None
        for provider_name in fallback_order:
            try:
                if provider_name.startswith("multi_router"):
                    # Use multi-provider router (supports user keys for groq/gemini)
                    messages_as_dicts = []
                    for m in enriched_request.messages:
                        md = {"role": m.role.value if hasattr(m.role, 'value') else str(m.role), "content": m.content or ""}
                        if m.tool_call_id:
                            md["tool_call_id"] = m.tool_call_id
                        if m.name:
                            md["name"] = m.name
                        messages_as_dicts.append(md)
                    message_content = messages_as_dicts[-1]["content"] if messages_as_dicts else ""
                    
                    # Convert tools to dicts for multi-router
                    tools_as_dicts = None
                    if enriched_request.tools:
                        tools_as_dicts = [t.model_dump() for t in enriched_request.tools]
                    tool_choice_val = enriched_request.tool_choice
                    if isinstance(tool_choice_val, dict):
                        tool_choice_val = json.dumps(tool_choice_val)
                    
                    # Set user API keys if provided
                    multi_router.set_user_api_keys(user_keys if user_keys else None)
                    
                    # Determine preferred provider for multi-router
                    multi_preferred = None
                    if provider_name == "multi_router_groq":
                        multi_preferred = "groq"
                    elif provider_name == "multi_router_gemini":
                        multi_preferred = "gemini"
                    
                    multi_router._model_override = enriched_request.model   # honour a requested Gemini/Groq model
                    result = multi_router.route_query(
                        message=message_content,
                        context=messages_as_dicts[:-1] if len(messages_as_dicts) > 1 else None,
                        preferred_provider=multi_preferred,
                        tools=tools_as_dicts,
                        tool_choice=tool_choice_val if isinstance(tool_choice_val, str) else None,
                    )
                    
                    # Clear user keys after use
                    multi_router.set_user_api_keys(None)
                    
                    if result.get("metadata", {}).get("error"):
                        last_error = result.get("response", "Multi-router failed")
                        continue
                    usage_meta = result.get("metadata", {}).get("usage") or {}
                    prompt_tokens = int(usage_meta.get("prompt_tokens") or 0)
                    completion_tokens = int(usage_meta.get("completion_tokens") or 0)
                    total_tokens = int(usage_meta.get("total_tokens") or (prompt_tokens + completion_tokens))
                    
                    # Build choice with tool_calls if present
                    choice = {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.get("response", "") or ""},
                        "finish_reason": "tool_calls" if result.get("tool_calls") else "stop",
                    }
                    if result.get("tool_calls"):
                        choice["tool_calls"] = result["tool_calls"]
                    
                    return ChatCompletionResponse(
                        id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
                        object="chat.completion",
                        created=int(time.time()),
                        model=result.get("metadata", {}).get("model", "unknown"),
                        choices=[choice],
                        usage={
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": total_tokens,
                        },
                    )
                else:
                    # Direct provider call - check for user custom key
                    if user_keys.get(provider_name):
                        # Use user's custom API key via multi-router
                        messages_as_dicts = []
                        for m in enriched_request.messages:
                            md = {"role": m.role.value if hasattr(m.role, 'value') else str(m.role), "content": m.content or ""}
                            if m.tool_call_id:
                                md["tool_call_id"] = m.tool_call_id
                            if m.name:
                                md["name"] = m.name
                            messages_as_dicts.append(md)
                        message_content = messages_as_dicts[-1]["content"] if messages_as_dicts else ""
                        
                        tools_as_dicts = None
                        if enriched_request.tools:
                            tools_as_dicts = [t.model_dump() for t in enriched_request.tools]
                        tool_choice_val = enriched_request.tool_choice
                        if isinstance(tool_choice_val, dict):
                            tool_choice_val = json.dumps(tool_choice_val)
                        
                        multi_router.set_user_api_keys(user_keys)
                        result = multi_router.route_query(
                            message=message_content,
                            context=messages_as_dicts[:-1] if len(messages_as_dicts) > 1 else None,
                            preferred_provider=provider_name,
                            tools=tools_as_dicts,
                            tool_choice=tool_choice_val if isinstance(tool_choice_val, str) else None,
                        )
                        multi_router.set_user_api_keys(None)
                        
                        if result.get("metadata", {}).get("error"):
                            last_error = result.get("response", f"{provider_name} with user key failed")
                            continue
                        usage_meta = result.get("metadata", {}).get("usage") or {}
                        prompt_tokens = int(usage_meta.get("prompt_tokens") or 0)
                        completion_tokens = int(usage_meta.get("completion_tokens") or 0)
                        total_tokens = int(usage_meta.get("total_tokens") or (prompt_tokens + completion_tokens))
                        
                        choice = {
                            "index": 0,
                            "message": {"role": "assistant", "content": result.get("response", "") or ""},
                            "finish_reason": "tool_calls" if result.get("tool_calls") else "stop",
                        }
                        if result.get("tool_calls"):
                            choice["tool_calls"] = result["tool_calls"]
                        
                        return ChatCompletionResponse(
                            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
                            object="chat.completion",
                            created=int(time.time()),
                            model=result.get("metadata", {}).get("model", "unknown"),
                            choices=[choice],
                            usage={
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": total_tokens,
                            },
                        )
                    else:
                        # Use system API key
                        provider = get_provider(provider_name)
                        return await provider.chat_completion(for_provider(enriched_request, provider_name))
            except Exception as e:
                last_error = str(e)
                continue
        
        raise HTTPException(status_code=503, detail=f"All providers failed. Last error: {last_error}")


@router.post("/chat/completions/stream")
async def chat_completions_stream(
    request: ChatCompletionRequest,
    http_request: Request,
):
    """Generate a streaming chat completion using SSE."""
    user_id = http_request.headers.get("x-user-id") or request.user_id

    # Inject context if requested
    messages = request.messages
    if request.inject_memory or request.inject_cognitive:
        messages = await context_injector.inject_context(
            messages=messages,
            user_id=user_id,
            conversation_id=request.conversation_id,
            inject_memory=request.inject_memory,
            inject_cognitive=request.inject_cognitive,
        )

    enriched_request = request.model_copy(update={"messages": messages, "stream": True})
    chosen = request.provider or infer_provider(request.model) or _usable_default()
    provider = get_provider(chosen)
    enriched_request = for_provider(enriched_request, chosen)

    async def event_generator():
        async for chunk in provider.chat_completion_stream(enriched_request):
            yield {
                "event": "message",
                "data": chunk.model_dump_json(),
            }
        yield {"event": "done", "data": ""}

    return EventSourceResponse(event_generator())


@router.post("/agent/run", response_model=AgentResponse)
async def run_agent(
    request: AgentRequest,
    http_request: Request,
):
    """Run an agent task with tool use."""
    user_id = http_request.headers.get("x-user-id") or request.user_id

    # Update request with user context
    request.user_id = user_id

    agent = Agent(provider=settings.DEFAULT_PROVIDER)
    return await agent.run(request)


@router.get("/tools")
async def list_tools():
    """List all available tools."""
    tools = tool_registry.get_all_tools()
    return {"tools": [t.model_dump() for t in tools]}


@router.post("/tools/register")
async def register_tool(tool: Tool):
    """Register a custom tool (for dynamic tool registration)."""
    # Note: This is a simplified version. In production, you'd want
    # to validate and store tool handlers properly.
    return {"status": "registered", "tool": tool.function.name}


@router.post("/tokens/count")
async def count_tokens(text: str, provider: Optional[str] = None):
    """Count tokens in text."""
    llm = get_provider(provider)
    count = llm.count_tokens(text)
    return {"text_length": len(text), "token_count": count}


@router.post("/agents/route-query")
async def agents_route_query(request: AgentRouteQueryRequest):
    """Route agent requests through the multi-provider router (isolated from chat)."""
    multi_router.set_user_api_keys(request.user_api_keys)
    result = multi_router.route_query(
        message=request.message,
        context=request.context,
        preferred_provider=request.preferred_provider,
        images=request.images,
    )
    multi_router.set_user_api_keys(None)
    return result


@router.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "service": "llm",
        "status": "ok",
        "providers": {
            "openai": bool(settings.OPENAI_API_KEY),
            "anthropic": bool(settings.ANTHROPIC_API_KEY),
        },
    }


@router.get("/providers")
async def providers_catalog(http_request: Request):
    """Live provider catalog — pings each API to confirm it's actually up.

    Returns every known provider with:
      - **live** availability (real HTTP ping, not just "key exists")
      - full model list
      - capabilities / strengths from the intelligent router
      - tier, description, default model
      - per-user BYOK status (has_user_key) when x-user-id header present
    """
    import asyncio
    import os
    import httpx
    from .services.intelligent_router import intelligent_router, ProviderTier

    user_id = http_request.headers.get("x-user-id")

    # ── Helpers ──────────────────────────────────────────────────
    # Pings use REAL chat completions (max_tokens=1) to detect quota
    # issues — matching provider_status_ws.py in chat_service.
    # Each returns (live: bool, models: list[str]).
    # Keys may be comma-separated; always split and use the first one.

    def _first_key(raw: str) -> str:
        if not raw:
            return ""
        return raw.split(",")[0].strip()

    # ── Model surfacing — live discovery is the source of truth ──
    # We no longer cap the catalog to a hand-maintained whitelist; every model
    # a live provider reports (that looks like a chat model per _is_chat_model)
    # is surfaced, so newly-released models appear organically once the
    # provider is keyed/enabled. BUILTIN_PROVIDERS is still used only for the
    # canonical default hint below.

    def _pick_default(provider_key: str, models: list) -> str:
        cfg = BUILTIN_PROVIDERS.get(provider_key)
        canonical_default = cfg.default_model if cfg else ""
        if canonical_default in models:
            return canonical_default
        return models[0] if models else canonical_default

    # ── Ping + fetch models per provider ──────────────────────────

    async def _check_openai() -> tuple:
        key = _first_key(settings.OPENAI_API_KEY or "")
        if not key:
            return False, []
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                # Ping with real completion
                pr = await c.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}",
                             "Content-Type": "application/json"},
                    json={"model": "gpt-3.5-turbo",
                          "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 1})
                live = pr.status_code == 200
                # Fetch real model list (works even if quota exceeded)
                mr = await c.get("https://api.openai.com/v1/models",
                                 headers={"Authorization": f"Bearer {key}"})
                models = []
                if mr.status_code == 200:
                    models = sorted(
                        {m["id"] for m in mr.json().get("data", [])
                         if _is_chat_model(m["id"])},
                        reverse=True)  # newest first (gpt-5 > gpt-4)
                return live, models
        except Exception:
            return False, []

    async def _check_groq() -> tuple:
        key = _first_key(settings.GROQ_API_KEY or "") or \
              _first_key(settings.GROQ_API_KEY_2 or "")
        if not key:
            return False, []
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                pr = await c.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}",
                             "Content-Type": "application/json"},
                    json={"model": "llama-3.3-70b-versatile",
                          "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 1})
                live = pr.status_code == 200
                mr = await c.get("https://api.groq.com/openai/v1/models",
                                 headers={"Authorization": f"Bearer {key}"})
                models = []
                if mr.status_code == 200:
                    models = sorted(
                        {m["id"] for m in mr.json().get("data", [])
                         if _is_chat_model(m["id"])})
                return live, models
        except Exception:
            return False, []

    async def _check_anthropic() -> tuple:
        key = _first_key(settings.ANTHROPIC_API_KEY or "")
        if not key:
            return False, []
        base_url = settings.ANTHROPIC_BASE_URL or "https://api.anthropic.com"
        base = base_url.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        messages_url = f"{base}/messages"
        models_url = f"{base}/models"
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                pr = await c.post(
                    messages_url,
                    headers={"x-api-key": key,
                             "anthropic-version": "2023-06-01",
                             "Content-Type": "application/json"},
                    json={"model": BUILTIN_PROVIDERS["anthropic"].default_model,
                          "max_tokens": 1,
                          "messages": [{"role": "user", "content": "hi"}]})
                live = pr.status_code == 200
                # Anthropic has a models endpoint now
                models = []
                try:
                    mr = await c.get(
                        models_url,
                        headers={"x-api-key": key,
                                 "anthropic-version": "2023-06-01"})
                    if mr.status_code == 200:
                        data = mr.json()
                        model_list = data.get("data", [])
                        models = sorted({m["id"] for m in model_list
                                        if "claude" in m.get("id", "").lower()})
                except Exception:
                    pass
                if models:
                    models = sorted(
                        {m for m in models if _is_chat_model(m)},
                        reverse=True) or models
                return live, models
        except Exception:
            return False, []

    async def _check_google() -> tuple:
        key = _first_key(settings.GOOGLE_API_KEY or "") or \
              _first_key(settings.GEMINI_API_KEY or "") or \
              _first_key(settings.GEMINI_API_KEY_2 or "")
        if not key:
            return False, []
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                pr = await c.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={key}",
                    headers={"Content-Type": "application/json"},
                    json={"contents": [{"parts": [{"text": "hi"}]}],
                          "generationConfig": {"maxOutputTokens": 1}})
                live = pr.status_code == 200
                mr = await c.get(
                    f"https://generativelanguage.googleapis.com/v1beta/models?key={key}")
                models = []
                if mr.status_code == 200:
                    for m in mr.json().get("models", []):
                        name = m.get("name", "")
                        mid = name.replace("models/", "")
                        if "generateContent" in \
                                str(m.get("supportedGenerationMethods", [])) \
                                and _is_chat_model(mid):
                            models.append(mid)
                    models = sorted(set(models), reverse=True)
                return live, models
        except Exception:
            return False, []

    async def _check_ollama() -> tuple:
        try:
            async with httpx.AsyncClient(timeout=2.0) as c:
                r = await c.get("http://172.19.0.1:11435/api/tags")
                if r.status_code == 200:
                    data = r.json()
                    models = [m.get("name", "") for m in data.get("models", [])
                              if m.get("name")]
                    return True, models
        except Exception:
            pass
        return False, []

    async def _fetch_user_byok_providers() -> set:
        if not user_id:
            return set()
        auth_url = os.getenv("AUTH_SERVICE_URL", "http://auth_service:8000")
        internal_key = os.getenv("AUTH_INTERNAL_SERVICE_KEY") or os.getenv("INTERNAL_SERVICE_KEY")
        headers = {"x-user-id": user_id}
        if internal_key:
            headers["x-internal-service-key"] = internal_key
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                r = await c.get(
                    f"{auth_url.rstrip('/')}/auth/internal/user-api-keys/{user_id}",
                    headers=headers)
                if r.status_code == 200:
                    return {k["provider"] for k in r.json().get("keys", []) if k.get("api_key")}
        except Exception:
            pass
        return set()

    # ── Provider probes (cached ~120s, user-agnostic) + BYOK (live, per-user) ──
    now = time.monotonic()
    if _provider_probe_cache["data"] and \
            now - _provider_probe_cache["ts"] < _PROBE_TTL_SECONDS:
        probes = _provider_probe_cache["data"]
    else:
        probes = await asyncio.gather(
            _check_openai(),
            _check_groq(),
            _check_anthropic(),
            _check_google(),
            _check_ollama(),
        )
        _provider_probe_cache["data"] = probes
        _provider_probe_cache["ts"] = now
    ((live_openai, openai_models),
     (live_groq, groq_models),
     (live_anthropic, anthropic_models),
     (live_google, google_models),
     (local_available, local_models)) = probes
    user_byok_providers = await _fetch_user_byok_providers()

    # Tier labels for the frontend
    tier_label = {
        ProviderTier.FAST: "fast",
        ProviderTier.BALANCED: "balanced",
        ProviderTier.QUALITY: "quality",
        ProviderTier.PREMIUM: "premium",
    }

    def _caps(key, fallback):
        p = intelligent_router.PROVIDERS.get(key)
        return p.strengths if p else fallback

    def _tier(key, fallback):
        p = intelligent_router.PROVIDERS.get(key)
        return tier_label.get(p.tier, fallback) if p else fallback

    providers = [
        {
            "id": "groq",
            "provider_key": "groq",
            "name": "Groq",
            "available": live_groq or ("groq" in user_byok_providers),
            "live": live_groq,
            "has_system_key": bool(settings.GROQ_API_KEY or settings.GROQ_API_KEY_2),
            "has_user_key": "groq" in user_byok_providers,
            "model": _pick_default("groq", groq_models),
            "models": groq_models,
            "description": "Ultra-fast inference on open-source models",
            "capabilities": _caps("groq", ["speed", "chat"]),
            "tier": _tier("groq", "fast"),
            "uses_credits": True,
            "supports_byok": True,
        },
        {
            "id": "openai",
            "provider_key": "openai",
            "name": "OpenAI",
            "available": live_openai or ("openai" in user_byok_providers),
            "live": live_openai,
            "has_system_key": bool(settings.OPENAI_API_KEY),
            "has_user_key": "openai" in user_byok_providers,
            "model": _pick_default("openai", openai_models),
            "models": openai_models,
            "description": "GPT-4o and family — strong at code, reasoning, creativity",
            "capabilities": _caps("chatgpt", ["code", "reasoning"]),
            "tier": _tier("chatgpt", "quality"),
            "uses_credits": True,
            "supports_byok": True,
        },
        {
            "id": "anthropic",
            "provider_key": "anthropic",
            "name": settings.ANTHROPIC_PROVIDER_NAME if settings.ANTHROPIC_BASE_URL else "Anthropic",
            "available": live_anthropic or ("anthropic" in user_byok_providers),
            "live": live_anthropic,
            "has_system_key": bool(settings.ANTHROPIC_API_KEY),
            "has_user_key": "anthropic" in user_byok_providers,
            "model": _pick_default("anthropic", anthropic_models),
            "models": anthropic_models,
            "description": "Claude — best reasoning, analysis, safety, and long-form",
            "capabilities": _caps("claude", ["reasoning", "analysis"]),
            "tier": _tier("claude", "premium"),
            "uses_credits": True,
            "supports_byok": True,
            "base_url": settings.ANTHROPIC_BASE_URL or None,
        },
        {
            "id": "tokenrouter",
            "provider_key": "tokenrouter",
            "name": "TokenRouter (72 Models)",
            "available": bool(os.getenv("TOKENROUTER_API_KEY")),
            "live": bool(os.getenv("TOKENROUTER_API_KEY")),
            "has_system_key": bool(os.getenv("TOKENROUTER_API_KEY")),
            "has_user_key": "tokenrouter" in user_byok_providers,
            "model": "google/gemini-3-flash-preview",
            "models": [
                "anthropic/claude-opus-4.7", "anthropic/claude-opus-4.6", "anthropic/claude-opus-4.5",
                "anthropic/claude-sonnet-4.6", "anthropic/claude-sonnet-4.5", "anthropic/claude-sonnet-4",
                "anthropic/claude-haiku-4.5", "openai/gpt-5.5", "openai/gpt-5.4", "openai/gpt-5.2",
                "openai/gpt-5-mini", "openai/gpt-4o-mini", "x-ai/grok-4.3", "x-ai/grok-4.20-beta",
                "x-ai/grok-4.1-fast", "google/gemini-3.1-pro-preview", "google/gemini-3-flash-preview",
                "deepseek/deepseek-v4-pro", "deepseek/deepseek-v4-flash", "deepseek/deepseek-v3.2",
                "z-ai/glm-5.1", "z-ai/glm-5", "z-ai/glm-5-turbo", "z-ai/glm-4.7", "z-ai/glm-4.6",
                "z-ai/glm-4.6v", "z-ai/glm-4.5-air", "qwen/qwen3.6-plus", "qwen/qwen3.5-plus-02-15",
                "qwen/qwen3.5-flash", "qwen/qwen3.5-397b-a17b", "qwen/qwen3.5-122b-a10b",
                "qwen/qwen3.5-35b-a3b", "qwen/qwen3.5-9b", "moonshotai/kimi-k2.6", "moonshotai/kimi-k2.5",
                "minimax/minimax-m2.7", "minimax/minimax-m2.7-highspeed", "minimax/minimax-m2.5",
                "minimax/minimax-m2.1", "minimax/minimax-m2.1-highspeed", "minimax/minimax-m2-her",
                "xiaomi/mimo-v2.5-pro", "xiaomi/mimo-v2.5", "xiaomi/mimo-v2-pro", "xiaomi/mimo-v2-omni",
                "xiaomi/mimo-v2-flash", "stepfun/step-3.5-flash", "mistralai/devstral-2512",
                "nvidia/nemotron-3-super-120b-a12b", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                "openai/gpt-5.3-codex", "openai/gpt-5.2-codex", "openai/gpt-5.1-codex-max",
                "openai/gpt-5.1-codex-mini", "qwen/qwen3-coder-next",
                "openai/gpt-5.4-image-2", "openai/gpt-5-image", "openai/gpt-5-image-mini",
                "google/gemini-3.1-flash-image-preview", "google/gemini-3-pro-image-preview",
                "google/gemini-2.5-flash-image", "bytedance-seed/seedream-4.5",
                "happyhorse-1.0-i2v", "happyhorse-1.0-t2v", "dreamina-seedance-2-0-260128",
                "dreamina-seedance-2-0-fast-260128", "kling-v3", "kling-v2-6", "MiniMax-Hailuo-2.3",
                "openai/gpt-audio", "openai/gpt-audio-mini",
            ],
            "description": "TokenRouter — 72 models (text, image, video, audio) via single API key",
            "capabilities": ["reasoning", "coding", "vision", "tools", "image", "video", "audio"],
            "tier": "premium",
            "uses_credits": True,
            "supports_byok": True,
            "base_url": "https://api.tokenrouter.com/v1",
            "model_categories": {"text": 55, "image": 7, "video": 7, "audio": 2},
        },
        {
            "id": "google",
            "provider_key": "google",
            "name": "Gemini",
            "available": live_google or ("google" in user_byok_providers),
            "live": live_google,
            "has_system_key": bool(settings.GOOGLE_API_KEY or settings.GEMINI_API_KEY or settings.GEMINI_API_KEY_2),
            "has_user_key": "google" in user_byok_providers,
            "model": _pick_default("google", google_models),
            "models": google_models,
            "description": "Gemini — fast, multimodal, 1M context window",
            "capabilities": _caps("gemini", ["long_context", "multimodal"]),
            "tier": _tier("gemini", "balanced"),
            "uses_credits": True,
            "supports_byok": True,
        },
        {
            "id": "local",
            "provider_key": "local",
            "name": "Local LLM",
            "available": local_available,
            "live": local_available,
            "has_system_key": False,
            "has_user_key": False,
            "model": local_models[0] if local_models else None,
            "models": local_models,
            "description": "Self-hosted models via Ollama — no API key needed",
            "capabilities": ["speed", "privacy", "offline"],
            "tier": "local",
            "uses_credits": False,
            "supports_byok": False,
        },
    ]

    # Default = first AVAILABLE provider (not hardcoded)
    available_ids = [p["id"] for p in providers if p["available"]]
    first_available = available_ids[0] if available_ids else "groq"

    fallback_chain = list(available_ids)
    fallback_chain_provider_keys = list(available_ids)

    return {
        "providers": providers,
        "default": first_available,
        "fallback_chain": fallback_chain,
        "fallback_chain_provider_keys": fallback_chain_provider_keys,
    }


@router.get("/models")
async def list_models(http_request: Request, provider: Optional[str] = None):
    """List available models by fetching real data from /providers.

    No hardcoded model lists — delegates to providers_catalog which
    pings each API and returns real model lists.
    """
    catalog = await providers_catalog(http_request)
    providers_data = catalog.get("providers", []) if isinstance(catalog, dict) else catalog.body if hasattr(catalog, 'body') else []

    alias_map = {"chatgpt": "openai", "gpt": "openai", "gemini": "google", "claude": "anthropic"}

    if provider:
        normalized = provider.lower()
        key = alias_map.get(normalized, normalized)
        matched = next((p for p in providers_data if p["id"] == key), None)
        models = matched["models"] if matched else []
        return {"models": [{"id": m, "provider": key} for m in models]}

    result = []
    for p in providers_data:
        for m in p.get("models", []):
            result.append({"id": m, "provider": p["id"]})
    return {"models": result}


# ============================================================================
# AI INTENT CLASSIFICATION (for frontend IntentClassifier)
# ============================================================================

from pydantic import BaseModel
from typing import List, Dict, Any
from enum import Enum


class UserIntent(str, Enum):
    CREATE_FILE = "create_file"
    MODIFY_FILE = "modify_file"
    DELETE_FILE = "delete_file"
    RUN_COMMAND = "run_command"
    EXPLAIN_CODE = "explain_code"
    REFACTOR = "refactor"
    DEBUG = "debug"
    SEARCH = "search"
    NAVIGATE = "navigate"
    CHAT = "chat"
    UNKNOWN = "unknown"


class IntentClassificationRequest(BaseModel):
    input: str
    context: Optional[Dict[str, Any]] = None
    prompt: Optional[str] = None


class IntentClassificationResponse(BaseModel):
    intent: str
    confidence: float
    targets: List[str]
    parameters: Dict[str, Any]
    reasoning: Optional[str] = None


@router.post("/ai/classify-intent", response_model=IntentClassificationResponse)
async def classify_intent(
    request: IntentClassificationRequest,
    http_request: Request,
):
    """Classify user intent for IDE operations.
    
    Uses pattern matching first, falls back to LLM for complex cases.
    """
    import re
    
    user_input = request.input.lower()
    context = request.context or {}
    
    # Pattern-based classification (fast path)
    intent_patterns = {
        UserIntent.CREATE_FILE: [
            r'\b(create|add|make|generate|scaffold)\s+(a\s+)?(new\s+)?(file|component|page|function|class|module)',
            r'\bnew\s+(file|component|class)',
        ],
        UserIntent.MODIFY_FILE: [
            r'\b(modify|update|change|edit|fix|refactor|improve)\s+(the\s+)?(code|file|function|class)',
            r'\b(add|insert|append)\s+.+\s+(to|in)\s+',
        ],
        UserIntent.DELETE_FILE: [
            r'\b(delete|remove|drop)\s+(the\s+)?(file|function|class|component)',
        ],
        UserIntent.RUN_COMMAND: [
            r'\b(run|execute|build|test|deploy|install|start|stop)',
            r'\bnpm\s+',
            r'\bpython\s+',
            r'\bgit\s+',
        ],
        UserIntent.EXPLAIN_CODE: [
            r'\b(explain|what\s+is|what\s+does|how\s+does|tell\s+me\s+about|describe)',
            r'\bwhat\s+.+\s+mean',
        ],
        UserIntent.REFACTOR: [
            r'\b(refactor|restructure|reorganize|clean\s*up|optimize)',
            r'\bextract\s+(function|method|component)',
        ],
        UserIntent.DEBUG: [
            r'\b(debug|fix|resolve)\s+(the\s+)?(bug|error|issue|problem)',
            r'\bwhy\s+.+\s+(not\s+working|failing|broken)',
        ],
        UserIntent.SEARCH: [
            r'\b(find|search|locate|where\s+is)',
            r'\bgrep\s+',
        ],
        UserIntent.NAVIGATE: [
            r'\b(go\s+to|open|show|navigate\s+to)',
            r'\bjump\s+to',
        ],
        UserIntent.CHAT: [
            r'\b(hi|hello|hey|thanks|thank\s+you)',
            r'^(yes|no|ok|okay|sure)$',
        ],
    }
    
    # Check patterns
    detected_intent = UserIntent.UNKNOWN
    max_confidence = 0.0
    
    for intent, patterns in intent_patterns.items():
        for pattern in patterns:
            if re.search(pattern, user_input, re.IGNORECASE):
                confidence = 0.85  # Pattern match confidence
                if confidence > max_confidence:
                    max_confidence = confidence
                    detected_intent = intent
                break
    
    # Extract targets (file paths, function names, etc.)
    targets = []
    
    # Look for file paths
    file_patterns = [
        r'[\'"]([^\'\"]+\.(py|js|ts|tsx|jsx|json|md|txt|yaml|yml|css|html))[\'"]',
        r'(\S+\.(py|js|ts|tsx|jsx|json|md|txt|yaml|yml|css|html))',
    ]
    for pattern in file_patterns:
        matches = re.findall(pattern, user_input)
        targets.extend([m[0] if isinstance(m, tuple) else m for m in matches])
    
    # Look for function/class names in context
    if context.get("activeFile"):
        targets.append(context["activeFile"].get("path", ""))
    
    # Extract parameters
    parameters = {}
    
    # Look for language specifications
    lang_match = re.search(r'\b(python|javascript|typescript|react|vue|node)', user_input, re.IGNORECASE)
    if lang_match:
        parameters["language"] = lang_match.group(1).lower()
    
    # Look for specific actions
    if detected_intent == UserIntent.RUN_COMMAND:
        cmd_match = re.search(r'(npm|yarn|python|pip|git)\s+(\S+)', user_input)
        if cmd_match:
            parameters["command"] = f"{cmd_match.group(1)} {cmd_match.group(2)}"
    
    # If low confidence and we have LLM available, use it for better classification
    if max_confidence < 0.5 and settings.OPENAI_API_KEY:
        try:
            provider = get_provider("openai")
            classification_prompt = f"""Classify this user request into one of these intents:
- create_file: Creating new files or components
- modify_file: Editing existing code
- delete_file: Removing files
- run_command: Executing terminal commands
- explain_code: Asking for explanations
- refactor: Code restructuring
- debug: Fixing bugs
- search: Finding code
- navigate: Opening files
- chat: General conversation
- unknown: Cannot determine

User request: "{request.input}"

Respond with JSON: {{"intent": "...", "confidence": 0.0-1.0, "reasoning": "..."}}"""
            
            llm_request = ChatCompletionRequest(
                messages=[{"role": "user", "content": classification_prompt}],
                model="gpt-3.5-turbo",
                temperature=0.1,
                max_tokens=200,
            )
            
            response = await provider.chat_completion(llm_request)
            
            # Parse LLM response
            import json
            try:
                llm_result = json.loads(response.choices[0].message.content)
                detected_intent = UserIntent(llm_result.get("intent", "unknown"))
                max_confidence = llm_result.get("confidence", 0.7)
            except:
                pass  # Keep pattern-based result
                
        except Exception as e:
            # Fall back to pattern-based result
            pass
    
    return IntentClassificationResponse(
        intent=detected_intent.value,
        confidence=max_confidence if max_confidence > 0 else 0.5,
        targets=list(set(targets)),  # Deduplicate
        parameters=parameters,
        reasoning=f"Classified based on {'pattern matching' if max_confidence >= 0.5 else 'heuristics'}"
    )
