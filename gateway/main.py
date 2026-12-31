import asyncio
import os
import json
import random
import time
import openai
from typing import Literal
import redis.asyncio as redis

from fastapi import HTTPException
from dotenv import load_dotenv
from fastapi import FastAPI
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse

load_dotenv()
app = FastAPI(title="LLM Gateway")

redis_client = redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
REDIS_RATE_LIMIT = 10 # requests
REDIS_WINDOW = 60  # seconds 

default_models = {
    "gemini": os.environ["GEMINI_MODEL"],
    "ollama": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
    "fake": os.getenv("FAKE_MODEL", "fake-model")
}

providers = {
    "gemini" : AsyncOpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.environ["GEMINI_API_KEY"],
        max_retries=0,
        timeout=60,
    ),
    "ollama": AsyncOpenAI(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        api_key="ollama",
        max_retries=0,
        timeout=60,
    ),
    "fake": AsyncOpenAI(
        base_url="http://localhost:9000/v1",
        api_key="fake",
        max_retries=0,
        timeout=5,
    )   
}

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    team: str
    model: str | None = None
    stream: bool = False
    messages: list[Message] = Field(min_length=1)
    provider: Literal["gemini", "ollama", "fake"] = "gemini"

class CircuitOpenError(Exception):
    """Raised when we skip a provider because its breaker is open."""

class CircuitBreaker:
    def __init__(self, name: str, max_failures: int = 5, failure_window: float = 60.0, reset_timeout: float = 30.0):
        self.name = name
        self.max_failures = max_failures
        self.failure_window = failure_window
        self.reset_timeout = reset_timeout
        self.failures = 0
        self.first_failure_time = None
        self.last_failure_time = None
        self.state = "closed"  # can be "closed", "open", or "half-open"

    def allow_request(self) -> bool:
        if self.state == "open":
            if time.time() - self.last_failure_time >= self.reset_timeout:
                self.state = "half-open"
                return True
            return False
        elif self.state == "half-open":
            return False
        else:
            return True

    def record_failure(self):
        now = time.time()
        if not self.first_failure_time or now - self.first_failure_time > self.failure_window:
            self.first_failure_time = now
            self.failures = 0
        self.failures += 1

        self.last_failure_time = now

        if self.state == "half-open" or self.failures >= self.max_failures:
            self.state = "open"

    def record_success(self):
        if self.state == "half-open":
            self.state = "closed"
            self.failures = 0
            self.first_failure_time = None
            self.last_failure_time = None

breakers = {name:CircuitBreaker(name) for name in providers}

RETRYABLE = (
    openai.RateLimitError,         # 429
    openai.InternalServerError,    # 5xx
    openai.APIConnectionError,     # network errors and timeouts
)

async def check_rate_limit(team: str):
    key = f"team_rate:{team}"
    count = await redis_client.incr(key) # redis initializes the key to 0 if it doesn't exist, then increments it
    await redis_client.expire(key, REDIS_WINDOW, nx=True) # set the expiration time for the key only for first time it's created so every request doesnt restart timer
    if count > REDIS_RATE_LIMIT:
        wait = await redis_client.ttl(key)
        raise HTTPException(429, f"{team} is over its limit", headers={"Retry-After": str(max(wait, 1))})
    
async def call_with_retry(fn, max_tries: int = 3, base_delay: float = 1.0):
    for attempt in range(max_tries):
        try:
            return await fn()
        except RETRYABLE as e:
            if attempt == max_tries - 1:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0, 0.5)  # Exponential backoff + jitter
            print(f"Retrying after {delay} seconds due to error: {e}")
            await asyncio.sleep(delay)

async def call_provider(name, fn):
    breaker = breakers[name]

    if not breaker.allow_request():
        raise CircuitOpenError(f"Circuit breaker for {name} is open.")
    try:
        result = await call_with_retry(fn)
        breaker.record_success()
        return result
    except RETRYABLE as e:
        breaker.record_failure()
        raise e
    except openai.APIStatusError as e:
        breaker.record_success()
        raise e

FALLBACK = "ollama"

async def call_provider_fallback(name, model, fn):
    try:
        return name, await call_provider(name, lambda: fn(providers[name], model))
    except (CircuitOpenError, *RETRYABLE):
        if name == FALLBACK:
            raise
        else:
            return FALLBACK, await call_provider(FALLBACK, lambda: fn(providers[FALLBACK], default_models[FALLBACK]))
    
async def stream_response_generator(stream, start_time):
    first = True
    try:
        async for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    if first:
                        first = False
                        print(f"Time taken: {time.perf_counter() - start_time}s")
                    sse_frame = json.dumps({"delta":delta}) # Generating SSE response
                    yield f"data: {sse_frame}\n\n" # Actual response sent back to caller
        yield "data: [DONE]\n\n"
    except Exception as e:
        error_frame = json.dumps({"error": str(e)})
        yield f"data: {error_frame}\n\n"
    finally:
        await stream.close()

@app.post("/v1/chat")
async def chat(req: ChatRequest):
    await check_rate_limit(req.team) # raises error if over limit else continues to call provider and stuff as usual
    model = req.model or default_models.get(req.provider)

    if req.stream:
        # Streaming response
        start = time.perf_counter()
        name, response_stream = await call_provider_fallback(
            req.provider,
            model,
            lambda provider, model: provider.chat.completions.create(
                model=model,
                messages=[m.model_dump() for m in req.messages],
                stream=True
            )
        )
        return StreamingResponse(
            content=stream_response_generator(response_stream, start),
            media_type="text/event-stream"
        )
    else:
        # Non-streaming response
        name, response = await call_provider_fallback(
            req.provider,
            model,
            lambda provider, model: provider.chat.completions.create(
                model=model,
                messages=[m.model_dump() for m in req.messages]
            )
        )
        return {
            "provider": name,
            "model": response.model,
            "content": response.choices[0].message.content,
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }
        }