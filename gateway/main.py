import asyncio
import os
import json
import random
import time
import openai
import hashlib
import redis.asyncio as redis

from typing import Literal
from fastapi import HTTPException
from dotenv import load_dotenv
from fastapi import FastAPI
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse

load_dotenv()
app = FastAPI(title="LLM Gateway")

redis_client = redis.from_url(os.environ["REDIS_URL"], decode_responses=True)

# Rate limiting configuration
# REDIS_RATE_LIMIT = 10 # requests
# REDIS_WINDOW = 60  # seconds 

# Token Bucket configuration
REDIS_BUCKET_SIZE = 10 # most tokens a team can have at once
REDIS_REFILL_RATE = 10/60 # tokens added per min

CACHE_TTL = 60 * 60  # 1 hr

# Lua script for token bucket rate limiting
TOKEN_BUCKET = redis_client.register_script("""
local size = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local time = redis.call('TIME')
local now = tonumber(time[1]) + tonumber(time[2]) / 1000000

-- read what we saved last time (a new team starts with a full bucket)
local saved = redis.call('HMGET', KEYS[1], 'tokens', 'last_refill')
local tokens = tonumber(saved[1]) or size
local last_refill = tonumber(saved[2]) or now

-- add the tokens that dripped in since then, up to the bucket size
tokens = math.min(size, tokens + (now - last_refill) * rate)

-- take one, or work out how long until there is one
local wait = 0
if tokens >= 1 then
    tokens = tokens - 1
else
    wait = math.ceil((1 - tokens) / rate)
end

redis.call('HSET', KEYS[1], 'tokens', tokens, 'last_refill', now)
redis.call('EXPIRE', KEYS[1], math.ceil(size / rate))
return wait
""")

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

class ProviderKeyError(Exception):
    """The gateway's own API key was rejected."""

def is_provider_key_error(e: openai.APIStatusError) -> bool:
    if e.status_code in (401, 403):
        return True  
    return e.status_code == 400 and "api key" in e.response.text.lower()

breakers = {name:CircuitBreaker(name) for name in providers}

RETRYABLE = (
    openai.RateLimitError,         # 429
    openai.InternalServerError,    # 5xx
    openai.APIConnectionError,     # network errors and timeouts
)

# RATE LIMITING FUNCTION - Issue is a team can send 10 requests at the end of one minute and 10 more as soon as the counter resets. That's 20 in a couple of seconds, double the limit.
# async def check_rate_limit(team: str):
#     key = f"team_rate:{team}"
#     count = await redis_client.incr(key) # redis initializes the key to 0 if it doesn't exist, then increments it
#     await redis_client.expire(key, REDIS_WINDOW, nx=True) # set the expiration time for the key only for first time it's created so every request doesnt restart timer
#     if count > REDIS_RATE_LIMIT:
#         wait = await redis_client.ttl(key)
#         raise HTTPException(429, f"{team} is over its limit", headers={"Retry-After": str(max(wait, 1))})

# TOKEN BUCKET RATE LIMITING FUNCTION - This is a better approach as it allows for a more even distribution of requests over time.
async def check_rate_limit(team: str): 
    # Lua script will return the number of seconds to wait if the request exceeds the limit, otherwise it returns 0 - called like a function.
    wait = await TOKEN_BUCKET(keys=[f"bucket:{team}"], args=[REDIS_BUCKET_SIZE, REDIS_REFILL_RATE])
    if wait > 0:
        raise HTTPException(429, f"{team} is over its limit", headers={"Retry-After": str(max(wait, 1))})

# Cache return if same request made by same team within 1 hr. Cache key is hash of team + model + messages.
def generate_cache_key(req: ChatRequest, model: str) -> str:
    # Create a unique string based on team, model, and messages
    unique_string = json.dumps([req.provider, model, [m.dict() for m in req.messages]])
    # Generate a SHA256 hash of the unique string
    return f"cache:{req.team}:{hashlib.sha256(unique_string.encode()).hexdigest()}"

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
        if is_provider_key_error(e):
            print(f"!!! {name} REJECTED OUR API KEY. Check .env !!!")
            raise ProviderKeyError(f"Provider {name} rejected the gateway's API key.")
        raise e

FALLBACK = "ollama"

async def call_provider_fallback(name, model, fn):
    try:
        return name, await call_provider(name, lambda: fn(providers[name], model))
    except (CircuitOpenError, ProviderKeyError, *RETRYABLE):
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
        # Non-streaming response with caching
        key = generate_cache_key(req, model)
        saved_response = await redis_client.get(key)
        if saved_response:
            return {**json.loads(saved_response), "cached": True}

        name, response = await call_provider_fallback(
            req.provider,
            model,
            lambda provider, model: provider.chat.completions.create(
                model=model,
                messages=[m.model_dump() for m in req.messages]
            )
        )
        result ={
            "provider": name,
            "model": response.model,
            "content": response.choices[0].message.content,
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }
        }
        if name == req.provider: # If the provider used is the same as requested, cache the result and ignore the fallback provider's result. This ensures that we only cache results from the requested provider.
            await redis_client.set(key, json.dumps(result), ex=CACHE_TTL)
        return {**result, "cached": False}