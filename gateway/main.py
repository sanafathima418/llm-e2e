import os
import json
import time
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse

load_dotenv()
app = FastAPI(title="LLM Gateway")

default_models = {
    "gemini": os.environ.get("GEMINI_MODEL", "gemini-1.5-turbo"),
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
        timeout=60,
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

async def stream_response_generator(stream, start_time):
    first = True
    try:
        async for chunk in stream:
            if chunk.choices[0]:
                delta = chunk.choices[0].delta.content
                if delta:
                    if first:
                        first = False
                        print(f"Time taken: {time.perf_counter() - start_time}s")
                    sse_frame = json.dumps({"delta":delta}) # Generating SSE response
                    yield f"data: {sse_frame}\n\n" # Actual response sent back to caller
    except Exception as e:
        error_frame = json.dumps({"error": str(e)})
        yield f"data: {error_frame}\n\n"
    finally:
        stream.close()

@app.post("/v1/chat")
async def chat(req: ChatRequest):
    model = req.model or default_models.get(req.provider)
    provider = providers.get(req.provider)

    if req.stream:
        # Streaming response
        start = time.perf_counter()
        response_stream = await provider.chat.completions.create(
            model=model,
            messages=[m.model_dump() for m in req.messages],
            stream=True
        )
        return StreamingResponse(
            content=stream_response_generator(response_stream, start),
            media_type="text/event-stream"
        )
    else:
        # Non-streaming response
        response = await provider.chat.completions.create(
            model=model,
            messages=[m.model_dump() for m in req.messages],
        )
        return {
            "provider": req.provider,
            "model": model,
            "content": response.choices[0].message.content,
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }
        }