import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

app = FastAPI()
state = {"mode": "ok", "calls": 0}

@app.post("/admin/mode/{mode}")
async def set_mode(mode: str):
    state["mode"] = mode
    state["calls"] = 0
    return state

@app.get("/admin/calls")
async def get_calls():
    return state["calls"]

@app.post("/v1/chat/completions")
async def completions(body: dict):
    state["calls"] += 1
    mode = state["mode"]

    if mode == "slow":
        await asyncio.sleep(30)
    if mode == "flaky" and state["calls"] <= 2:
        mode = "503"    # fail twice, then succeed
    if mode.isdigit():
        return JSONResponse({"error": {"message": f"fake {mode}"}}, status_code=int(mode))       

    return {
        "model": body.get("model"),
        "choices": [
            {
                "message": {
                    "content": "Hello from fake"
                }
            }
        ],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8
        }
    }