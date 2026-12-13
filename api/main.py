import os
import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from model import ModelRuntime

app = FastAPI(title="Bachi AI API", version="0.1.0")
runtime = None
load_error = None
rate_lock = Lock()
requests_by_ip = defaultdict(deque)

class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=1500)

class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=8)
    max_tokens: int = Field(default=80, ge=1, le=100)

@app.on_event("startup")
def load_model():
    global runtime, load_error
    try:
        runtime = ModelRuntime()
        load_error = None
    except Exception as exc:
        load_error = f"{type(exc).__name__}: {exc}"
        print(f"MODEL_LOAD_ERROR: {load_error}", flush=True)

@app.get("/health")
def health():
    return {"status": "ready" if runtime else "model_unavailable",
            "model": "Bachi 100 MB Transformer", "offline_on_server": True,
            "error": load_error}

@app.post("/v1/chat")
def chat(payload: ChatRequest, request: Request):
    if runtime is None:
        raise HTTPException(status_code=503, detail="Bachi model is not loaded.")
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    with rate_lock:
        q = requests_by_ip[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= 12:
            raise HTTPException(status_code=429, detail="Rate limit: try again in one minute.")
        q.append(now)
    messages = [m.model_dump() for m in payload.messages]
    if messages[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="The last message must be from the user.")
    answer = runtime.reply(messages, payload.max_tokens)
    return {"reply": answer, "model": "bachi-100m-transformer"}
