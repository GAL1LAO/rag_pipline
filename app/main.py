from fastapi import FastAPI, Request
from model import Model

app = FastAPI()
rag = Model()

@app.on_event("startup")
async def on_app_start():
    rag.setup()

@app.post("/answer")
async def answer(request: Request):
    request_content = await request.json()
    return rag.answer(request_content["question"])
