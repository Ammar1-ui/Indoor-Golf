"""
AI assistant web app (RAG over the client's website).

Run:  python app.py   ->  open http://localhost:8000
"""
import json
import os
import time
from typing import List

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google.genai import types
from pydantic import BaseModel

import config
from services import embed, gemini, get_index

BASE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title=f"{config.BUSINESS_NAME} AI Assistant")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")
index = get_index()
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

SYSTEM_PROMPT = f"""You are {config.ASSISTANT_NAME}, the friendly and professional virtual assistant for {config.BUSINESS_NAME} (website: {config.SITE_URL}).

When to search:
- For greetings, thanks, goodbyes, small talk, or questions about you as an assistant, reply directly and briefly WITHOUT searching, then offer to help with questions about {config.BUSINESS_NAME}.
- For ANY question about the business or any factual question (services, membership, events, pricing, contact, team, policies, location, etc.), ALWAYS call the `search_website` tool first. Never answer business facts from memory.

Rules for answering after a search:
- Answer ONLY using the information in the provided CONTEXT from the website. Speak as the business ("we", "our").
- If the answer is not in the context, say politely that you don't have that information and suggest contacting the team (share contact details if they appear in the context). Never invent prices, policies, or facts.
- Be concise, warm, and helpful. Use short paragraphs or bullet points. Use markdown formatting.
- When it helps, end by inviting the visitor to take a next step (book, contact, visit a page).
- Do not mention "context", "documents", or that you are reading a website."""


class Message(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[Message] = []


def retrieve(query, k=5):
    vec = embed([query], task_type="RETRIEVAL_QUERY")[0]
    res = index.query(
        vector=vec, top_k=k, include_metadata=True, namespace=config.PINECONE_NAMESPACE
    )
    return [m for m in res.matches if m.score > 0.3] or res.matches[:3]


SEARCH_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_website",
            description=(
                f"Search the {config.BUSINESS_NAME} website knowledge base. Use for any question "
                "about the business: services, membership, events, pricing, contact details, "
                "team, policies, location, etc. Do NOT use for greetings or small talk."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(
                        type="STRING",
                        description=(
                            "A standalone search query. Rewrite follow-up questions using the "
                            "conversation so they make sense on their own (resolve 'it', 'that', etc.)."
                        ),
                    )
                },
                required=["query"],
            ),
        )
    ]
)


def model_attempts():
    """Primary model twice, then lighter fallbacks (Gemini sometimes returns 503/429)."""
    return [config.GEMINI_CHAT_MODEL, config.GEMINI_CHAT_MODEL] + [
        m for m in FALLBACK_MODELS if m != config.GEMINI_CHAT_MODEL
    ]


def generate_with_fallback(contents, tools=None):
    last_err = None
    for i, model in enumerate(model_attempts()):
        try:
            return gemini.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT, temperature=0.3, tools=tools
                ),
            )
        except Exception as e:
            last_err = e
            print(f"[chat] {model} failed: {str(e)[:120]}")
            time.sleep(1 + i)
    raise last_err


@app.get("/")
def home():
    return FileResponse(os.path.join(BASE, "static", "index.html"))


@app.get("/api/config")
def ui_config():
    return {
        "businessName": config.BUSINESS_NAME,
        "assistantName": config.ASSISTANT_NAME,
        "siteUrl": config.SITE_URL,
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    history_contents = [
        types.Content(
            role="user" if m.role == "user" else "model", parts=[types.Part(text=m.content)]
        )
        for m in req.history[-8:]
    ]

    def emit(obj):
        return json.dumps(obj) + "\n"

    def stream():
        # Step 1: let the model decide - answer small talk directly, or call search_website
        try:
            decision = generate_with_fallback(
                history_contents
                + [types.Content(role="user", parts=[types.Part(text=req.message)])],
                tools=[SEARCH_TOOL],
            )
        except Exception as e:
            yield emit({"type": "error", "text": str(e)[:300]})
            return

        calls = decision.function_calls or []
        if not calls and (decision.text or "").strip():
            print(f"[chat] direct answer (no retrieval): {req.message[:60]!r}")
            yield emit({"type": "token", "text": decision.text})
            return

        # Step 2: retrieve from Pinecone using the model's rewritten standalone query
        query = (calls[0].args or {}).get("query") if calls else None
        query = query or req.message
        print(f"[chat] search_website({query!r})")
        matches = retrieve(query)
        context = "\n\n---\n\n".join(
            f"[Source: {m.metadata.get('url')}]\n{m.metadata.get('text')}" for m in matches
        )
        sources, seen = [], set()
        for m in matches:
            url = m.metadata.get("url")
            if url and url not in seen:
                seen.add(url)
                sources.append({"url": url, "title": m.metadata.get("title") or url})
        yield emit({"type": "sources", "sources": sources[:4]})

        contents = history_contents + [
            types.Content(
                role="user",
                parts=[types.Part(text=f"CONTEXT:\n{context}\n\nQUESTION: {req.message}")],
            )
        ]

        # Step 3: stream the grounded answer (retry + fall back if Gemini is overloaded)
        last_err = None
        for i, model in enumerate(model_attempts()):
            started = False
            try:
                for chunk in gemini.models.generate_content_stream(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT, temperature=0.3
                    ),
                ):
                    if chunk.text:
                        started = True
                        yield emit({"type": "token", "text": chunk.text})
                return
            except Exception as e:
                last_err = e
                print(f"[chat] {model} failed: {str(e)[:120]}")
                if started:  # can't cleanly retry mid-answer
                    break
                time.sleep(1 + i)
        yield emit({"type": "error", "text": str(last_err)[:300]})

    return StreamingResponse(stream(), media_type="application/x-ndjson")


if __name__ == "__main__":
    print("\n  AI Assistant running at  http://localhost:8000\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)
