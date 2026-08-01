"""FastAPI web server for the SOP Compliance Assistant."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import AUDIT_LOG_PATH, SOP_DOCS_DIR, load_env
from service import run_pipeline, state_to_response, submit_human_review
from state import SOPAssistantState

WEB_DIR = Path(__file__).parent
STATIC_DIR = WEB_DIR / "static"

load_env()

app = FastAPI(
    title="SOP Compliance Assistant",
    description="Multi-agent SOP compliance demo powered by LangGraph and Grok",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)


class ReviewRequest(BaseModel):
    result: dict
    decision: str = Field(..., pattern="^(approve|reject)$")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/query")
async def query(req: QueryRequest) -> dict:
    try:
        state: SOPAssistantState = run_pipeline(req.question)
        return {"ok": True, "data": state_to_response(state), "raw_state": state}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/review")
async def review(req: ReviewRequest) -> dict:
    try:
        state: SOPAssistantState = req.result  # type: ignore[assignment]
        updated = submit_human_review(state, req.decision)
        return {"ok": True, "data": state_to_response(updated), "raw_state": updated}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/audit")
async def audit(limit: int = 50) -> dict:
    entries: list[dict] = []
    if AUDIT_LOG_PATH.exists():
        lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
        for line in lines[-limit:]:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return {"ok": True, "entries": list(reversed(entries))}


@app.get("/api/sops")
async def list_sops() -> dict:
    docs = []
    for path in sorted(SOP_DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = path.stem.replace("_", " ")
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        docs.append({"id": path.stem, "title": title, "filename": path.name})
    return {"ok": True, "documents": docs}


def main() -> None:
    import uvicorn

    uvicorn.run(
        "web.server:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
