from __future__ import annotations

import os
from enum import StrEnum
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .infrai_gateway import InfraiError, InfraiGateway


COLLECTION = "nonprofit-operations"
EMBEDDING_DIMENSION = 1536


class DocumentKind(StrEnum):
    DONOR_RECEIPT = "donor_receipt"
    VOLUNTEER_REMINDER = "volunteer_reminder"
    CAMPAIGN_REPORT = "campaign_report"


class IndexDocumentRequest(BaseModel):
    record_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    kind: DocumentKind
    pdf: str = Field(min_length=1, description="PDF URL or base64 document value")


class IndexedDocument(BaseModel):
    record_id: str
    kind: DocumentKind
    characters_indexed: int


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3)
    candidates: int = Field(default=5, ge=1, le=20)


class DocumentAnswer(BaseModel):
    answer: str
    record_id: str
    title: str
    kind: DocumentKind


def gateway_from_environment() -> InfraiGateway:
    api_key = os.environ["INFRAI_API_KEY"]
    return InfraiGateway(api_key=api_key)


def _matches(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("matches", "results", "vectors"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    return []


def _ranked_indexes(data: Any) -> list[int]:
    values = data if isinstance(data, list) else data.get("results", data.get("rankings", [])) if isinstance(data, dict) else []
    indexes: list[int] = []
    for item in values:
        if isinstance(item, int):
            indexes.append(item)
        elif isinstance(item, dict) and isinstance(item.get("index"), int):
            indexes.append(item["index"])
    return indexes


def create_app(gateway: InfraiGateway | None = None) -> FastAPI:
    app = FastAPI(title="Nonprofit document counter")

    def get_gateway() -> InfraiGateway:
        return gateway or gateway_from_environment()

    @app.exception_handler(InfraiError)
    async def infrai_error_handler(_request: Request, exc: InfraiError) -> JSONResponse:
        caller_status = exc.status_code if 400 <= exc.status_code < 500 else 502
        return JSONResponse(status_code=caller_status, content={"error": {"code": exc.code, "message": str(exc)}})

    @app.post("/documents", response_model=IndexedDocument, status_code=201)
    def index_document(payload: IndexDocumentRequest, client: InfraiGateway = Depends(get_gateway)) -> IndexedDocument:
        text = client.ocr_pdf(payload.pdf).strip()
        embedding = client.embed(text)
        client.upsert(
            COLLECTION,
            {
                "id": payload.record_id,
                "values": embedding,
                "metadata": {
                    "record_id": payload.record_id,
                    "title": payload.title,
                    "kind": payload.kind.value,
                    "text": text,
                },
            },
            payload.record_id,
        )
        return IndexedDocument(record_id=payload.record_id, kind=payload.kind, characters_indexed=len(text))

    @app.post("/questions", response_model=DocumentAnswer)
    def answer_question(payload: QuestionRequest, client: InfraiGateway = Depends(get_gateway)) -> DocumentAnswer:
        found = _matches(client.query(COLLECTION, client.embed(payload.question), payload.candidates))
        evidence = [item.get("metadata", {}).get("text", "") for item in found]
        evidence = [text for text in evidence if text]
        if not evidence:
            return JSONResponse(status_code=404, content={"detail": "No indexed evidence matched this question"})
        ranked = _ranked_indexes(client.rerank(payload.question, evidence, 1))
        selected_text = evidence[ranked[0] if ranked else 0]
        selected = next(item for item in found if item.get("metadata", {}).get("text") == selected_text)
        metadata = selected["metadata"]
        return DocumentAnswer(
            answer=selected_text,
            record_id=metadata["record_id"],
            title=metadata["title"],
            kind=metadata["kind"],
        )

    return app


app = create_app()

