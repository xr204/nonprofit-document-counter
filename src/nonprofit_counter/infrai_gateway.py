from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx
from openai import OpenAI


@dataclass
class InfraiError(Exception):
    code: str
    detail: dict[str, Any]
    status_code: int

    def __str__(self) -> str:
        return f"{self.code}: {self.detail.get('message', 'Request rejected')}"


class InfraiGateway:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.infrai.cc/v1",
        *,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url.removesuffix("/v1"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30.0,
        )
        self._openai = OpenAI(api_key=api_key, base_url="https://api.infrai.cc/v1")
        self._sleep = sleeper

    def close(self) -> None:
        self._http.close()
        self._openai.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> Any:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        for attempt in range(4):
            response = self._http.request(method=method, url=path, json=body, headers=headers)
            try:
                envelope = response.json()
            except ValueError:
                response.raise_for_status()
                raise RuntimeError("Infrai response was not JSON")

            if not envelope.get("ok"):
                error = envelope.get("error") or {}
                if response.status_code == 429 and attempt < 3:
                    retry_after = response.headers.get("Retry-After")
                    self._sleep(float(retry_after) if retry_after else 2**attempt)
                    continue
                raise InfraiError(
                    code=str(error.get("code", "REQUEST_REJECTED")),
                    detail=error,
                    status_code=response.status_code,
                )
            response.raise_for_status()
            return envelope.get("data")
        raise RuntimeError("Retry loop exhausted")

    def create_collection(self, collection: str, dimension: int) -> Any:
        return self._request(
            "POST",
            "/v1/vector/collection/create",
            body={
                "collection": collection,
                "dimension": dimension,
                "metric": "cosine",
                "metadata": {"purpose": "nonprofit-document-questions"},
            },
            idempotency_key=f"collection:{collection}",
        )

    def ocr_pdf(self, pdf: str) -> str:
        data = self._request("POST", "/v1/pdf/ocr", body={"pdf": pdf, "lang": "eng", "quality": "quality"})
        if isinstance(data, str):
            return data
        if isinstance(data, dict):
            for field in ("text", "content", "markdown"):
                value = data.get(field)
                if isinstance(value, str):
                    return value
        raise ValueError("OCR result did not contain text")

    def embed(self, text: str) -> list[float]:
        result = self._openai.embeddings.create(model="text-embedding-3-small", input=text)
        return result.data[0].embedding

    def upsert(self, collection: str, vector: dict[str, Any], record_id: str) -> Any:
        return self._request(
            "POST",
            "/v1/vector/upsert",
            body={"collection": collection, "vectors": [vector]},
            idempotency_key=f"document:{record_id}",
        )

    def query(self, collection: str, embedding: list[float], top_k: int) -> Any:
        return self._request(
            "POST",
            "/v1/vector/query",
            body={
                "collection": collection,
                "embedding": embedding,
                "top_k": top_k,
                "include_metadata": True,
            },
        )

    def rerank(self, query: str, candidates: list[str], top_k: int) -> Any:
        return self._request(
            "POST",
            "/v1/ai/rerank",
            body={"query": query, "candidates": candidates, "top_k": top_k, "model": "auto", "vendor": "cohere"},
        )
