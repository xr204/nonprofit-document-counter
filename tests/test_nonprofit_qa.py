from fastapi.testclient import TestClient

from nonprofit_counter.nonprofit_qa import create_app


class RecordingGateway:
    def __init__(self) -> None:
        self.upserted = None

    def ocr_pdf(self, pdf: str) -> str:
        assert pdf == "https://documents.example/receipt-1042.pdf"
        return "Receipt 1042 confirms a $125 donation to the library campaign."

    def embed(self, text: str) -> list[float]:
        return [0.25, 0.75]

    def upsert(self, collection: str, vector: dict, record_id: str) -> None:
        self.upserted = (collection, vector, record_id)


def test_scanned_receipt_keeps_its_business_identity_in_the_index() -> None:
    gateway = RecordingGateway()
    client = TestClient(create_app(gateway))

    response = client.post(
        "/documents",
        json={
            "record_id": "receipt-1042",
            "title": "Library campaign receipt",
            "kind": "donor_receipt",
            "pdf": "https://documents.example/receipt-1042.pdf",
        },
    )

    assert response.status_code == 201
    assert response.json() == {
        "record_id": "receipt-1042",
        "kind": "donor_receipt",
        "characters_indexed": 62,
    }
    collection, vector, record_id = gateway.upserted
    assert collection == "nonprofit-operations"
    assert record_id == "receipt-1042"
    assert vector["metadata"] == {
        "record_id": "receipt-1042",
        "title": "Library campaign receipt",
        "kind": "donor_receipt",
        "text": "Receipt 1042 confirms a $125 donation to the library campaign.",
    }
