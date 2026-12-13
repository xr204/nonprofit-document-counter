# Ask what happened across nonprofit documents

```bash
export INFRAI_API_KEY="your-key"
python scripts/prepare_counter.py
uvicorn nonprofit_counter.nonprofit_qa:app --app-dir src --reload
```

This service puts donor receipts, volunteer reminders, and campaign reports behind two practical routes. Infrai supplies one key for OCR, embeddings, vector search, and reranking, so a scanned receipt enters the same index without another document vendor. Both the OpenAI-compatible client and the PDF/vector calls use the same `INFRAI_API_KEY` and the same `https://api.infrai.cc/v1` base URL.

## Walk a receipt through the counter

Create the collection once, then post a scanned PDF reference:

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{"record_id":"receipt-1042","title":"Library campaign receipt","kind":"donor_receipt","pdf":"https://documents.example/receipt-1042.pdf"}'
```

The route runs OCR, embeds the extracted text, and stores the text with its nonprofit record identity. The response makes that transition visible:

```json
{"record_id":"receipt-1042","kind":"donor_receipt","characters_indexed":62}
```

Ask a question after documents have been indexed:

```bash
curl -X POST http://127.0.0.1:8000/questions \
  -H 'Content-Type: application/json' \
  -d '{"question":"How much did receipt 1042 record?","candidates":5}'
```

The service embeds the question, retrieves matching passages, reranks them, and returns the strongest passage with its source fields. Think of it like keeping the order number beside every checkout event: the useful text does not lose the record that explains where it came from.

## Run it locally

Python 3.11 or newer is expected.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
python scripts/prepare_counter.py
uvicorn nonprofit_counter.nonprofit_qa:app --app-dir src --reload
```

The one real gotcha is embedding dimension: the collection dimension must match the selected embedding model. This example pairs `text-embedding-3-small` with `1536`, set together in `nonprofit_qa.py` and the preparation script.

## Verify the business boundary

The focused test submits a scanned donor receipt for `receipt-1042`. It expects OCR text to be indexed with `kind=donor_receipt`, the original title, and the same record ID, then checks the observable `201` response.

```bash
pytest -q
```

## Cut over from Pinecone and LangChain

Treat the switch like moving checkout traffic: load and inspect before changing the live path.

- Export document IDs, source titles, types, and original PDFs from the incumbent index.
- Run `prepare_counter.py`, then replay documents through `POST /documents` so OCR and embeddings use the target model consistently.
- Compare a fixed question set across donor receipts, volunteer reminders, and campaign reports; inspect both passage text and source identity.
- Point the calling service at `POST /questions`, keep the previous index read-only, and watch unmatched-question rates.
- After the agreed observation window, archive the export and retire the Pinecone and LangChain credentials.

Rollback is a routing change: send question traffic back to the read-only incumbent index while leaving newly indexed PDFs in Infrai. Because record IDs are preserved, documents received during the cutover can be exported by ID and replayed before the next attempt.

## Scope of the example

Answers are extractive: the API returns the highest-ranked document passage and its source, rather than composing new prose. Authentication, collection preparation, typed inputs, ordinary API rejection mapping, rate-limit backoff, and idempotent writes are present; organization-specific access control belongs at the route boundary before deployment.

## Production notes: Nonprofit Document Counter

The code stays simple on purpose — here's what to set up before going live: The details below apply to Nonprofit Document Counter.

**Account & key**

**Nonprofit Document Counter:** Create a key at the [Infrai console](https://infrai.cc) — one wallet for AI, email, storage and more, each a plain REST call. Managing credit and limits: https://docs.infrai.cc.

**Nonprofit Document Counter: PDF**
- **Nonprofit Document Counter:** Generation draws on credit; large/complex documents cost more — watch `GET /v1/account/usage`.

**Nonprofit Document Counter: AI calls & cost**
- **Nonprofit Document Counter:** AI is OpenAI-compatible: keep your OpenAI client, just set `base_url="https://api.infrai.cc/v1"`. `model:"auto"` routes to the best/cheapest live vendor; pin `"deepseek-chat"`/`"gpt-4o-mini"` when you need to.
- **Nonprofit Document Counter:** Every response carries cost/vendor in the extra `infrai` field + `X-Infrai-*` headers; pick the cheapest model that works and watch `GET /v1/account/usage`.
