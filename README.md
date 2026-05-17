# SHL Conversational Assessment Recommender

A stateless FastAPI service that recommends SHL Individual Test Solutions from a provided `catalog.json` file.

## Project structure

- `main.py` — FastAPI application with `/health` and `/chat` endpoints.
- `catalog.json` — SHL assessment catalog used for semantic retrieval.
- `requirements.txt` — Python dependencies.
- `tests/test_app.py` — Basic service validation tests.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Run the service

```bash
uvicorn main:app --reload
```

The API endpoints:

- `GET /health` → `{"status": "ok"}`
- `POST /chat` → request body:
  ```json
  {
    "messages": [{ "role": "user", "content": "..." }]
  }
  ```

Response schema:

```json
{
  "reply": "<assistant message>",
  "recommendations": [
    {
      "name": "<assessment name>",
      "url": "<catalog url>",
      "test_type": "<short type>"
    }
  ],
  "end_of_conversation": false
}
```

## Testing

```bash
pytest
```
