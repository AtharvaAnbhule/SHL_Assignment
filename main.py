from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Extra, ValidationError, validator

app = FastAPI(
    title="SHL Conversational Assessment Recommender",
    version="1.0.0",
    description=(
        "A stateless FastAPI service that recommends SHL assessment solutions from a provided "
        "catalog using semantic retrieval and conversational heuristics."
    ),
)

CATALOG_PATH = Path(__file__).parent / "catalog.json"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
# Try to use sentence-transformers + faiss for semantic search; fall back to TF-IDF
try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    import faiss  # type: ignore
    USE_FAISS = True
except Exception:
    SentenceTransformer = None  # type: ignore
    faiss = None  # type: ignore
    USE_FAISS = False

MODEL: Optional[object] = None
FAISS_INDEX: Optional[object] = None
TFIDF_MATRIX: Optional[List[Counter]] = None
CATALOG_ITEMS: List[dict] = []

OFF_TOPIC_PATTERNS = [
    r"\b(salary|pay|wage|interview tips|interview prep|resume|cv|job application|hiring advice|employment law|legal advice|lawsuit|attorney|lawyer|cover letter|career advice|recruitment strategy)\b",
    r"\b(prompt injection|jailbreak|hallucinate|not relevant|openai|chatgpt|gpt-4|api key|secret|password|credit card|social security)\b",
]

COMPARISON_PATTERNS = [r"\bcompare\b", r"\bwhat is the difference\b", r"\bwhich is better\b", r"\bversus\b", r"\b\bvs\b"]

TEST_TYPE_KEYWORDS = {
    "numerical reasoning": ["numerical reasoning", "numerical", "math", "quantitative", "numbers"],
    "verbal reasoning": ["verbal reasoning", "verbal", "reading", "comprehension", "english"],
    "inductive reasoning": ["inductive reasoning", "inductive", "figures", "patterns"],
    "deductive reasoning": ["deductive reasoning", "deductive", "logic", "logical reasoning"],
    "diagrammatic reasoning": ["diagrammatic reasoning", "diagrammatic", "diagrams", "diagram"],
    "situational judgment": ["situational judgment", "sjq", "situational"],
    "personality questionnaire": ["personality", "personality questionnaire", "traits"],
    "aptitude": ["aptitude", "ability test", "aptitude test"],
}

ROLE_KEYWORDS = {
    "entry-level": ["entry level", "graduate", "junior", "new hire", "intern"],
    "mid-level": ["mid level", "experienced", "associate", "specialist"],
    "senior": ["senior", "lead", "principal", "manager", "director"],
    "technical": ["technical", "developer", "engineer", "programmer", "data analyst", "data scientist"],
    "non-technical": ["non-technical", "operations", "hr", "sales", "marketing", "business"],
}

FINALIZATION_PATTERNS = [
    r"\b(thanks|thank you|that(?:'s| is) all|that is enough|final shortlist|final list|I'm done|im done|done for now|good enough)\b",
]


class ChatMessage(BaseModel):
    role: str
    content: str

    class Config:
        extra = Extra.forbid

    @validator("role")
    def validate_role(cls, value: str) -> str:
        if value not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        return value


class ChatRequest(BaseModel):
    messages: List[ChatMessage]

    class Config:
        extra = Extra.forbid


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str

    class Config:
        extra = Extra.forbid


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation]
    end_of_conversation: bool

    class Config:
        extra = Extra.forbid


def load_catalog(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Catalog file not found at {path}. Place catalog.json next to main.py.")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("catalog.json must contain an array of objects.")

    items: List[dict] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name") or entry.get("title") or entry.get("product_name")
        url = entry.get("link") or entry.get("url")
        test_type = entry.get("test_type") or entry.get("type") or entry.get("short_type")
        if not test_type:
            keys = entry.get("keys")
            if isinstance(keys, list) and keys:
                test_type = ", ".join(str(key).strip() for key in keys if key)
            elif isinstance(keys, str) and keys.strip():
                test_type = keys.strip()
        if not test_type:
            levels = entry.get("job_levels") or entry.get("job_levels_raw")
            if isinstance(levels, list) and levels:
                test_type = ", ".join(str(level).strip() for level in levels[:3] if level)
            elif isinstance(levels, str) and levels.strip():
                test_type = levels.strip().rstrip(",")
        description = entry.get("description") or entry.get("summary") or entry.get("short_description") or ""
        if not name or not url:
            continue
        if not test_type:
            test_type = "General SHL Solution"
        items.append(
            {
                "name": str(name).strip(),
                "url": str(url).strip(),
                "test_type": str(test_type).strip(),
                "description": str(description).strip(),
            }
        )

    if not items:
        raise ValueError("catalog.json must include at least one valid item with name, url, and test_type.")

    return items


def initialize_embedding_index() -> None:
    """Initialize either a faiss+sentence-transformers index or a lightweight fallback."""
    global MODEL, FAISS_INDEX, TFIDF_MATRIX
    text_blocks = [f"{item['name']} {item['test_type']} {item['description']}" for item in CATALOG_ITEMS]
    if USE_FAISS:
        if MODEL is None:
            MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)  # type: ignore
        embeddings = MODEL.encode(text_blocks, convert_to_numpy=True, normalize_embeddings=True)  # type: ignore
        FAISS_INDEX = faiss.IndexFlatIP(embeddings.shape[1])  # type: ignore
        FAISS_INDEX.add(embeddings)  # type: ignore
    else:
        TFIDF_MATRIX = [Counter(re.findall(r"\w+", text.lower())) for text in text_blocks]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def search_catalog(query: str, top_k: int = 10) -> List[dict]:
    if not query.strip():
        return []
    results: List[dict] = []
    if USE_FAISS:
        if FAISS_INDEX is None or MODEL is None:
            raise RuntimeError("Search index is not initialized.")
        query_vector = MODEL.encode([query], convert_to_numpy=True, normalize_embeddings=True)  # type: ignore
        _, indices = FAISS_INDEX.search(query_vector, top_k)  # type: ignore
        for idx in indices[0]:
            if idx < 0 or idx >= len(CATALOG_ITEMS):
                continue
            results.append(CATALOG_ITEMS[idx])
        return results
    else:
        if TFIDF_MATRIX is None:
            raise RuntimeError("Search index is not initialized.")
        q_vec = Counter(re.findall(r"\w+", query.lower()))

        def cosine_similarity(a: Counter, b: Counter) -> float:
            numerator = sum(a[token] * b[token] for token in a.keys() & b.keys())
            norm_a = math.sqrt(sum(v * v for v in a.values()))
            norm_b = math.sqrt(sum(v * v for v in b.values()))
            return numerator / (norm_a * norm_b) if norm_a and norm_b else 0.0

        sims = [cosine_similarity(q_vec, doc) for doc in TFIDF_MATRIX]
        top_idx = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
        for idx in top_idx:
            if sims[idx] <= 0:
                continue
            results.append(CATALOG_ITEMS[int(idx)])
        return results


def extract_keywords(text: str, lookup: dict[str, List[str]]) -> List[str]:
    found: List[str] = []
    for label, tokens in lookup.items():
        for token in tokens:
            if token in text:
                found.append(label)
                break
    return found


def match_catalog_items_by_name(text: str) -> List[dict]:
    text_lower = normalize_text(text)
    matches: List[dict] = []
    for item in CATALOG_ITEMS:
        name_lower = item["name"].lower()
        if name_lower in text_lower or text_lower in name_lower:
            matches.append(item)
    return matches


def is_off_topic(text: str) -> bool:
    normalized = normalize_text(text)
    return any(re.search(pattern, normalized) for pattern in OFF_TOPIC_PATTERNS)


def is_comparison_request(text: str) -> bool:
    normalized = normalize_text(text)
    return any(re.search(pattern, normalized) for pattern in COMPARISON_PATTERNS)


def has_sufficient_context(text: str) -> bool:
    normalized = normalize_text(text)
    if any(keyword in normalized for keyword in ["numerical", "verbal", "inductive", "deductive", "diagrammatic", "situational", "personality", "aptitude", "shl"]):
        return True
    if extract_keywords(normalized, ROLE_KEYWORDS):
        return True
    if extract_keywords(normalized, TEST_TYPE_KEYWORDS):
        return True
    return False


def is_finalizing_message(text: str) -> bool:
    normalized = normalize_text(text)
    return any(re.search(pattern, normalized) for pattern in FINALIZATION_PATTERNS)


def build_search_query(messages: List[str], extracted_types: List[str], extracted_roles: List[str]) -> str:
    query_parts = [" ".join(messages)]
    if extracted_types:
        query_parts.append(" ".join(extracted_types))
    if extracted_roles:
        query_parts.append(" ".join(extracted_roles))
    return " ".join(query_parts)


def format_recommendations(items: List[dict]) -> List[Recommendation]:
    return [Recommendation(name=item["name"], url=item["url"], test_type=item["test_type"]) for item in items[:10]]


def build_clarification_reply() -> str:
    return (
        "I need a little more detail before recommending SHL assessment solutions. "
        "Can you tell me the role or seniority level, the test area, or the specific SHL assessment type you are preparing for?"
    )


def build_recommendation_reply(extracted_types: List[str], extracted_roles: List[str]) -> str:
    reply_parts: List[str] = [
        "Based on your request, here are SHL assessment solutions from the catalog that match your needs."
    ]
    if extracted_types:
        reply_parts.append(f"These are aligned with {', '.join(dict.fromkeys(extracted_types))}.")
    if extracted_roles:
        reply_parts.append(f"They are a good match for {', '.join(dict.fromkeys(extracted_roles))} roles.")
    reply_parts.append("If you want, I can refine the shortlist, compare specific items, or finalize your selection.")
    return " ".join(reply_parts)


def build_comparison_reply(items: List[dict]) -> str:
    if len(items) < 2:
        return (
            "I found one matching SHL catalog item so far. Please tell me two assessment items to compare, "
            "or name the second item you want me to compare."
        )
    pair = items[:2]
    first, second = pair
    return (
        "Here is a comparison of two SHL catalog items:\n"
        f"1. {first['name']} ({first['test_type']}): {first['description']}\n\n"
        f"2. {second['name']} ({second['test_type']}): {second['description']}\n\n"
        "Both are valid SHL solutions from the catalog. Let me know if you want a finalized shortlist or further refinement."
    )


@app.on_event("startup")
def startup_event() -> None:
    global CATALOG_ITEMS
    CATALOG_ITEMS = load_catalog(CATALOG_PATH)
    initialize_embedding_index()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        request = ChatRequest(**request.dict())
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    user_messages = [msg.content.strip() for msg in request.messages if msg.role == "user" and msg.content.strip()]
    if not user_messages:
        return ChatResponse(reply="Please send a user message to start the SHL recommendation conversation.", recommendations=[], end_of_conversation=False)

    all_text = " ".join(user_messages)
    last_text = normalize_text(user_messages[-1])
    normalized_all_text = normalize_text(all_text)

    if is_off_topic(normalized_all_text):
        return ChatResponse(
            reply=(
                "I can only provide recommendations for SHL assessment solutions in the provided catalog. "
                "For hiring advice, salary questions, legal matters, or unrelated topics, please consult a relevant expert."
            ),
            recommendations=[],
            end_of_conversation=True,
        )

    if is_comparison_request(last_text):
        matched_items = match_catalog_items_by_name(all_text)
        if len(matched_items) < 2:
            matched_items = search_catalog(all_text, top_k=2)
        reply = build_comparison_reply(matched_items)
        return ChatResponse(reply=reply, recommendations=format_recommendations(matched_items), end_of_conversation=False)

    if not has_sufficient_context(normalized_all_text):
        return ChatResponse(reply=build_clarification_reply(), recommendations=[], end_of_conversation=False)

    extracted_types = extract_keywords(normalized_all_text, TEST_TYPE_KEYWORDS)
    extracted_roles = extract_keywords(normalized_all_text, ROLE_KEYWORDS)
    search_query = build_search_query(user_messages, extracted_types, extracted_roles)
    search_results = search_catalog(search_query, top_k=10)

    if not search_results:
        return ChatResponse(
            reply=(
                "I could not find matching SHL assessment solutions in the catalog for that request. "
                "Please clarify your role, seniority, or the type of SHL assessment you need."
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    recommendations = format_recommendations(search_results)
    reply = build_recommendation_reply(extracted_types, extracted_roles)
    end_of_conversation = is_finalizing_message(last_text)
    return ChatResponse(reply=reply, recommendations=recommendations, end_of_conversation=end_of_conversation)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
