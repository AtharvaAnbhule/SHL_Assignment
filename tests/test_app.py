from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_requires_user_message() -> None:
    response = client.post("/chat", json={"messages": [{"role": "assistant", "content": "Hello"}]})
    assert response.status_code == 200
    body = response.json()
    assert body["recommendations"] == []
    assert body["end_of_conversation"] is False
    assert "start the SHL recommendation conversation" in body["reply"].lower()


def test_chat_asks_for_clarification_on_vague_request() -> None:
    response = client.post("/chat", json={"messages": [{"role": "user", "content": "I need an assessment."}]})
    assert response.status_code == 200
    body = response.json()
    assert body["recommendations"] == []
    assert body["end_of_conversation"] is False
    assert "need a little more detail" in body["reply"].lower()


def test_chat_recommends_when_context_is_sufficient() -> None:
    response = client.post(
        "/chat",
        json={
            "messages": [
                {"role": "user", "content": "I need an SHL numerical reasoning assessment for a junior analyst."}
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["recommendations"]) >= 1
    assert body["end_of_conversation"] is False
    assert isinstance(body["recommendations"][0]["name"], str)


def test_chat_refuses_off_topic_requests() -> None:
    response = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "Can you give me salary advice for my interview?"}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["recommendations"] == []
    assert body["end_of_conversation"] is True
    assert "can only provide recommendations" in body["reply"].lower()
