from fastapi.testclient import TestClient

from textile_qa import api
from textile_qa.engine import AnswerEngine
from textile_qa.knowledge import KnowledgeStore
from textile_qa.settings import Settings


def test_http_ingest_then_ask(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path / "api.sqlite3")
    monkeypatch.setattr(api, "engine", AnswerEngine(store, Settings(database_path=str(tmp_path / "api.sqlite3"))))
    client = TestClient(api.app)

    home = client.get("/")
    knowledge = client.get("/api/knowledge")
    added = client.post("/api/documents", json={
        "title": "棉纤维资料",
        "source": "cotton.txt",
        "text": "棉纤维吸湿性较好，公定回潮率为8.5%。",
    })
    answer = client.post("/api/chat", json={"question": "棉纤维的公定回潮率是多少？"})
    updated_knowledge = client.get("/api/knowledge")

    assert home.status_code == 200
    assert "经纬 · 纺织知识问答" in home.text
    assert 'id="question-input"' in home.text
    assert 'id="upload-form"' in home.text
    assert "remove.className = 'delete-conversation'" in home.text
    assert "method: 'DELETE'" in home.text
    assert 'id="rename-dialog"' in home.text
    assert 'async function request(path, data, method = \'POST\')' in home.text
    assert "'PATCH');" in home.text
    assert "aria-label', '编辑会话名称：'" in home.text
    assert 'id="open-document-manager"' in home.text
    assert 'id="document-management-dialog"' in home.text
    assert 'id="document-search"' in home.text
    assert 'id="manager-documents"' in home.text
    assert 'id="edit-document-form"' in home.text
    assert "sourceReference.source && item.source === sourceReference.source" in home.text
    assert "request('/api/knowledge')" in home.text
    assert "@media (max-width: 680px)" in home.text
    assert added.status_code == 200
    assert added.json()["passages_added"] == 1
    assert answer.status_code == 200
    assert "8.5%" in answer.json()["sources"][0]["text"]
    assert answer.json()["sources"][0]["source"] == "cotton.txt"
    assert knowledge.status_code == 200
    assert knowledge.json()["document_count"] == 0
    assert updated_knowledge.json()["document_count"] == 1
    assert updated_knowledge.json()["passage_count"] == 1
    document_id = updated_knowledge.json()["documents"][0]["id"]
    assert answer.json()["sources"][0]["document_id"] == document_id
    document = client.get(f"/api/documents/{document_id}")
    assert document.status_code == 200
    assert document.json()["title"] == "棉纤维资料"
    assert document.json()["content"] == "棉纤维吸湿性较好，公定回潮率为8.5%。"
    assert client.get("/api/documents/99999").status_code == 404
    store.close()


def test_conversations_keep_separate_persistent_message_histories(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path / "conversations.sqlite3")
    monkeypatch.setattr(api, "engine", AnswerEngine(store, Settings(database_path=str(tmp_path / "conversations.sqlite3"))))
    client = TestClient(api.app)

    first = client.post("/api/conversations", json={"title": "关于棉纤维"})
    second = client.post("/api/conversations", json={"title": "日常聊天"})
    first_id = first.json()["id"]
    second_id = second.json()["id"]
    answer = client.post("/api/chat", json={"question": "棉纤维是什么？", "conversation_id": first_id})

    first_history = client.get(f"/api/conversations/{first_id}").json()
    second_history = client.get(f"/api/conversations/{second_id}").json()
    listed = client.get("/api/conversations").json()

    assert first.status_code == second.status_code == 201
    assert answer.status_code == 200
    assert answer.json()["conversation_id"] == first_id
    assert [message["role"] for message in first_history["messages"]] == ["user", "assistant"]
    assert first_history["messages"][0]["content"] == "棉纤维是什么？"
    assert second_history["messages"] == []
    assert {item["id"] for item in listed["conversations"]} == {first_id, second_id}
    renamed = client.patch(f"/api/conversations/{second_id}", json={"title": "重新命名的会话"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "重新命名的会话"
    found = client.get("/api/conversations", params={"search": "重新命名"}).json()["conversations"]
    assert [(item["id"], item["title"]) for item in found] == [(second_id, "重新命名的会话")]
    assert client.patch(f"/api/conversations/{second_id}", json={"title": "   "}).status_code == 422
    assert client.get(f"/api/conversations/{second_id}").json()["title"] == "重新命名的会话"
    assert client.get(f"/api/conversations/{first_id}").json() == first_history
    assert client.delete(f"/api/conversations/{first_id}").status_code == 204
    assert client.get(f"/api/conversations/{first_id}").status_code == 404

    store.close()


def test_chat_rejects_unknown_conversation(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path / "conversations.sqlite3")
    monkeypatch.setattr(api, "engine", AnswerEngine(store, Settings(database_path=str(tmp_path / "conversations.sqlite3"))))

    response = TestClient(api.app).post(
        "/api/chat", json={"question": "你好", "conversation_id": "missing"}
    )

    assert response.status_code == 404
    store.close()


def test_memory_document_feedback_preview_and_backup_endpoints(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path / "features.sqlite3")
    monkeypatch.setattr(api, "engine", AnswerEngine(store, Settings(database_path=str(tmp_path / "features.sqlite3"))))
    monkeypatch.setattr(api, "conversation_retention_days", 0)
    client = TestClient(api.app)

    conversation = client.post("/api/conversations", json={"title": "测试会话"}).json()
    client.post("/api/chat", json={"question": "棉纤维", "conversation_id": conversation["id"]})
    assistant_id = store.get_conversation(conversation["id"])["messages"][-1]["id"]
    assert client.get("/api/conversations", params={"search": "测试"}).json()["conversations"]
    assert client.patch(f"/api/conversations/{conversation['id']}", json={"pinned": True}).json()["pinned"] == 1
    assert client.post(f"/api/messages/{assistant_id}/feedback", json={"feedback": "helpful"}).json()["feedback"] == "helpful"

    preview = client.post("/api/documents/preview", files={"file": ("notes.md", "纤维强度与长度相关。".encode(), "text/markdown")})
    assert preview.status_code == 200 and "纤维强度" in preview.json()["content"]
    added = client.post("/api/documents", json={"title": "纤维资料", "source": "notes.md", "text": preview.json()["content"]})
    document_id = client.get("/api/knowledge").json()["documents"][0]["id"]
    assert added.status_code == 200
    assert client.patch(f"/api/documents/{document_id}", json={"title": "更新资料", "source": "notes.md", "text": "更新后的纤维强度资料。"}).status_code == 200
    assert client.get(f"/api/documents/{document_id}").json()["title"] == "更新资料"
    assert client.put("/api/settings/retention", json={"days": 30}).json()["conversation_retention_days"] == 30
    assert client.get(f"/api/conversations/{conversation['id']}/export").status_code == 200

    backup = client.get("/api/backup").json()
    assert client.post("/api/backup/restore", files={"file": ("backup.json", __import__("json").dumps(backup).encode(), "application/json")}).json()["restored"]
    before = client.get("/api/knowledge").json()
    assert client.post("/api/backup/restore", files={"file": ("bad.json", b'{"format":"invalid"}', "application/json")}).status_code == 422
    assert client.get("/api/knowledge").json() == before
    assert client.delete(f"/api/conversations/{conversation['id']}/messages").status_code == 204
    assert client.delete(f"/api/documents/{document_id}").status_code == 204
    store.close()


def test_cancelled_chat_is_not_saved(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    store = KnowledgeStore(tmp_path / "cancel.sqlite3")
    conversation = store.create_conversation()
    started, finish = Event(), Event()

    class SlowEngine:
        def __init__(self):
            self.store = store

        def answer(self, question, history):
            started.set()
            assert finish.wait(3)
            return SimpleNamespace(answer="late", sources=[], generation_mode="model", retrieval_mode="lexical")

    monkeypatch.setattr(api, "engine", SlowEngine())
    client = TestClient(api.app)
    request_id = "test-cancel-request"
    with ThreadPoolExecutor() as executor:
        pending = executor.submit(client.post, "/api/chat", json={
            "question": "等一下", "conversation_id": conversation["id"], "request_id": request_id,
        })
        assert started.wait(2)
        assert client.post(f"/api/chat/{request_id}/cancel").json() == {"cancelled": True}
        finish.set()
        assert pending.result(timeout=3).status_code == 409
    assert store.get_conversation(conversation["id"])["messages"] == []
    store.close()


def test_model_receives_only_the_active_conversations_history(tmp_path, monkeypatch):
    class ContextModel:
        def __init__(self):
            self.contexts = []

        def chat(self, question, history=()):
            self.contexts.append((question, list(history)))
            return "记住了。"

    store = KnowledgeStore(tmp_path / "conversation-context.sqlite3")
    model = ContextModel()
    settings = Settings(api_base_url="https://example.invalid/v1", api_key="test", chat_model="test")
    monkeypatch.setattr(api, "engine", AnswerEngine(store, settings, model))
    client = TestClient(api.app)
    first_id = client.post("/api/conversations", json={}).json()["id"]
    second_id = client.post("/api/conversations", json={}).json()["id"]

    client.post("/api/chat", json={"question": "我最近在准备毕设，压力挺大", "conversation_id": first_id})
    client.post("/api/chat", json={"question": "你还记得我在准备什么吗？", "conversation_id": first_id})
    client.post("/api/chat", json={"question": "你知道我在准备什么吗？", "conversation_id": second_id})

    assert model.contexts[0] == ("你还记得我在准备什么吗？", [
        {"role": "user", "content": "我最近在准备毕设，压力挺大"},
        {"role": "assistant", "content": "听起来你最近不太轻松。愿意说说是什么让你有这种感受吗？我可以陪你一起理一理。"},
    ])
    assert model.contexts[1] == ("你知道我在准备什么吗？", [])
    store.close()
