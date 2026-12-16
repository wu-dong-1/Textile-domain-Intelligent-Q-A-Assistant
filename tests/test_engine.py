from textile_qa.engine import AnswerEngine
from textile_qa.knowledge import KnowledgeStore
from textile_qa.settings import Settings
import sqlite3
import pytest


def test_answer_returns_relevant_text_with_source(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    store.add_document(
        title="棉纤维资料",
        source="cotton.txt",
        text="棉纤维吸湿性较好，公定回潮率为8.5%。\n\n涤纶具有较好的耐磨性。",
    )
    engine = AnswerEngine(store=store)

    result = engine.answer("棉纤维的公定回潮率是多少？")

    assert result.answer
    assert result.sources
    assert result.sources[0].source == "cotton.txt"
    assert "8.5%" in result.sources[0].text
    store.close()


def test_existing_passage_only_database_can_open_reassembled_document(tmp_path):
    database_path = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.executescript(
        "CREATE TABLE documents (id INTEGER PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL, "
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(source));"
        "CREATE TABLE passages (id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id), "
        "ordinal INTEGER NOT NULL, text TEXT NOT NULL, embedding TEXT, UNIQUE(document_id, ordinal));"
        "INSERT INTO documents(id, title, source) VALUES (1, '旧资料', 'legacy.txt');"
        "INSERT INTO passages(document_id, ordinal, text) VALUES (1, 0, '第一段旧资料。');"
        "INSERT INTO passages(document_id, ordinal, text) VALUES (1, 1, '第二段旧资料。');"
    )
    connection.commit()
    connection.close()

    store = KnowledgeStore(database_path)

    assert store.get_document(1)["content"] == "第一段旧资料。\n\n第二段旧资料。"
    assert store.list_documents()[0]["id"] == 1
    store.close()


def test_configured_model_generates_answer_and_uses_embeddings(tmp_path):
    class FakeModel:
        def embed(self, texts):
            return [[1.0, 0.0] if "棉" in text else [0.0, 1.0] for text in texts]

        def generate(self, question, passages):
            assert "cotton.txt" in passages[0][0]
            return "棉纤维公定回潮率为8.5%[1]。"

    store = KnowledgeStore(tmp_path / "hybrid.sqlite3")
    settings = Settings(
        database_path=str(tmp_path / "hybrid.sqlite3"),
        api_base_url="https://example.invalid/v1",
        api_key="test-key",
        chat_model="test-chat",
        embedding_model="test-embedding",
    )
    engine = AnswerEngine(store, settings, FakeModel())
    engine.ingest("棉纤维资料", "cotton.txt", "棉纤维公定回潮率为8.5%。")
    engine.ingest("涤纶资料", "polyester.txt", "涤纶具有较好的耐磨性。")

    result = engine.answer("棉纤维的公定回潮率是多少？")

    assert result.generation_mode == "model"
    assert result.retrieval_mode == "hybrid"
    assert result.answer == "棉纤维公定回潮率为8.5%[1]。"
    assert result.sources[0].source == "cotton.txt"
    store.close()


def test_daily_chat_skips_knowledge_retrieval_and_uses_general_chat(tmp_path):
    class FakeModel:
        def embed(self, texts):
            raise AssertionError("daily chat should not create embeddings")

        def chat(self, question):
            raise AssertionError("recognized small talk should use the local chat model")

        def generate(self, question, passages):
            raise AssertionError("daily chat should not use textile evidence")

    store = KnowledgeStore(tmp_path / "chat.sqlite3")
    settings = Settings(api_base_url="https://example.invalid/v1", api_key="test", chat_model="chat")
    model = FakeModel()
    result = AnswerEngine(store, settings, model).answer("你今天怎么样？")

    assert "随时可以陪你聊聊" in result.answer
    assert result.generation_mode == "local_chat"
    assert result.retrieval_mode == "none"
    assert result.sources == []
    store.close()


def test_open_ended_daily_chat_uses_configured_model(tmp_path):
    class FakeModel:
        def chat(self, question):
            assert question == "我最近准备毕设有点紧张，怎么调整？"
            return "可以先把任务拆成小步骤，逐项完成。"

    store = KnowledgeStore(tmp_path / "open-chat.sqlite3")
    settings = Settings(api_base_url="https://example.invalid/v1", api_key="test", chat_model="chat")
    result = AnswerEngine(store, settings, FakeModel()).answer("我最近准备毕设有点紧张，怎么调整？")

    assert result.answer == "可以先把任务拆成小步骤，逐项完成。"
    assert result.generation_mode == "chat"
    assert result.sources == []
    store.close()


def test_local_daily_chat_works_without_a_configured_model(tmp_path):
    store = KnowledgeStore(tmp_path / "local-chat.sqlite3")

    greeting = AnswerEngine(store).answer("你好")
    thanks = AnswerEngine(store).answer("谢谢你")

    assert greeting.generation_mode == "local_chat"
    assert greeting.answer == "你好呀！想聊点什么？"
    assert thanks.generation_mode == "local_chat"
    assert "不客气" in thanks.answer
    assert greeting.sources == thanks.sources == []
    assert greeting.retrieval_mode == thanks.retrieval_mode == "none"
    store.close()


def test_personal_chat_about_textile_study_stays_in_daily_chat(tmp_path):
    store = KnowledgeStore(tmp_path / "personal-textile-chat.sqlite3")
    store.add_document("纤维资料", "fiber.txt", "棉纤维主要由纤维素构成。")

    result = AnswerEngine(store).answer("我最近学纺织，压力好大")

    assert result.generation_mode == "local_chat"
    assert "愿意说说" in result.answer
    assert result.sources == []
    store.close()


def test_professional_textile_question_uses_evidence_but_casual_textile_mention_does_not(tmp_path):
    class FakeModel:
        def chat(self, question):
            return "辛苦啦，今天工作还顺利吗？"

        def generate(self, question, passages):
            return "棉纤维吸湿性较好。[1]"

    store = KnowledgeStore(tmp_path / "textile-routing.sqlite3")
    store.add_document("纤维资料", "fiber.txt", "棉纤维吸湿性较好，常用于服装面料。")
    settings = Settings(database_path=str(tmp_path / "textile-routing.sqlite3"), api_base_url="https://example.invalid/v1", api_key="test", chat_model="chat")
    engine = AnswerEngine(store, settings=settings, model=FakeModel())

    expert = engine.answer("棉纤维的吸湿性怎么样？")
    casual = engine.answer("我今天在纺织厂上班")

    assert expert.sources[0].source == "fiber.txt"
    assert expert.generation_mode == "model"
    assert expert.answer == "棉纤维吸湿性较好。[1]"
    assert casual.answer == "辛苦啦，今天工作还顺利吗？"
    assert casual.generation_mode == "chat"
    assert casual.sources == []
    store.close()


def test_answer_context_includes_at_most_two_passages_per_document(tmp_path):
    class FakeModel:
        def generate(self, question, passages):
            assert sum(source == "dye.txt" for source, _ in passages) == 2
            return "染色受温度和时间影响。[1]"

    store = KnowledgeStore(tmp_path / "diverse-sources.sqlite3")
    store.add_document(
        "染色", "dye.txt",
        "染色结果受到温度和时间的影响。\n\n染色过程也需关注pH和浴比。\n\n助剂和设备运行同样影响染色。",
    )
    settings = Settings(api_base_url="https://example.invalid/v1", api_key="test", chat_model="chat", top_k=5)
    result = AnswerEngine(store, settings, FakeModel()).answer("染色工艺哪些因素影响温度、时间、pH、浴比和助剂？")
    assert len(result.sources) <= 2
    store.close()


def test_unrelated_knowledge_question_is_not_answered_from_textile_passages(tmp_path):
    store = KnowledgeStore(tmp_path / "out-of-domain.sqlite3")
    store.add_document("棉纤维", "cotton.txt", "棉纤维吸湿性较好，适合制作服装。")
    result = AnswerEngine(store).answer("量子计算机如何实现纠错？")

    assert result.sources == []
    assert result.generation_mode == "no_evidence"
    store.close()


@pytest.mark.parametrize("query_embedding", [None, [1.0, 0.0]])
@pytest.mark.parametrize("heading", ["常见问法：", "常见问法:", "  常见问法："])
def test_search_excludes_question_lists_from_lexical_and_hybrid_results(tmp_path, query_embedding, heading):
    store = KnowledgeStore(tmp_path / "question-lists.sqlite3")
    try:
        store.add_document(
            "染色学习", "dye.txt",
            f"{heading}活性染料染色需要哪些工艺条件？\n\n染色结果受温度、时间、浴比和前处理影响。",
            embeddings=[[1.0, 0.0], [1.0, 0.0]],
        )
        results = store.search("活性染料染色需要哪些工艺条件？", query_embedding=query_embedding)
        assert len(results) == 1
        assert "染色结果受温度" in results[0].text
        assert not results[0].text.startswith("常见问法")
    finally:
        store.close()


def test_question_list_alone_cannot_ground_a_professional_answer(tmp_path):
    store = KnowledgeStore(tmp_path / "only-questions.sqlite3")
    try:
        store.add_document("问题目录", "questions.txt", "常见问法：羊毛为什么会毡缩？")
        result = AnswerEngine(store, Settings()).answer("羊毛为什么会毡缩？")
        assert result.generation_mode == "no_evidence"
        assert result.sources == []
    finally:
        store.close()


def test_search_retains_prose_that_mentions_common_questions(tmp_path):
    store = KnowledgeStore(tmp_path / "prose.sqlite3")
    try:
        text = "羊毛在湿热和机械作用下可能毡缩。常见问法：羊毛为何毡缩？"
        store.add_document("羊毛", "wool.txt", text)
        assert store.search("羊毛为何毡缩？")[0].text == text
    finally:
        store.close()


def test_settings_load_dotenv_and_environment_overrides_it(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_BASE_URL=https://api.deepseek.com\n"
        "OPENAI_API_KEY=local-secret\n"
        "CHAT_MODEL=deepseek-chat\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("CHAT_MODEL", "override-model")

    settings = Settings.from_environment(env_file)

    assert settings.api_base_url == "https://api.deepseek.com"
    assert settings.api_key == "local-secret"
    assert settings.chat_model == "override-model"
    assert settings.can_generate
