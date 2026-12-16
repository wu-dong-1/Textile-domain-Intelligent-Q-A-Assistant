from textile_qa.model_clients import OpenAICompatibleClient
from textile_qa.settings import Settings


def test_textile_prompt_preserves_scope_and_comparison_boundaries(monkeypatch):
    settings = Settings(
        api_base_url="https://example.invalid/v1",
        api_key="test-key",
        chat_model="test-model",
    )
    client = OpenAICompatibleClient(settings)
    captured = {}

    def fake_post(endpoint, payload):
        captured["endpoint"] = endpoint
        captured["payload"] = payload
        return {"choices": [{"message": {"content": "已回答。[1]"}}]}

    monkeypatch.setattr(client, "_post", fake_post)

    result = client.generate("活性染料染色要注意什么？", [("dye.txt", "活性染料通常用于纤维素纤维。")])

    prompt = captured["payload"]["messages"][0]["content"]
    assert result == "已回答。[1]"
    assert "不要把资料中的通用染色因素直接表述为该类工艺已验证的专属条件" in prompt
    assert "不把延伸性等同于弹性回复率" in prompt
    assert "不要仅凭结构描述补写未在资料中出现的微观变形过程或受力机理" in prompt
    assert "来源：dye.txt" in prompt
