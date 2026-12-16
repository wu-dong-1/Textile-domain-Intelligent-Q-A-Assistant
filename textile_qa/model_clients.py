from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Sequence

from .settings import Settings


class ModelRequestError(RuntimeError):
    pass


class OpenAICompatibleClient:
    """Adapter for OpenAI-compatible embedding and chat-completion endpoints."""

    def __init__(self, settings: Settings, timeout: float = 45):
        self.settings = settings
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.settings.can_embed:
            raise ModelRequestError("Embedding model is not configured")
        payload = self._post("/embeddings", {"model": self.settings.embedding_model, "input": list(texts)})
        items = sorted(payload["data"], key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in items]

    def generate(
        self,
        question: str,
        passages: Sequence[tuple[str, str]],
        history: Sequence[dict[str, str]] = (),
    ) -> str:
        if not self.settings.can_generate:
            raise ModelRequestError("Chat model is not configured")
        evidence = "\n\n".join(f"[{index}] 来源：{source}\n{text}" for index, (source, text) in enumerate(passages, 1))
        payload = self._post(
            "/chat/completions",
            {
                "model": self.settings.chat_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": (
                        "你是纺织专业问答助手，只依据本次提供的资料回答纺织专业问题。使用简体中文，先直接回应问题，再按需解释关键原因或步骤，表达清楚、简洁，避免重复资料原文。"
                        "重要事实和数值在对应句末标注来源编号，例如[1]。区分资料明确记载的事实与推论。资料没有覆盖的内容要明确指出，不得凭常识补写标准条款、试验参数、数值或工艺配方。"
                        "仅列出问题的段落、目录或标题不能作为结论依据。不要将资料未说明的具体机理写成既定事实。"
                        "问题指定某类染料或工艺时，不要把资料中的通用染色因素直接表述为该类工艺已验证的专属条件；区分机理、一般影响因素和具体配方。比较针织与机织时，避免绝对化结论，不把延伸性等同于弹性回复率；资料不足时说明比较边界。不要仅凭结构描述补写未在资料中出现的微观变形过程或受力机理。"
                        "提到标准编号时提醒核对适用范围和现行版本。解读检验报告时，按资料列出判定所需的核对项，缺失的依据要说明。"
                        "问题缺少纤维种类、工艺条件、标准版本等关键信息时，先说明答案适用范围，必要时提出一个简短的澄清问题。\n\n参考资料：\n" + evidence
                    )},
                    *history[-12:],
                    {"role": "user", "content": question},
                ],
            },
        )
        return payload["choices"][0]["message"]["content"].strip()

    def chat(self, question: str, history: Sequence[dict[str, str]] = ()) -> str:
        """Answer everyday questions without querying or citing textile documents."""
        if not self.settings.can_generate:
            raise ModelRequestError("Chat model is not configured")
        payload = self._post(
            "/chat/completions",
            {
                "model": self.settings.chat_model,
                "temperature": 0.7,
                "messages": [
                    {"role": "system", "content": (
                        "你是友好、自然的中文聊天助手，可以进行日常聊天。简洁回答，保持上下文。"
                        "如果用户提出纺织专业问题，请提示可以继续询问纺织知识助手，不要编造专业数据。"
                    )},
                    *history[-12:],
                    {"role": "user", "content": question},
                ],
            },
        )
        return payload["choices"][0]["message"]["content"].strip()

    def _post(self, endpoint: str, payload: dict) -> dict:
        request = Request(
            self.settings.api_base_url + endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.settings.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, KeyError, ValueError) as error:
            raise ModelRequestError(f"Model request failed: {error}") from error
