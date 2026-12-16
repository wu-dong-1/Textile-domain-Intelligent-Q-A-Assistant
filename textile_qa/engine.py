from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol, Sequence

from .daily_chat import DailyChatModel
from .knowledge import KnowledgeStore, Passage
from .model_clients import ModelRequestError
from .settings import Settings


class ModelClient(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
    def generate(
        self, question: str, passages: Sequence[tuple[str, str]], history: Sequence[dict[str, str]] = ()
    ) -> str: ...
    def chat(self, question: str, history: Sequence[dict[str, str]] = ()) -> str: ...


@dataclass(frozen=True)
class Answer:
    answer: str
    sources: list[Passage]
    retrieval_mode: str
    generation_mode: str


class AnswerEngine:
    """Answer questions from stored textile passages and attach traceable sources."""

    def __init__(self, store: KnowledgeStore, settings: Settings | None = None, model: ModelClient | None = None):
        self.store = store
        self.settings = settings or Settings.from_environment()
        self.model = model
        self.daily_chat = DailyChatModel()

    def ingest(self, title: str, source: str, text: str) -> int:
        from .knowledge import split_text

        chunks = split_text(text)
        embeddings = None
        if self.settings.can_embed and self.model:
            try:
                embeddings = self.model.embed(chunks)
            except ModelRequestError:
                embeddings = None
        return self.store.add_document(title, source, text, embeddings)

    def answer(self, question: str, history: Sequence[dict[str, str]] = ()) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question is required")
        if self._is_textile_question(question):
            return self._answer_textile_question(question, history)
        if self.daily_chat.is_personal_chat(question):
            if history and self.settings.can_generate and self.model:
                try:
                    chat = getattr(self.model, "chat", None)
                    if chat:
                        return Answer(chat(question, history), [], "none", "chat")
                except ModelRequestError:
                    pass
            local_reply = self.daily_chat.reply(question) or self.daily_chat.fallback()
            return Answer(local_reply, [], "none", "local_chat")
        if self._is_out_of_scope_expert_question(question):
            return Answer("我可以进行日常聊天，也专注回答纺织专业问题。这个问题属于其他专业领域，当前知识库没有可靠依据。", [], "none", "no_evidence")
        if not self._is_textile_question(question):
            local_reply = self.daily_chat.reply(question)
            if local_reply and history and self.settings.can_generate and self.model:
                try:
                    chat = getattr(self.model, "chat", None)
                    if chat:
                        return Answer(chat(question, history), [], "none", "chat")
                except ModelRequestError:
                    pass
            if local_reply:
                return Answer(local_reply, [], "none", "local_chat")
            if self.settings.can_generate and self.model:
                try:
                    chat = getattr(self.model, "chat", None)
                    if chat:
                        return Answer(chat(question, history) if history else chat(question), [], "none", "chat")
                except ModelRequestError:
                    pass
            return Answer(self.daily_chat.fallback(), [], "none", "local_chat")
        return self._answer_textile_question(question, history)

    def _answer_textile_question(self, question: str, history: Sequence[dict[str, str]] = ()) -> Answer:
        query_embedding = None
        if self.settings.can_embed and self.model:
            try:
                query_embedding = self.model.embed([question])[0]
            except (ModelRequestError, IndexError):
                query_embedding = None
        retrieval_mode = "hybrid" if query_embedding else "lexical"
        previous_questions = [item["content"] for item in history[-8:] if item.get("role") == "user"]
        search_question = " ".join([*previous_questions, question])
        sources = self.store.search(search_question, self.settings.top_k, query_embedding)
        # The lexical rank is relative to this result set. Requiring meaningful
        # term overlap prevents weak matches from unrelated passages grounding an answer.
        sources = [source for source in sources if source.score >= 0.08]
        # A document can have several highly ranked adjacent chunks. Keep up to
        # two per document so one source does not crowd out evidence elsewhere,
        # and the UI does not repeat the same file many times.
        per_document: dict[int, int] = {}
        diversified = []
        for source in sources:
            count = per_document.get(source.document_id, 0)
            if count >= 2:
                continue
            diversified.append(source)
            per_document[source.document_id] = count + 1
            if len(diversified) >= self.settings.top_k:
                break
        sources = diversified
        if not sources:
            return Answer("这是纺织专业问题，但当前知识库没有检索到足够相关的资料。请补充材料、工艺或标准等背景，或先添加对应专业资料。", [], retrieval_mode, "no_evidence")
        generation_mode = "extractive"
        answer = self._extractive_answer(sources)
        if self.settings.can_generate and self.model:
            try:
                passages = [(source.source, source.text) for source in sources]
                answer = (
                    self.model.generate(question, passages, history)
                    if history
                    else self.model.generate(question, passages)
                )
                generation_mode = "model"
            except ModelRequestError:
                generation_mode = "extractive_fallback"
        return Answer(answer, sources, retrieval_mode, generation_mode)

    @staticmethod
    def _is_textile_question(question: str) -> bool:
        """Require both a textile topic and a clear request for technical information."""
        textile_terms = (
            "纺织", "纤维", "纱线", "织物", "面料", "经纱", "纬纱", "机织", "针织", "织造",
            "纺纱", "染色", "染整", "色牢度", "回潮率", "捻度", "线密度", "克重", "起球",
            "勾丝", "耐磨", "棉布", "棉纤维", "涤纶", "聚酯纤维", "锦纶", "羊毛", "蚕丝",
            "真丝", "织物组织", "染料", "纺织品", "tex", "denier", "旦尼尔", "缝纫", "服装面料",
            "平纹", "斜纹", "缎纹", "经纬", "浮长", "一上一下", "毡缩", "毡化", "公定回潮率",
            "湿摩擦", "耐皂洗", "耐汗渍", "色差", "透湿", "透气性", "撕破", "断裂强力", "线圈",
            "活性染料", "分散染料", "酸性染料", "粘胶", "黏胶", "莫代尔", "莱赛尔", "腈纶",
            "混纺", "纤维比例", "燃烧法",
        )
        normalized = question.lower()
        has_textile_topic = any(term in normalized for term in textile_terms)
        has_standard_number = bool(re.search(r"\b(?:gb\s*/?\s*t|iso)\s*[-.]?\s*\d", normalized))
        asks_for_expertise = any(
            marker in normalized
            for marker in (
                "怎么", "如何", "什么", "多少", "哪些", "区别", "特点", "原理", "检测", "测试",
                "测定", "计算", "定义", "含量", "等级", "介绍", "解释", "说明", "分析", "比较",
                "性能", "工艺", "方法", "要求", "适用", "知识", "吗", "标准", "吸湿", "透气",
                "克重", "强力", "缩水", "阻燃", "耐磨", "透湿", "回潮", "捻度", "色牢度", "成分",
                "平纹", "斜纹", "缎纹", "起球", "摩擦", "撕破", "毡缩", "浮长", "tex", "旦尼尔",
                "混纺", "燃烧法", "纤维比例",
            )
        )
        return (has_textile_topic or has_standard_number) and (asks_for_expertise or has_standard_number)

    @staticmethod
    def _is_out_of_scope_expert_question(question: str) -> bool:
        specialist_topics = (
            "量子计算", "计算机网络", "机器学习", "神经网络", "数据库", "算法复杂度", "电路设计",
            "电磁场", "化学反应", "药物剂量", "临床诊断", "法律条文", "税务筹划", "投资组合",
        )
        return any(topic in question.lower() for topic in specialist_topics)

    @staticmethod
    def _extractive_answer(sources: Sequence[Passage]) -> str:
        return "已检索到相关资料。当前模型暂不可用，我先保留原文出处供你核对，避免改写时引入误差。"
