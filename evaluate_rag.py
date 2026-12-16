"""Evaluate retrieval and answers while preserving evidence for later review."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

from textile_qa.engine import AnswerEngine
from textile_qa.knowledge import KnowledgeStore
from textile_qa.model_clients import OpenAICompatibleClient
from textile_qa.settings import Settings


DATASET_PATH = Path(__file__).parent / "data" / "evaluation" / "questions_v1.json"


def source_name(source: str) -> str:
    return source.replace("\\", "/").rsplit("/", 1)[-1]


def evaluate_dataset(
    dataset: dict[str, Any],
    store: KnowledgeStore,
    settings: Settings,
    engine: AnswerEngine | None = None,
) -> dict[str, Any]:
    """Evaluate lexical candidates and optionally the real engine.

    Gold sources are document basenames. Duplicate basenames are rejected because
    they would make relevance labels ambiguous. Review scores are preserved as
    dataset annotations and are never inferred from retrieval metrics.
    """
    cases = dataset["questions"]
    if not cases or any(not case["gold_sources"] for case in cases):
        raise ValueError("Evaluation requires questions with non-empty gold_sources")
    documents = sorted(store.list_documents(), key=lambda item: item["id"])
    names = [source_name(document["source"]) for document in documents]
    if len(names) != len(set(names)):
        raise ValueError("Document basenames must be unique for gold_sources labels")
    missing = {name for case in cases for name in case["gold_sources"]} - set(names)
    if missing:
        raise ValueError(f"Gold sources missing from knowledge base: {sorted(missing)}")
    manifest = []
    for document in documents:
        content = store.get_document(document["id"])["content"]
        manifest.append({
            "document_id": document["id"],
            "source": document["source"],
            "passages": document["passage_count"],
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })
    limit = max(settings.top_k, 10)
    rows = []
    modes: dict[str, int] = {}
    for case in cases:
        # Keep a lexical baseline even if the actual engine uses embeddings.
        results = store.search(case["question"], limit=limit)
        ranked_sources = list(dict.fromkeys(source_name(item.source) for item in results))
        expected = set(case["gold_sources"])
        rank = next((index for index, name in enumerate(ranked_sources, 1) if name in expected), None)
        top_three = set(ranked_sources[:3])
        row = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "gold_sources": case["gold_sources"],
            "retrieved_sources": ranked_sources,
            "retrieved_passages": [asdict(item) for item in results],
            "first_relevant_rank": rank,
            "document_hit_at_3": bool(expected & top_three),
            "document_recall_at_3": len(expected & top_three) / len(expected),
            "reciprocal_rank": 1 / rank if rank else 0,
            "answer_points": case["answer_points"],
            "must_not_claim": case["must_not_claim"],
            "manual_score": dict(case["manual_score"]),
        }
        if engine is not None:
            answer = engine.answer(case["question"])
            answer_sources = [source_name(item.source) for item in answer.sources]
            citations = sorted({int(value) for value in re.findall(r"\[(\d+)\]", answer.answer)})
            valid = [index for index in citations if 1 <= index <= len(answer_sources)]
            invalid = [index for index in citations if index not in valid]
            cited_sources = list(dict.fromkeys(answer_sources[index - 1] for index in valid))
            modes[answer.generation_mode] = modes.get(answer.generation_mode, 0) + 1
            row.update({
                "answer_sources": answer_sources,
                # Citation numbers refer to ordered passages, before deduplication.
                "answer_passages": [asdict(item) for item in answer.sources],
                "cited_sources": cited_sources,
                "citation_indices": citations,
                "invalid_citation_indices": invalid,
                "expected_context_source_present": bool(expected & set(answer_sources)),
                "expected_cited_source_present": bool(expected & set(cited_sources)),
                "generation_mode": answer.generation_mode,
                "retrieval_mode": answer.retrieval_mode,
                "answer": answer.answer,
            })
        rows.append(row)
    total = len(rows)

    def mean(key: str) -> float:
        return round(sum(row[key] for row in rows) / total, 3)

    return {
        "report_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset["dataset_id"],
        "dataset_sha256": hashlib.sha256(
            json.dumps(dataset, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "documents": len(manifest),
        "passages": sum(item["passages"] for item in manifest),
        "corpus_manifest": manifest,
        "questions": total,
        "configuration": {
            "candidate_retrieval_mode": "lexical",
            "candidate_passage_limit": limit,
            "engine_top_k": settings.top_k,
            "engine_score_threshold": 0.08,
            "max_passages_per_document": 2,
            "chat_model": settings.chat_model,
            "embedding_model": settings.embedding_model,
            "history": "empty",
        },
        "metric_definitions": {
            "retrieval_document_hit_at_3": "去重后前三份候选资料是否命中任意标注目标资料，再对题目取平均",
            "retrieval_document_recall_at_3": "每题前三份候选资料覆盖的标注目标资料数 / 该题目标资料总数，再取平均",
            "retrieval_document_mrr": "有限候选列表内首份目标资料排名倒数的平均，未命中记 0",
            "end_to_end_expected_context_source_rate": "真实回答上下文含任意目标资料的题目比例",
            "end_to_end_expected_cited_source_rate": "回答正文的有效编号引用含任意目标资料的题目比例，不判断语义支持",
        },
        "retrieval_document_hit_at_3": mean("document_hit_at_3"),
        "retrieval_document_recall_at_3": mean("document_recall_at_3"),
        "retrieval_document_mrr": mean("reciprocal_rank"),
        "retrieval_only": engine is None,
        "end_to_end_expected_context_source_rate": None if engine is None else mean("expected_context_source_present"),
        "end_to_end_expected_cited_source_rate": None if engine is None else mean("expected_cited_source_present"),
        "generation_modes": modes,
        "manual_answer_review": "人工评分尚未填写。自动资料命中与编号检查不代表答案正确或引用忠实。",
        "cases": rows,
    }


def main() -> None:
    # Windows redirected output may default to GBK, which cannot encode all
    # technical symbols in preserved evidence. Reports use UTF-8 consistently.
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="纺织知识问答检索与端到端评测")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="评测集 JSON 路径")
    parser.add_argument("--retrieval-only", action="store_true", help="只评测词项检索，不调用聊天模型")
    parser.add_argument("--output", type=Path, help="将评测结果另存为 JSON")
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    settings = Settings.from_environment()
    store = KnowledgeStore(settings.database_path)
    try:
        engine = None if args.retrieval_only else AnswerEngine(store, settings, OpenAICompatibleClient(settings))
        report = evaluate_dataset(dataset, store, settings, engine)
        serialized = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)
    finally:
        store.close()


if __name__ == "__main__":
    main()
