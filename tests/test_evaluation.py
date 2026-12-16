from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from evaluate_rag import evaluate_dataset
from textile_qa.engine import Answer
from textile_qa.knowledge import KnowledgeStore, Passage
from textile_qa.settings import Settings


class RankedStore:
    """Fixed retrieval results with independent, hand-calculated expectations."""

    def list_documents(self):
        return [
            {"id": index, "source": name, "passage_count": 1}
            for index, name in enumerate(["a.txt", "b.txt", "c.txt", "d.txt"], 1)
        ]

    def get_document(self, document_id):
        return {"content": f"Document {document_id}"}

    def search(self, question, limit):
        return [
            Passage(1, 1, "A", "a.txt", "first A passage", 1.0),
            Passage(2, 1, "A", "a.txt", "second A passage", 0.9),
            Passage(3, 2, "B", "b.txt", "B passage", 0.8),
            Passage(4, 3, "C", "c.txt", "C passage", 0.7),
            Passage(5, 4, "D", "d.txt", "D passage", 0.6),
        ][:limit]


def dataset(gold=None):
    return {"dataset_id": "test", "questions": [{
        "id": "Q1", "category": "test", "question": "test question",
        "gold_sources": gold or ["b.txt", "d.txt"],
        "answer_points": ["test point"], "must_not_claim": [],
        "manual_score": {"correctness_0_2": None},
    }]}


def test_hit_recall_and_mrr_have_distinct_document_definitions():
    report = evaluate_dataset(dataset(), RankedStore(), Settings())
    assert report["retrieval_document_hit_at_3"] == 1.0
    assert report["retrieval_document_recall_at_3"] == 0.5
    assert report["retrieval_document_mrr"] == 0.5
    assert report["cases"][0]["retrieved_sources"] == ["a.txt", "b.txt", "c.txt", "d.txt"]
    assert report["end_to_end_expected_cited_source_rate"] is None
    assert report["generation_modes"] == {}


def test_context_presence_does_not_count_as_an_answer_citation():
    class Engine:
        def answer(self, question):
            return Answer("Claim [1] and invalid [0][9].", RankedStore().search(question, 3), "lexical", "model")

    original = dataset()
    saved = deepcopy(original)
    report = evaluate_dataset(original, RankedStore(), Settings(), Engine())
    row = report["cases"][0]
    assert report["end_to_end_expected_context_source_rate"] == 1.0
    assert report["end_to_end_expected_cited_source_rate"] == 0.0
    assert row["invalid_citation_indices"] == [0, 9]
    assert row["cited_sources"] == ["a.txt"]
    assert row["answer_passages"][1]["text"] == "second A passage"
    assert row["manual_score"]["correctness_0_2"] is None
    assert original == saved


def test_citation_numbers_refer_to_passages_before_document_deduplication():
    class Engine:
        def answer(self, question):
            return Answer("Claim [3].", RankedStore().search(question, 3), "lexical", "model")

    report = evaluate_dataset(dataset(), RankedStore(), Settings(), Engine())
    assert report["cases"][0]["cited_sources"] == ["b.txt"]
    assert report["end_to_end_expected_cited_source_rate"] == 1.0


def test_fallback_is_recorded_without_fabricating_answer_quality():
    class Engine:
        def answer(self, question):
            return Answer("Model unavailable.", RankedStore().search(question, 3), "lexical", "extractive_fallback")

    report = evaluate_dataset(dataset(), RankedStore(), Settings(), Engine())
    assert report["generation_modes"] == {"extractive_fallback": 1}
    assert report["end_to_end_expected_cited_source_rate"] == 0.0


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError, match="requires questions"):
        evaluate_dataset({"questions": []}, RankedStore(), Settings())


def test_missing_gold_source_is_rejected():
    with pytest.raises(ValueError, match="missing from knowledge base"):
        evaluate_dataset(dataset(["missing.txt"]), RankedStore(), Settings())


def test_real_store_manifest_tracks_document_content_without_secrets(tmp_path):
    store = KnowledgeStore(tmp_path / "eval.sqlite3")
    try:
        store.add_document("棉", "cotton.txt", "棉纤维吸湿性较好。")
        settings = Settings(api_key="secret-must-not-leak")
        first = evaluate_dataset(dataset(["cotton.txt"]), store, settings)
        store.add_document("棉", "cotton.txt", "棉纤维主要由纤维素构成。")
        second = evaluate_dataset(dataset(["cotton.txt"]), store, settings)
        assert first["corpus_manifest"][0]["content_sha256"] != second["corpus_manifest"][0]["content_sha256"]
        assert "secret-must-not-leak" not in str(first)
        assert first["dataset_sha256"] == second["dataset_sha256"]
    finally:
        store.close()


def test_duplicate_basenames_are_rejected(tmp_path):
    store = KnowledgeStore(tmp_path / "duplicates.sqlite3")
    try:
        store.add_document("A", "one/a.txt", "cotton")
        store.add_document("B", "two/a.txt", "wool")
        with pytest.raises(ValueError, match="basenames must be unique"):
            evaluate_dataset(dataset(["a.txt"]), store, Settings())
    finally:
        store.close()


def test_cli_retrieval_only_outputs_utf8_with_non_utf8_shell_default(tmp_path):
    database = tmp_path / "cli.sqlite3"
    store = KnowledgeStore(database)
    store.add_document("测试", "a.txt", "单位面积质量为 g/m²。")
    store.close()
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps(dataset(["a.txt"])), encoding="utf-8")
    output = tmp_path / "result.json"
    env = {**os.environ, "TEXTILE_QA_DATABASE": str(database), "PYTHONIOENCODING": "ascii"}
    process = subprocess.run(
        [sys.executable, "evaluate_rag.py", "--retrieval-only", "--dataset", str(questions), "--output", str(output)],
        cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True,
    )
    assert process.returncode == 0, process.stderr.decode("utf-8", errors="replace")
    assert json.loads(process.stdout.decode("utf-8")) == json.loads(output.read_text(encoding="utf-8"))
