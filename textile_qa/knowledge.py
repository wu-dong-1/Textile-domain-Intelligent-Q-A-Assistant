from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
from typing import Sequence
from uuid import uuid4


@dataclass(frozen=True)
class Passage:
    id: int
    document_id: int
    title: str
    source: str
    text: str
    score: float


def split_text(text: str, max_chars: int = 500, overlap: int = 60) -> list[str]:
    """Split prose on paragraph and sentence boundaries with small overlap."""
    if max_chars < 1 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Require max_chars > overlap >= 0")
    chunks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            chunks.append(paragraph)
            continue
        sentences = re.split(r"(?<=[。！？.!?；;])", paragraph)
        current = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if current and len(current) + len(sentence) > max_chars:
                chunks.append(current)
                current = current[-overlap:] + sentence if overlap else sentence
            else:
                current += sentence
            while len(current) > max_chars:
                chunks.append(current[:max_chars])
                current = current[max_chars - overlap :] if overlap else current[max_chars:]
        if current:
            chunks.append(current)
    return chunks


def _tokens(text: str) -> list[str]:
    """Produce useful lexical features for Chinese and Latin technical terms."""
    tokens: list[str] = []
    for piece in re.findall(r"[\u3400-\u9fff]+|[a-zA-Z0-9_.+-]+", text.lower()):
        if re.fullmatch(r"[\u3400-\u9fff]+", piece):
            # Single Chinese characters are too common to discriminate technical
            # passages. Bigrams and trigrams retain useful phrase-level evidence.
            tokens.extend(piece[i : i + n] for n in (2, 3) for i in range(len(piece) - n + 1))
        else:
            tokens.append(piece)
    return tokens


_TEXTILE_SYNONYM_GROUPS = (
    ("平纹", "平布", "一上一下", "经纬交替"),
    ("斜纹", "斜纹组织", "斜向纹路"),
    ("缎纹", "缎纹组织", "浮长"),
    ("针织", "针织物", "线圈", "纬编", "经编"),
    ("tex", "特克斯", "线密度"),
    ("旦尼尔", "denier"),
    ("捻度", "捻回", "捻向"),
    ("毡缩", "缩绒", "毡化"),
    ("起球", "起毛起球", "毛球"),
    ("耐磨", "磨耗", "耐磨性"),
    ("撕破", "撕裂", "撕破强力"),
    ("透气", "透气性", "空气透过"),
    ("透湿", "水蒸气传递", "透湿性"),
    ("回潮率", "公定回潮率"),
    ("色牢度", "耐摩擦", "耐皂洗", "耐汗渍"),
    ("涤纶", "聚酯纤维"),
    ("锦纶", "聚酰胺纤维"),
    ("腈纶", "聚丙烯腈纤维"),
    ("粘胶", "黏胶", "再生纤维素"),
    ("检测报告", "检验报告", "试验报告"),
    ("判断合格", "是否合格", "判定依据", "合格判定"),
    ("产品标准", "执行标准", "标准版本", "产品限值"),
)
_TEXTILE_SYNONYMS = {term: group for group in _TEXTILE_SYNONYM_GROUPS for term in group}


def _expanded_query_tokens(query: str) -> Counter[str]:
    tokens = Counter(_tokens(query))
    normalized = query.lower()
    for term, group in _TEXTILE_SYNONYMS.items():
        if term.lower() in normalized:
            for synonym in group:
                if synonym.lower() != term.lower():
                    for token in set(_tokens(synonym)):
                        # Preserve query-term weights while giving expanded terms
                        # enough weight to recover passages using a synonym.
                        tokens[token] = max(tokens[token], 0.35)
    return tokens


class KnowledgeStore:
    """Persistent passage store with lexical and optional dense hybrid retrieval."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(source)
            );
            CREATE TABLE IF NOT EXISTS passages (
                id INTEGER PRIMARY KEY,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding TEXT,
                UNIQUE(document_id, ordinal)
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                sources TEXT NOT NULL DEFAULT '[]',
                generation_mode TEXT NOT NULL DEFAULT '',
                retrieval_mode TEXT NOT NULL DEFAULT '',
                feedback TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """
        )
        conversation_columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(conversations)")}
        if "pinned" not in conversation_columns:
            self.connection.execute("ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
        message_columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(conversation_messages)")}
        if "feedback" not in message_columns:
            self.connection.execute("ALTER TABLE conversation_messages ADD COLUMN feedback TEXT NOT NULL DEFAULT ''")
        self.connection.execute("PRAGMA foreign_keys = ON")
        document_columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(documents)")}
        if "content" not in document_columns:
            self.connection.execute("ALTER TABLE documents ADD COLUMN content TEXT NOT NULL DEFAULT ''")
            self.connection.commit()
            # Existing databases stored only passages. Reassemble those passages
            # so their source documents remain readable after this migration.
            document_rows = self.connection.execute("SELECT id FROM documents WHERE content = ''").fetchall()
            for document_row in document_rows:
                passage_rows = self.connection.execute(
                    "SELECT text FROM passages WHERE document_id=? ORDER BY ordinal", (document_row["id"],)
                ).fetchall()
                content = "\n\n".join(row["text"] for row in passage_rows)
                self.connection.execute("UPDATE documents SET content=? WHERE id=?", (content, document_row["id"]))
            self.connection.commit()
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def get_setting(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self.connection.execute("SELECT value FROM app_settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._lock, self.connection:
            self.connection.execute(
                "INSERT INTO app_settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def list_documents(self) -> list[dict[str, object]]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT d.id, d.title, d.source, d.created_at, COUNT(p.id) AS passage_count "
                "FROM documents d LEFT JOIN passages p ON p.document_id=d.id "
                "GROUP BY d.id ORDER BY d.created_at DESC, d.id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_document(self, document_id: int) -> dict[str, object] | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT id, title, source, content, created_at FROM documents WHERE id=?", (document_id,)
            ).fetchone()
        return dict(row) if row else None

    def delete_document(self, document_id: int) -> bool:
        with self._lock, self.connection:
            cursor = self.connection.execute("DELETE FROM documents WHERE id=?", (document_id,))
        return cursor.rowcount > 0

    def update_document(
        self, document_id: int, title: str, source: str, text: str,
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> int:
        chunks = split_text(text)
        if not title.strip() or not source.strip() or not chunks:
            raise ValueError("title, source, and non-empty text are required")
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("Embedding count must match passage count")
        with self._lock, self.connection:
            exists = self.connection.execute("SELECT 1 FROM documents WHERE id=?", (document_id,)).fetchone()
            duplicate = self.connection.execute(
                "SELECT id FROM documents WHERE source=? AND id<>?", (source.strip(), document_id)
            ).fetchone()
            if not exists:
                raise KeyError(document_id)
            if duplicate:
                raise ValueError("source is already used by another document")
            self.connection.execute(
                "UPDATE documents SET title=?, source=?, content=? WHERE id=?",
                (title.strip(), source.strip(), text, document_id),
            )
            self.connection.execute("DELETE FROM passages WHERE document_id=?", (document_id,))
            for ordinal, chunk in enumerate(chunks):
                embedding = json.dumps(list(embeddings[ordinal])) if embeddings is not None else None
                self.connection.execute(
                    "INSERT INTO passages(document_id, ordinal, text, embedding) VALUES (?, ?, ?, ?)",
                    (document_id, ordinal, chunk, embedding),
                )
        return len(chunks)

    def export_backup(self) -> dict[str, object]:
        with self._lock:
            documents = [dict(row) for row in self.connection.execute(
                "SELECT id, title, source, content, created_at FROM documents ORDER BY id"
            )]
            passages = [dict(row) for row in self.connection.execute(
                "SELECT document_id, ordinal, text, embedding FROM passages ORDER BY document_id, ordinal"
            )]
            conversations = [dict(row) for row in self.connection.execute(
                "SELECT id, title, pinned, created_at, updated_at FROM conversations ORDER BY created_at"
            )]
            messages = [dict(row) for row in self.connection.execute(
                "SELECT conversation_id, role, content, sources, generation_mode, retrieval_mode, feedback, created_at "
                "FROM conversation_messages ORDER BY id"
            )]
            settings = [dict(row) for row in self.connection.execute("SELECT key, value FROM app_settings ORDER BY key")]
        return {"format": "textile-qa-backup-v1", "documents": documents, "passages": passages,
                "conversations": conversations, "messages": messages, "settings": settings}

    def restore_backup(self, backup: dict[str, object]) -> None:
        if backup.get("format") != "textile-qa-backup-v1":
            raise ValueError("不支持的备份格式")
        documents = backup.get("documents")
        passages = backup.get("passages")
        conversations = backup.get("conversations")
        messages = backup.get("messages")
        settings = backup.get("settings", [])
        if not all(isinstance(value, list) for value in (documents, passages, conversations, messages, settings)):
            raise ValueError("备份文件结构不完整")
        try:
            for document in documents:
                if not isinstance(document, dict) or not all(key in document for key in ("id", "title", "source", "created_at")):
                    raise ValueError("备份中的资料记录不完整")
                document.setdefault("content", "")
            for passage in passages:
                if not isinstance(passage, dict) or not all(key in passage for key in ("document_id", "ordinal", "text")):
                    raise ValueError("备份中的知识片段不完整")
                passage.setdefault("embedding", None)
            for conversation in conversations:
                if not isinstance(conversation, dict) or not all(key in conversation for key in ("id", "title", "created_at", "updated_at")):
                    raise ValueError("备份中的会话记录不完整")
                conversation.setdefault("pinned", 0)
            for message in messages:
                if not isinstance(message, dict) or not all(key in message for key in ("conversation_id", "role", "content")):
                    raise ValueError("备份中的消息记录不完整")
                message.setdefault("sources", "[]"); message.setdefault("generation_mode", "")
                message.setdefault("retrieval_mode", ""); message.setdefault("feedback", ""); message.setdefault("created_at", "")
            for setting in settings:
                if not isinstance(setting, dict) or not all(key in setting for key in ("key", "value")):
                    raise ValueError("备份中的设置记录不完整")
        except (AttributeError, TypeError) as error:
            raise ValueError("备份文件结构无效") from error
        with self._lock, self.connection:
            self.connection.execute("DELETE FROM conversation_messages")
            self.connection.execute("DELETE FROM conversations")
            self.connection.execute("DELETE FROM passages")
            self.connection.execute("DELETE FROM documents")
            self.connection.execute("DELETE FROM app_settings")
            for document in documents:
                self.connection.execute(
                    "INSERT INTO documents(id, title, source, content, created_at) VALUES (?, ?, ?, ?, ?)",
                    (document["id"], document["title"], document["source"], document["content"], document["created_at"]),
                )
            for passage in passages:
                self.connection.execute(
                    "INSERT INTO passages(document_id, ordinal, text, embedding) VALUES (?, ?, ?, ?)",
                    (passage["document_id"], passage["ordinal"], passage["text"], passage["embedding"]),
                )
            for conversation in conversations:
                self.connection.execute(
                    "INSERT INTO conversations(id, title, pinned, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (conversation["id"], conversation["title"], conversation["pinned"],
                     conversation["created_at"], conversation["updated_at"]),
                )
            for message in messages:
                self.connection.execute(
                    "INSERT INTO conversation_messages(conversation_id, role, content, sources, generation_mode, "
                    "retrieval_mode, feedback, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (message["conversation_id"], message["role"], message["content"], message["sources"],
                     message["generation_mode"], message["retrieval_mode"], message["feedback"], message["created_at"]),
                )
            for setting in settings:
                self.connection.execute("INSERT INTO app_settings(key, value) VALUES (?, ?)", (setting["key"], setting["value"]))

    def create_conversation(self, title: str = "新会话") -> dict[str, str]:
        conversation_id = str(uuid4())
        with self._lock, self.connection:
            self.connection.execute(
                "INSERT INTO conversations(id, title) VALUES (?, ?)", (conversation_id, title.strip() or "新会话")
            )
        return {"id": conversation_id, "title": title.strip() or "新会话"}

    def list_conversations(self, query: str = "") -> list[dict[str, object]]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT c.id, c.title, c.pinned, c.created_at, c.updated_at, COUNT(m.id) AS message_count "
                "FROM conversations c LEFT JOIN conversation_messages m ON m.conversation_id=c.id "
                "WHERE c.title LIKE ? GROUP BY c.id ORDER BY c.pinned DESC, c.updated_at DESC, c.created_at DESC",
                (f"%{query}%",),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, object] | None:
        with self._lock:
            conversation = self.connection.execute(
                "SELECT id, title, pinned, created_at, updated_at FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
            if conversation is None:
                return None
            messages = self.connection.execute(
                "SELECT id, role, content, sources, generation_mode, retrieval_mode, feedback, created_at "
                "FROM conversation_messages WHERE conversation_id=? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return {
            **dict(conversation),
            "messages": [
                {**dict(message), "sources": json.loads(message["sources"])} for message in messages
            ],
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock, self.connection:
            cursor = self.connection.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
        return cursor.rowcount > 0

    def update_conversation(self, conversation_id: str, title: str | None = None, pinned: bool | None = None) -> bool:
        assignments: list[str] = []
        values: list[object] = []
        if title is not None:
            if not title.strip():
                raise ValueError("title is required")
            assignments.append("title=?")
            values.append(title.strip()[:120])
        if pinned is not None:
            assignments.append("pinned=?")
            values.append(int(pinned))
        if not assignments:
            return self.get_conversation(conversation_id) is not None
        values.append(conversation_id)
        with self._lock, self.connection:
            cursor = self.connection.execute(
                f"UPDATE conversations SET {', '.join(assignments)}, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                values,
            )
        return cursor.rowcount > 0

    def clear_conversation_messages(self, conversation_id: str) -> bool:
        with self._lock, self.connection:
            exists = self.connection.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone()
            if not exists:
                return False
            self.connection.execute("DELETE FROM conversation_messages WHERE conversation_id=?", (conversation_id,))
            self.connection.execute(
                "UPDATE conversations SET title='新会话', updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (conversation_id,),
            )
        return True

    def set_message_feedback(self, message_id: int, feedback: str) -> bool:
        with self._lock, self.connection:
            cursor = self.connection.execute(
                "UPDATE conversation_messages SET feedback=? WHERE id=? AND role='assistant'",
                (feedback, message_id),
            )
        return cursor.rowcount > 0

    def cleanup_conversations(self, older_than_days: int) -> int:
        if older_than_days <= 0:
            return 0
        with self._lock, self.connection:
            cursor = self.connection.execute(
                "DELETE FROM conversations WHERE pinned=0 AND updated_at < datetime('now', ?)",
                (f"-{older_than_days} days",),
            )
        return cursor.rowcount

    def save_conversation_turn(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        sources: Sequence[dict[str, object]],
        generation_mode: str,
        retrieval_mode: str,
    ) -> None:
        with self._lock, self.connection:
            row = self.connection.execute(
                "SELECT title FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
            if row is None:
                raise KeyError(conversation_id)
            if row["title"] == "新会话":
                title = question.strip().replace("\n", " ")[:32]
                self.connection.execute(
                    "UPDATE conversations SET title=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                    (title or "新会话", conversation_id),
                )
            else:
                self.connection.execute(
                    "UPDATE conversations SET updated_at=CURRENT_TIMESTAMP WHERE id=?", (conversation_id,)
                )
            self.connection.executemany(
                "INSERT INTO conversation_messages(conversation_id, role, content, sources, generation_mode, retrieval_mode) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (conversation_id, "user", question, "[]", "", ""),
                    (
                        conversation_id,
                        "assistant",
                        answer,
                        json.dumps(list(sources), ensure_ascii=False),
                        generation_mode,
                        retrieval_mode,
                    ),
                ],
            )

    def add_document(
        self,
        title: str,
        source: str,
        text: str,
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> int:
        chunks = split_text(text)
        if not title.strip() or not source.strip() or not chunks:
            raise ValueError("title, source, and non-empty text are required")
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("Embedding count must match passage count")
        with self._lock, self.connection:
            old = self.connection.execute("SELECT id FROM documents WHERE source=?", (source,)).fetchone()
            if old:
                self.connection.execute("DELETE FROM documents WHERE id=?", (old["id"],))
            cursor = self.connection.execute(
                "INSERT INTO documents(title, source, content) VALUES (?, ?, ?)",
                (title.strip(), source.strip(), text),
            )
            document_id = int(cursor.lastrowid)
            for ordinal, chunk in enumerate(chunks):
                embedding = json.dumps(list(embeddings[ordinal])) if embeddings is not None else None
                self.connection.execute(
                    "INSERT INTO passages(document_id, ordinal, text, embedding) VALUES (?, ?, ?, ?)",
                    (document_id, ordinal, chunk, embedding),
                )
        return len(chunks)

    def search(self, query: str, limit: int = 5, query_embedding: Sequence[float] | None = None) -> list[Passage]:
        if limit < 1:
            raise ValueError("limit must be positive")
        with self._lock:
            rows = self.connection.execute(
                "SELECT p.id, d.id AS document_id, d.title, d.source, p.text, p.embedding FROM passages p "
                "JOIN documents d ON d.id=p.document_id"
            ).fetchall()
        if not rows:
            return []
        query_weights = _expanded_query_tokens(query)
        document_tokens = [_tokens(row["text"]) for row in rows]
        frequencies = [Counter(tokens) for tokens in document_tokens]
        document_frequency = Counter(token for counts in frequencies for token in counts)
        total = len(rows)
        average_length = sum(map(len, document_tokens)) / total or 1
        dense_available = query_embedding is not None and any(row["embedding"] for row in rows)
        lexical_scores: list[float] = []
        for counts, tokens in zip(frequencies, document_tokens):
            score = 0.0
            for token, query_weight in query_weights.items():
                tf = counts[token]
                if not tf:
                    continue
                df = document_frequency[token]
                inverse_frequency = math.log(1 + (total - df + 0.5) / (df + 0.5))
                denominator = tf + 1.5 * (1 - 0.75 + 0.75 * len(tokens) / average_length)
                score += query_weight * inverse_frequency * (tf * 2.5) / denominator
            lexical_scores.append(score)
        query_weight_total = sum(query_weights.values()) or 1.0
        scored: list[Passage] = []
        for index, row in enumerate(rows):
            # Question lists repeat query phrases but provide no answers.
            if re.match(r"^\s*常见问法\s*[:：]", row["text"]):
                continue
            lexical = lexical_scores[index] / query_weight_total
            if len(query.strip()) >= 2 and query.strip().lower() in row["text"].lower():
                lexical += 0.18
            dense = 0.0
            raw_embedding = row["embedding"]
            if dense_available and raw_embedding:
                vector = json.loads(raw_embedding)
                dense = _cosine(query_embedding or [], vector)
                dense = max(0.0, dense)
            score = (0.7 * min(lexical, 1.0) + 0.3 * dense) if dense_available else min(lexical, 1.0)
            if score > 0:
                scored.append(Passage(row["id"], row["document_id"], row["title"], row["source"], row["text"], score))
        scored.sort(key=lambda item: (-item.score, item.id))
        return scored[:limit]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)
