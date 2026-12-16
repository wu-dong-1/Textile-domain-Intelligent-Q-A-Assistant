from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from datetime import datetime
from threading import Event, Lock
import io
import json
from urllib.parse import quote
from pathlib import Path as FilePath
from docx import Document as WordDocument
from openpyxl import load_workbook
from pypdf import PdfReader

from .engine import AnswerEngine
from .knowledge import KnowledgeStore
from .model_clients import ModelRequestError, OpenAICompatibleClient
from .settings import Settings


settings = Settings.from_environment()
store = KnowledgeStore(settings.database_path)
model = OpenAICompatibleClient(settings)
engine = AnswerEngine(store=store, settings=settings, model=model)
app = FastAPI(title="纺织领域个性化问答系统", version="0.1.0")
conversation_retention_days = int(store.get_setting("conversation_retention_days", str(settings.conversation_retention_days)))
chat_cancellations: dict[str, Event] = {}
chat_cancellations_lock = Lock()


class DocumentInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    source: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=200_000)


class QuestionInput(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=80)
    request_id: str | None = Field(default=None, min_length=1, max_length=80)


class ConversationInput(BaseModel):
    title: str = Field(default="新会话", min_length=1, max_length=120)


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    pinned: bool | None = None


class FeedbackInput(BaseModel):
    feedback: str = Field(pattern="^(helpful|unhelpful|)$")


class RetentionInput(BaseModel):
    days: int = Field(ge=0, le=3650)


def extract_uploaded_text(filename: str, data: bytes) -> str:
    suffix = FilePath(filename or "").suffix.lower()
    if suffix in {".txt", ".md", ".csv"}:
        return data.decode("utf-8-sig")
    if suffix == ".pdf":
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages).strip()
    if suffix == ".docx":
        document = WordDocument(io.BytesIO(data))
        parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            parts.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
        return "\n".join(parts)
    if suffix in {".xlsx", ".xlsm"}:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        parts = []
        for sheet in workbook.worksheets:
            parts.append(f"工作表：{sheet.title}")
            parts.extend(" | ".join(str(value) for value in row if value is not None) for row in sheet.iter_rows(values_only=True) if any(value is not None for value in row))
        workbook.close()
        return "\n".join(parts)
    raise ValueError("支持 TXT、Markdown、CSV、PDF、Word（DOCX）和 Excel（XLSX）")


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_configured": settings.can_generate,
        "embedding_configured": settings.can_embed,
        "chat_model": settings.chat_model if settings.can_generate else None,
    }


@app.get("/api/knowledge")
def knowledge():
    documents = engine.store.list_documents()
    return {
        "document_count": len(documents),
        "passage_count": sum(int(document["passage_count"]) for document in documents),
        "documents": documents,
    }


@app.get("/api/conversations")
def list_conversations(search: str = ""):
    engine.store.cleanup_conversations(conversation_retention_days)
    conversations = engine.store.list_conversations(search[:120])
    return {"conversations": conversations, "retention_days": conversation_retention_days}


@app.put("/api/settings/retention")
def set_retention(retention: RetentionInput):
    global conversation_retention_days
    conversation_retention_days = retention.days
    engine.store.set_setting("conversation_retention_days", str(retention.days))
    return {"conversation_retention_days": conversation_retention_days}


@app.post("/api/conversations", status_code=201)
def create_conversation(conversation: ConversationInput):
    return engine.store.create_conversation(conversation.title)


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    conversation = engine.store.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="没有找到这个会话")
    return conversation


@app.patch("/api/conversations/{conversation_id}")
def update_conversation(conversation_id: str, update: ConversationUpdate):
    try:
        updated = engine.store.update_conversation(conversation_id, update.title, update.pinned)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if not updated:
        raise HTTPException(status_code=404, detail="没有找到这个会话")
    return engine.store.get_conversation(conversation_id)


@app.delete("/api/conversations/{conversation_id}/messages", status_code=204)
def clear_conversation(conversation_id: str):
    if not engine.store.clear_conversation_messages(conversation_id):
        raise HTTPException(status_code=404, detail="没有找到这个会话")
    return None


@app.post("/api/messages/{message_id}/feedback")
def message_feedback(message_id: int, feedback: FeedbackInput):
    if not engine.store.set_message_feedback(message_id, feedback.feedback):
        raise HTTPException(status_code=404, detail="没有找到这条回答")
    return {"message_id": message_id, "feedback": feedback.feedback}


@app.get("/api/conversations/{conversation_id}/export")
def export_conversation(conversation_id: str):
    conversation = engine.store.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="没有找到这个会话")
    lines = [f"# {conversation['title']}", ""]
    for message in conversation["messages"]:
        label = "你" if message["role"] == "user" else "经纬助手"
        lines.extend([f"## {label}", "", message["content"], ""])
        for source in message["sources"]:
            lines.append(f"来源：{source['title']}（{source['source']}）")
    filename = f"conversation-{conversation_id[:8]}.md"
    return Response("\n".join(lines), media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename=\"{filename}\"; filename*=UTF-8''{quote('会话-' + conversation_id[:8] + '.md')}"})


@app.delete("/api/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str):
    if not engine.store.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="没有找到这个会话")
    return None


@app.get("/api/backup")
def download_backup():
    payload = json.dumps(engine.store.export_backup(), ensure_ascii=False, indent=2)
    filename = f"textile-qa-backup-{datetime.now():%Y%m%d-%H%M%S}.json"
    return Response(payload, media_type="application/json; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.post("/api/backup/restore")
async def restore_backup(file: UploadFile = File(...)):
    global conversation_retention_days
    try:
        raw = await file.read(20_000_001)
        if len(raw) > 20_000_000:
            raise ValueError("备份文件超过 20 MB 限制")
        payload = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("备份文件格式无效")
        engine.store.restore_backup(payload)
        conversation_retention_days = int(engine.store.get_setting("conversation_retention_days", str(settings.conversation_retention_days)))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError, TypeError) as error:
        raise HTTPException(status_code=422, detail=f"恢复失败，备份未应用：{error}") from error
    return {"restored": True}


@app.post("/api/documents/preview")
async def preview_document(file: UploadFile = File(...)):
    try:
        raw = await file.read(20_000_001)
        if len(raw) > 20_000_000:
            raise ValueError("文件超过 20 MB 限制")
        content = extract_uploaded_text(file.filename or "", raw)
        if len(content) > 200_000:
            raise ValueError("解析后的资料超过 20 万字符")
        if not content.strip():
            raise ValueError("没有从文件中提取到文字，请确认文件内容可复制")
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"资料解析失败：{error}") from error
    return {"filename": file.filename, "content": content, "characters": len(content)}


@app.post("/api/documents")
def add_document(document: DocumentInput):
    try:
        count = engine.ingest(document.title, document.source, document.text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"title": document.title, "source": document.source, "passages_added": count}


@app.patch("/api/documents/{document_id}")
def update_document(document_id: int, document: DocumentInput):
    try:
        if engine.store.get_document(document_id) is None:
            raise HTTPException(status_code=404, detail="没有找到这份资料")
        from .knowledge import split_text
        chunks = split_text(document.text)
        embeddings = None
        if settings.can_embed and engine.model:
            try:
                embeddings = engine.model.embed(chunks)
            except ModelRequestError:
                embeddings = None
        count = engine.store.update_document(document_id, document.title, document.source, document.text, embeddings)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="没有找到这份资料") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"id": document_id, "title": document.title, "passages_added": count}


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: int):
    if not engine.store.delete_document(document_id):
        raise HTTPException(status_code=404, detail="没有找到这份资料")
    return None


@app.get("/api/documents/{document_id}")
def get_document(document_id: int):
    document = engine.store.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="没有找到这份资料")
    return document


@app.post("/api/chat")
def ask(question: QuestionInput):
    cancellation = Event() if question.request_id else None
    if question.request_id and cancellation:
        with chat_cancellations_lock:
            chat_cancellations[question.request_id] = cancellation
    try:
        conversation_id = question.conversation_id
        if conversation_id is None:
            conversation_id = engine.store.create_conversation()["id"]
        conversation = engine.store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="没有找到这个会话")
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in conversation["messages"]
        ]
        result = engine.answer(question.question, history)
        if cancellation and cancellation.is_set():
            with chat_cancellations_lock:
                chat_cancellations.pop(question.request_id, None)
            raise HTTPException(status_code=409, detail="回答已停止")
    except ValueError as error:
        if question.request_id:
            with chat_cancellations_lock:
                chat_cancellations.pop(question.request_id, None)
        raise HTTPException(status_code=422, detail=str(error)) from error
    except HTTPException:
        if question.request_id:
            with chat_cancellations_lock:
                chat_cancellations.pop(question.request_id, None)
        raise
    except Exception:
        if question.request_id:
            with chat_cancellations_lock:
                chat_cancellations.pop(question.request_id, None)
        raise
    sources = [
        {
            "document_id": source.document_id,
            "title": source.title,
            "source": source.source,
            "text": source.text,
            "score": round(source.score, 4),
        }
        for source in result.sources
    ]
    engine.store.save_conversation_turn(
        conversation_id,
        question.question.strip(),
        result.answer,
        sources,
        result.generation_mode,
        result.retrieval_mode,
    )
    if question.request_id:
        with chat_cancellations_lock:
            chat_cancellations.pop(question.request_id, None)
    conversation = engine.store.get_conversation(conversation_id)
    message_id = conversation["messages"][-1]["id"]
    return {
        "conversation_id": conversation_id,
        "message_id": message_id,
        "answer": result.answer,
        "retrieval_mode": result.retrieval_mode,
        "generation_mode": result.generation_mode,
        "sources": sources,
    }


@app.post("/api/chat/{request_id}/cancel")
def cancel_chat(request_id: str):
    with chat_cancellations_lock:
        cancellation = chat_cancellations.get(request_id)
        if cancellation is None:
            return {"cancelled": False}
        cancellation.set()
    return {"cancelled": True}
