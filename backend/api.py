import asyncio
import json
import logging
import os
import re
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from agent import chat_with_agent, chat_with_agent_stream, storage
from auth import (
    authenticate_user,
    create_access_token,
    get_current_user,
    get_db,
    get_password_hash,
    require_admin,
    resolve_role,
)
from document_loader import DocumentLoader
from embedding import embedding_service
from milvus_client import MilvusManager
from milvus_writer import MilvusWriter
from models import User
from parent_chunk_store import ParentChunkStore
from upload_progress import upload_progress_bus
from schemas import (
    AuthResponse,
    ChatRequest,
    ChatResponse,
    CurrentUserResponse,
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
    LoginRequest,
    MessageInfo,
    RegisterRequest,
    SessionDeleteResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
UPLOAD_DIR = DATA_DIR / "documents"

logger = logging.getLogger(__name__)

loader = DocumentLoader()
parent_chunk_store = ParentChunkStore()
milvus_manager = MilvusManager()
milvus_writer = MilvusWriter(
    embedding_service=embedding_service, milvus_manager=milvus_manager
)

router = APIRouter()


def _remove_bm25_stats_for_filename(filename: str) -> None:
    """删除 Milvus 中该文件对应 chunk 前，先从持久化 BM25 统计中扣减。"""
    rows = milvus_manager.query_all(
        filter_expr=f'filename == "{filename}"',
        output_fields=["text"],
    )
    texts = [r.get("text") or "" for r in rows]
    embedding_service.increment_remove_documents(texts)


async def _publish_upload_event(upload_id: str | None, event: dict):
    if upload_id:
        await upload_progress_bus.publish(upload_id, event)


def _make_upload_progress_callback(
    upload_id: str | None, loop: asyncio.AbstractEventLoop
):
    if not upload_id:
        return None

    def _callback(event: dict):
        upload_progress_bus.publish_threadsafe(upload_id, event, loop)

    return _callback


@router.post("/auth/register", response_model=AuthResponse)
async def register(request: RegisterRequest, db: Session = Depends(get_db)):
    username = (request.username or "").strip()
    password = (request.password or "").strip()
    if not username or not password:
        raise HTTPException(status_code=400, detail="用户名和密码不能为空")

    exists = db.query(User).filter(User.username == username).first()
    if exists:
        raise HTTPException(status_code=409, detail="用户名已存在")

    role = resolve_role(request.role, request.admin_code)
    user = User(username=username, password_hash=get_password_hash(password), role=role)
    db.add(user)
    db.commit()

    token = create_access_token(username=username, role=role)
    return AuthResponse(access_token=token, username=username, role=role)


@router.post("/auth/login", response_model=AuthResponse)
async def login(request: LoginRequest, db: Session = Depends(get_db)):
    user = authenticate_user(db, request.username, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token = create_access_token(username=user.username, role=user.role)
    return AuthResponse(access_token=token, username=user.username, role=user.role)


@router.get("/auth/me", response_model=CurrentUserResponse)
async def me(current_user: User = Depends(get_current_user)):
    return CurrentUserResponse(username=current_user.username, role=current_user.role)


@router.get("/sessions/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(
    session_id: str, current_user: User = Depends(get_current_user)
):
    """获取指定会话的所有消息"""
    try:
        messages = [
            MessageInfo(
                type=msg["type"],
                content=msg["content"],
                timestamp=msg["timestamp"],
                rag_trace=msg.get("rag_trace"),
            )
            for msg in storage.get_session_messages(current_user.username, session_id)
        ]
        return SessionMessagesResponse(messages=messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(current_user: User = Depends(get_current_user)):
    """获取当前用户的所有会话列表"""
    try:
        sessions = [
            SessionInfo(**item)
            for item in storage.list_session_infos(current_user.username)
        ]
        sessions.sort(key=lambda x: x.updated_at, reverse=True)
        return SessionListResponse(sessions=sessions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(
    session_id: str, current_user: User = Depends(get_current_user)
):
    """删除当前用户的指定会话"""
    try:
        deleted = storage.delete_session(current_user.username, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionDeleteResponse(session_id=session_id, message="成功删除会话")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest, current_user: User = Depends(get_current_user)
):
    try:
        session_id = request.session_id or "default_session"
        resp = chat_with_agent(request.message, current_user.username, session_id)
        if isinstance(resp, dict):
            return ChatResponse(**resp)
        return ChatResponse(response=resp)
    except Exception as e:
        message = str(e)
        match = re.search(r"Error code:\s*(\d{3})", message)
        if match:
            code = int(match.group(1))
            if code == 429:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "上游模型服务触发限流/额度限制（429）。请检查账号额度/模型状态。\n"
                        f"原始错误：{message}"
                    ),
                )
            if code in (401, 403):
                raise HTTPException(status_code=code, detail=message)
            raise HTTPException(status_code=code, detail=message)
        raise HTTPException(status_code=500, detail=message)


@router.post("/chat/stream")
async def chat_stream_endpoint(
    request: ChatRequest, current_user: User = Depends(get_current_user)
):
    """跟 Agent 对话 (流式)"""

    async def event_generator():
        try:
            session_id = request.session_id or "default_session"
            async for chunk in chat_with_agent_stream(
                request.message, current_user.username, session_id
            ):
                yield chunk
        except Exception as e:
            error_data = {"type": "error", "content": str(e)}
            yield f"data: {json.dumps(error_data)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(_: User = Depends(require_admin)):
    """获取已上传的文档列表（管理员）"""
    try:
        milvus_manager.init_collection()
        if not milvus_manager.has_collection():
            return DocumentListResponse(documents=[])

        results = milvus_manager.query(
            output_fields=["filename", "file_type"],
            limit=10000,
        )

        file_stats = {}
        for item in results:
            filename = item.get("filename", "")
            file_type = item.get("file_type", "")
            if filename not in file_stats:
                file_stats[filename] = {
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_count": 0,
                }
            file_stats[filename]["chunk_count"] += 1

        documents = [DocumentInfo(**stats) for stats in file_stats.values()]
        return DocumentListResponse(documents=documents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {str(e)}")


@router.get("/documents/upload/progress/{upload_id}")
async def stream_upload_progress(upload_id: str, _: User = Depends(require_admin)):
    async def event_generator():
        queue = await upload_progress_bus.register(upload_id)
        try:
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in {"completed", "error"}:
                    yield "data: [DONE]\n\n"
                    break
        finally:
            upload_progress_bus.unregister(upload_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    upload_id: str | None = Query(default=None),
    _: User = Depends(require_admin),
):
    """上传文档并进行 embedding（管理员）"""
    try:
        loop = asyncio.get_running_loop()
        progress_callback = _make_upload_progress_callback(upload_id, loop)
        filename = file.filename or ""
        file_lower = filename.lower()
        if not filename:
            raise HTTPException(status_code=400, detail="文件名不能为空")
        if not (
            file_lower.endswith(".pdf")
            or file_lower.endswith((".docx", ".doc"))
            or file_lower.endswith((".xlsx", ".xls"))
        ):
            raise HTTPException(
                status_code=400, detail="仅支持 PDF、Word 和 Excel 文档"
            )

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        logger.info("[Upload] start filename=%s upload_id=%s", filename, upload_id)
        await _publish_upload_event(
            upload_id,
            {
                "type": "progress",
                "stage": "prepare",
                "label": "准备上传",
                "detail": filename,
            },
        )

        delete_expr = f'filename == "{filename}"'
        await _publish_upload_event(
            upload_id,
            {"type": "progress", "stage": "cleanup", "label": "清理同名旧数据"},
        )
        try:
            _remove_bm25_stats_for_filename(filename)
        except Exception:
            pass
        try:
            milvus_manager.delete(delete_expr)
        except Exception:
            pass
        try:
            parent_chunk_store.delete_by_filename(filename)
        except Exception:
            pass

        file_path = UPLOAD_DIR / filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        logger.info("[Upload] file saved filename=%s size=%d", filename, len(content))
        await _publish_upload_event(
            upload_id,
            {
                "type": "progress",
                "stage": "saved",
                "label": "文件已保存",
                "detail": f"大小 {len(content)} 字节",
            },
        )

        try:
            await _publish_upload_event(
                upload_id,
                {"type": "progress", "stage": "split", "label": "正在解析并切块"},
            )
            new_docs = await asyncio.to_thread(
                loader.load_document, str(file_path), filename
            )
        except Exception as doc_err:
            raise HTTPException(status_code=500, detail=f"文档处理失败: {doc_err}")

        if not new_docs:
            raise HTTPException(status_code=500, detail="文档处理失败，未能提取内容")

        parent_docs = [
            doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)
        ]
        leaf_docs = [
            doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 3
        ]
        if not leaf_docs:
            raise HTTPException(
                status_code=500, detail="文档处理失败，未生成可检索叶子分块"
            )

        l1_count = sum(
            1 for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 1
        )
        l2_count = sum(
            1 for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 2
        )
        logger.info(
            "[Upload] split done filename=%s total=%d l1=%d l2=%d l3=%d",
            filename,
            len(new_docs),
            l1_count,
            l2_count,
            len(leaf_docs),
        )
        await _publish_upload_event(
            upload_id,
            {
                "type": "progress",
                "stage": "split_done",
                "label": "切块完成",
                "detail": f"L1 {l1_count} / L2 {l2_count} / L3 {len(leaf_docs)}",
            },
        )

        await _publish_upload_event(
            upload_id,
            {
                "type": "progress",
                "stage": "parent_chunks",
                "label": "正在保存父级分块",
                "detail": f"{len(parent_docs)} 个父级分块",
            },
        )
        await asyncio.to_thread(parent_chunk_store.upsert_documents, parent_docs)
        logger.info(
            "[Upload] parent chunks saved filename=%s count=%d",
            filename,
            len(parent_docs),
        )

        await _publish_upload_event(
            upload_id,
            {
                "type": "progress",
                "stage": "vectorize",
                "label": "开始向量化叶子分块",
                "detail": f"{len(leaf_docs)} 个叶子分块",
            },
        )
        await asyncio.to_thread(
            milvus_writer.write_documents,
            leaf_docs,
            10,
            progress_callback,
        )
        logger.info(
            "[Upload] vectorization done filename=%s leaf_chunks=%d",
            filename,
            len(leaf_docs),
        )

        message = (
            f"成功上传并处理 {filename}，叶子分块 {len(leaf_docs)} 个，"
            f"父级分块 {len(parent_docs)} 个（存入 PostgreSQL）"
        )
        await _publish_upload_event(
            upload_id,
            {
                "type": "completed",
                "stage": "done",
                "label": "上传完成",
                "detail": message,
            },
        )

        return DocumentUploadResponse(
            filename=filename,
            chunks_processed=len(leaf_docs),
            message=message,
        )
    except HTTPException as e:
        if upload_id:
            await _publish_upload_event(
                upload_id,
                {
                    "type": "error",
                    "stage": "failed",
                    "label": "上传失败",
                    "detail": str(e.detail),
                },
            )
        raise
    except Exception as e:
        logger.exception(
            "[Upload] failed filename=%s upload_id=%s", file.filename or "", upload_id
        )
        await _publish_upload_event(
            upload_id,
            {"type": "error", "stage": "failed", "label": "上传失败", "detail": str(e)},
        )
        raise HTTPException(status_code=500, detail=f"文档上传失败: {str(e)}")


@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(filename: str, _: User = Depends(require_admin)):
    """删除文档在 Milvus 中的向量（保留本地文件，管理员）"""
    try:
        milvus_manager.init_collection()

        delete_expr = f'filename == "{filename}"'
        _remove_bm25_stats_for_filename(filename)
        result = milvus_manager.delete(delete_expr)
        parent_chunk_store.delete_by_filename(filename)

        return DocumentDeleteResponse(
            filename=filename,
            chunks_deleted=result.get("delete_count", 0)
            if isinstance(result, dict)
            else 0,
            message=f"成功删除文档 {filename} 的向量数据（本地文件已保留）",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {str(e)}")
