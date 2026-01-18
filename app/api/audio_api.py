from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import List, Optional, Any, Iterable

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage

from app.api.auth_api import UserInDB, get_current_user
from app.audio.clip import clip_audio_to_mp3
from app.config import settings
from app.db import audio_db, audio_job_db
from app.deps import get_audio_vs, get_llm
from app.model.audio_model import (
    AudioIngestAsyncResp,
    AudioJobResp,
    AudioDocDetail,
    AudioSearchResp,
    AudioSearchHit,
    AudioAskResp,
    AudioCitation,
    AudioAskReq,
)
from app.chroma.chroma_audio_admin import delete_by_audio_id
from app.rag.es_audio_admin import reset_audio_index
from app.rag.audio_hybrid import hybrid_search
from app.rbac.rbac_check_permission import check_permission
from app.security.kb_visibility import allowed_kb_visibilities
from app.tasks.audio_tasks import audio_ingest_task, audio_reindex_task

router = APIRouter(prefix="/audio", tags=["audio"])

AUDIO_DIR = Path(getattr(settings, "audio_dir", "data/audio"))
CLIP_DIR = Path(getattr(settings, "audio_clip_dir", "data/audio_clips"))
WAV_DIR = Path(getattr(settings, "audio_wav_dir", "data/audio_wav"))


# ==========================================
# 1. 辅助函数 & LangChain 适配 (来自 Code 2)
# ==========================================

def _normalize_visibility(v: str) -> str:
    v = (v or "").strip().lower()
    return v if v in ("public", "internal") else "public"


def _get_allowed_and_check(user: UserInDB, doc_visibility: Optional[str] = None) -> List[str]:
    """计算用户允许访问的可见性范围，并在指定了文档可见性时进行校验"""
    perms = getattr(user, "permissions", None)
    allowed = allowed_kb_visibilities(perms)
    if "public" not in allowed:
        allowed = ["public"] + [x for x in allowed if x != "public"]

    if doc_visibility:
        vis = (doc_visibility or "").strip().lower()
        if vis not in set(allowed):
            raise HTTPException(status_code=403, detail="no permission to access this audio")

    return allowed

def _get_allowed_set(user: UserInDB) -> set[str]:
    return set(_get_allowed_and_check(user))


def _absolute_base(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def _clip_url(base: str, audio_id: str, start_ms: int, end_ms: int) -> str:
    return f"{base}/audio/docs/{audio_id}/clip?start_ms={start_ms}&end_ms={end_ms}"


def _build_langchain_messages(messages: list[dict[str, str]]):
    """将字典消息转换为 LangChain 消息对象"""
    msg_objs = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if role == "system":
            msg_objs.append(SystemMessage(content=content))
        else:
            msg_objs.append(HumanMessage(content=content))
    return msg_objs


def _openai_chat_complete(*, messages: list[dict[str, str]]) -> str:
    """使用 LangChain 进行非流式调用"""
    llm = get_llm()
    try:
        result = llm.invoke(_build_langchain_messages(messages))
        return (result.content or "").strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM 调用出错: {e}")


def _openai_stream(*, messages: list[dict[str, str]]) -> Iterable[str]:
    """使用 LangChain 进行流式调用"""
    llm = get_llm()
    try:
        for chunk in llm.stream(_build_langchain_messages(messages)):
            if chunk.content:
                yield chunk.content
    except Exception as e:
        # 流式过程中如果报错，通常只能断开或者 yield 一个错误信息
        yield f"[ERROR: {str(e)}]"


def _build_rag_messages(question: str, citations: list[AudioCitation], system_prompt: Optional[str]) -> list[
    dict[str, str]]:
    sys = (system_prompt or "").strip() or (
        "你是企业知识库助手，回答必须基于给定的【音频片段】内容。"
        "如果片段不足以回答，就明确说“不确定/片段中没有”。"
        "回答要简洁，并在结尾给出引用列表（用 [1][2]... 标注）。"
    )

    ctx_lines = [
        f"[{i}] audio_id={c.audio_id} segment_id={c.segment_id} "
        f"start_ms={c.start_ms} end_ms={c.end_ms}\n片段文本：{c.text}"
        for i, c in enumerate(citations, start=1)
    ]
    ctx = "\n\n".join(ctx_lines) if ctx_lines else "（无片段）"

    user = (
        f"问题：{question}\n\n"
        f"【音频片段】\n{ctx}\n\n"
        "要求：\n1) 只用片段信息回答。\n"
        "2) 如果引用了某个片段，请用 [序号] 标注。\n"
        "3) 不要编造片段里没有的信息。"
    )

    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def _search_audio_segments(vs, query: str, allowed_vis: list[str], k: int, audio_id: Optional[str] = None):
    """封装向量搜索逻辑"""
    where = {"visibility": {"$in": allowed_vis}}
    if audio_id:
        where = {"$and": [{"visibility": {"$in": allowed_vis}}, {"audio_id": audio_id}]}

    # 获取更多候选再做去重
    fetch_k = min(max(k * 5, k), 50)

    # 兼容不同的 Chroma 版本调用方式
    try:
        return vs.similarity_search_with_score(query, k=fetch_k, filter=where)
    except TypeError:
        return vs.similarity_search_with_score(query, k=fetch_k, where=where)


def _build_audio_hits(docs_scores, allowed_vis_set: set[str], base: str, mode: str = "hit"):
    """
    将向量搜索结果转换为业务对象 (Hit 或 Citation)
    mode="hit": 返回 AudioSearchHit (用于 /query)
    mode="citation": 返回 AudioCitation (用于 /ask)
    """
    results = []
    seen = set()

    for doc, score in docs_scores:
        md = doc.metadata or {}
        audio_id = str(md.get("audio_id") or "").strip()
        segment_id = str(md.get("segment_id") or "").strip()

        if not (audio_id and segment_id):
            continue

        try:
            start_ms, end_ms = int(md.get("start_ms", 0)), int(md.get("end_ms", 0))
        except Exception:
            continue

        if start_ms < 0 or end_ms <= start_ms:
            continue

        # 去重
        key = (audio_id, segment_id, start_ms, end_ms)
        if key in seen:
            continue
        seen.add(key)

        # 二次检查 DB 存在性与权限
        db_doc = audio_db.get_audio_document(audio_id)
        if not db_doc:
            continue
        if (db_doc.get("visibility") or "").strip().lower() not in allowed_vis_set:
            continue

        text = (doc.page_content or "").strip()
        clip_url = _clip_url(base, audio_id, start_ms, end_ms)
        score_val = float(score) if score is not None else None

        if mode == "hit":
            results.append(AudioSearchHit(
                audio_id=audio_id, segment_id=segment_id,
                start_ms=start_ms, end_ms=end_ms, text=text,
                score=score_val, clip_url=clip_url
            ))
        else:
            results.append(AudioCitation(
                audio_id=audio_id, segment_id=segment_id,
                start_ms=start_ms, end_ms=end_ms, text=text,
                clip_url=clip_url, score=score_val
            ))

    return results

def _compute_allowed_visibilities(user) -> list[str]:
    perms = set(getattr(user, "permissions", []) or [])
    allowed = ["public"]
    if "kb.view_internal" in perms or "kb.manage_docs" in perms:
        allowed.append("internal")
    return allowed


# ==========================================
# 2. 核心接口
# ==========================================

@router.post("/ingest", response_model=AudioIngestAsyncResp)
async def ingest_audio(
        file: UploadFile = File(...),
        visibility: str = Form("public"),
        audio_id: Optional[str] = Form(None),
        language: Optional[str] = Form(None),
        overwrite: bool = Form(False),
        delete_old_file: bool = Form(False),
        current_user: UserInDB = Depends(get_current_user),
):
    # 使用新的语义化权限检查
    check_permission(current_user,"kb.manage_docs")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Empty filename")

    visibility = _normalize_visibility(visibility)
    audio_id = (audio_id or f"aud-{uuid.uuid4().hex[:12]}").strip()
    job_id = f"job-{uuid.uuid4().hex[:12]}"

    if audio_db.is_audio_running(audio_id):
        raise HTTPException(status_code=409, detail="audio is running, try later")

    existed = audio_db.get_audio_document(audio_id)
    if existed and not overwrite:
        raise HTTPException(status_code=409, detail="audio_id already exists; set overwrite=true")

    old_stored_path = existed["stored_path"] if existed else None
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    suffix = Path(file.filename).suffix or ".bin"
    raw_path = AUDIO_DIR / f"{int(time.time())}_{uuid.uuid4().hex}{suffix}"
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file")
    raw_path.write_bytes(raw_bytes)

    audio_db.upsert_audio_document(
        audio_id=audio_id,
        original_filename=file.filename,
        stored_path=str(raw_path),
        duration_ms=0,
        language=language,
        visibility=visibility,
        status="queued",
        uploader_user_id=int(getattr(current_user, "id", 0) or 0) or None,
        uploader_username=getattr(current_user, "username", None),
        segment_count=0,
    )

    audio_job_db.create_job(
        job_id,
        audio_id,
        overwrite=bool(overwrite),
        delete_old_file=bool(delete_old_file),
        old_stored_path=old_stored_path if overwrite else None,
    )

    async_result = audio_ingest_task.apply_async(
        args=[job_id, audio_id],
        queue=getattr(settings, "celery_audio_queue", "audio"),
    )
    audio_job_db.bind_task(job_id, async_result.id)

    return AudioIngestAsyncResp(
        job_id=job_id,
        audio_id=audio_id,
        stored_as=str(raw_path),
        visibility=visibility,
        celery_task_id=async_result.id,
        status_url=f"/audio/jobs/{job_id}",
    )

@router.post("/admin/reset_es_audio_index")
def admin_reset_es_audio_index(current_user: UserInDB = Depends(get_current_user)):
    # 这里沿用你已有的 kb.manage_docs 管理权限逻辑
    perms = set(getattr(current_user, "permissions", []) or [])
    if not getattr(current_user, "is_super_admin", False) and "kb.manage_docs" not in perms:
        raise HTTPException(status_code=403, detail="Missing permission: kb.manage_docs")

    reset_audio_index()
    return {"ok": True, "index": settings.es_audio_index}


@router.get("/jobs/{job_id}", response_model=AudioJobResp)
def get_audio_job(job_id: str, current_user: UserInDB = Depends(get_current_user)):
    check_permission(current_user,"kb.manage_docs")
    row = audio_job_db.get_job(job_id)
    if not row:
        raise HTTPException(status_code=404, detail="job not found")
    return row


@router.post("/jobs/{job_id}/cancel")
def cancel_audio_job(job_id: str, current_user: UserInDB = Depends(get_current_user)):
    check_permission(current_user,"kb.manage_docs")
    ok = audio_job_db.request_cancel(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="job not found")
    return {"job_id": job_id, "cancel_requested": True}


@router.get("/docs/{audio_id}", response_model=AudioDocDetail)
def get_audio_doc(audio_id: str, current_user: UserInDB = Depends(get_current_user)):
    check_permission(current_user,"kb.manage_docs")
    row = audio_db.get_audio_document(audio_id)
    if not row:
        raise HTTPException(status_code=404, detail="audio not found")
    return row


@router.get("/query", response_model=AudioSearchResp)
def query_audio(
        request: Request,
        q: str = Query(..., min_length=1),
        k: int = Query(6, ge=1, le=20),
        current_user: UserInDB = Depends(get_current_user),
) -> AudioSearchResp:
    allowed_vis = _get_allowed_and_check(current_user)
    allowed_vis_set = set(allowed_vis)
    vs = get_audio_vs()
    base = _absolute_base(request)

    # 使用封装的搜索逻辑
    docs_scores = _search_audio_segments(vs, q, allowed_vis, k)
    hits = _build_audio_hits(docs_scores, allowed_vis_set, base, mode="hit")

    return AudioSearchResp(q=q, k=k, allowed_visibilities=allowed_vis, hits=hits)


@router.get("/search", response_model=AudioSearchResp)
def search_audio(
        request: Request,
        q: str = Query(..., min_length=1),
        k: int = Query(6, ge=1, le=20),
        current_user: UserInDB = Depends(get_current_user),
):
    """兼容旧接口名称"""
    return query_audio(request=request, q=q, k=k, current_user=current_user)


# ==========================================
# 3. 问答接口 (Ask / Stream)
# ==========================================

@router.post("/ask", response_model=AudioAskResp)
def ask_audio(
        req: AudioAskReq,
        request: Request,
        current_user: UserInDB = Depends(get_current_user)
) -> AudioAskResp:
    """
    非流式问答接口 (从 Code 1 恢复，但升级为 LangChain 调用)
    """
    question = (req.question or "").strip()
    k = max(1, min(int(req.k or 6), 20))

    allowed_vis = _get_allowed_and_check(current_user)
    allowed_vis_set = set(allowed_vis)
    vs = get_audio_vs()
    base = _absolute_base(request)

    # 1. 搜索
    docs_scores = _search_audio_segments(vs, question, allowed_vis, k, req.audio_id)
    # 2. 转换
    citations = _build_audio_hits(docs_scores, allowed_vis_set, base, mode="citation")

    if not citations:
        return AudioAskResp(question=question, answer="没有检索到相关音频片段。", citations=[])

    # 3. 调用 LLM (LangChain)
    messages = _build_rag_messages(question, citations, req.system_prompt)
    answer = _openai_chat_complete(messages=messages)

    return AudioAskResp(question=question, answer=answer, citations=citations)


@router.post("/ask/stream")
def ask_audio_stream(
        req: AudioAskReq,
        request: Request,
        current_user: UserInDB = Depends(get_current_user)
):
    """
    流式问答接口 (SSE)
    使用 Pydantic 模型接收参数，使用 LangChain 生成流
    """
    question = (req.question or "").strip()
    k = max(1, min(int(req.k or 6), 20))

    if not question:
        raise HTTPException(status_code=400, detail="question is empty")

    allowed_vis = _get_allowed_and_check(current_user)
    allowed_vis_set = set(allowed_vis)
    vs = get_audio_vs()
    base = _absolute_base(request)

    # 1. 搜索
    docs_scores = _search_audio_segments(vs, question, allowed_vis, k, req.audio_id)
    # 2. 转换
    citations = _build_audio_hits(docs_scores, allowed_vis_set, base, mode="citation")

    # 3. 构造 Prompt
    messages = _build_rag_messages(question, citations, req.system_prompt)

    # 4. SSE 生成器
    def event_stream():
        # 先发送元数据
        meta_data = {
            "question": question,
            "allowed_visibilities": allowed_vis,
            "citations": [c.model_dump() for c in citations]
        }
        yield f"event: meta\ndata: {json.dumps(meta_data, ensure_ascii=False)}\n\n"

        if not citations:
            yield "event: token\ndata: {\"text\": \"没有检索到相关音频片段。\"}\n\n"
            yield "event: done\ndata: {\"ok\": true}\n\n"
            return

        # 流式输出 Token
        for chunk in _openai_stream(messages=messages):
            # 包装成 JSON 格式以便前端解析
            payload = json.dumps({"text": chunk}, ensure_ascii=False)
            yield f"event: token\ndata: {payload}\n\n"

        yield "event: done\ndata: {\"ok\": true}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ==========================================
# 4. 其他管理功能 (从 Code 1 恢复)
# ==========================================

@router.get("/docs/{audio_id}/clip")
def get_audio_clip(
        audio_id: str,
        background_tasks: BackgroundTasks,
        start_ms: Optional[int] = Query(default=None, ge=0),
        end_ms: Optional[int] = Query(default=None, ge=0),
        segment_id: Optional[str] = Query(default=None),
        current_user: UserInDB = Depends(get_current_user),
):
    doc = audio_db.get_audio_document(audio_id)
    if not doc:
        raise HTTPException(status_code=404, detail="audio not found")

    _get_allowed_and_check(current_user, doc.get("visibility") or "")

    if segment_id:
        if ":" not in segment_id:
            raise HTTPException(status_code=400, detail="invalid segment_id format")
        seg_audio_id, seg_idx_str = segment_id.split(":", 1)
        if seg_audio_id != audio_id:
            raise HTTPException(status_code=400, detail="segment_id does not match audio_id")
        try:
            seg_idx = int(seg_idx_str)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid segment_idx in segment_id")

        seg = audio_db.get_audio_segment(audio_id, seg_idx)
        if not seg:
            raise HTTPException(status_code=404, detail="segment not found")

        start_ms = int(seg["start_ms"])
        end_ms = int(seg["end_ms"])
    else:
        if start_ms is None or end_ms is None:
            raise HTTPException(status_code=400, detail="start_ms and end_ms are required")

    if end_ms <= start_ms:
        raise HTTPException(status_code=400, detail="end_ms must be greater than start_ms")

    max_clip_ms = 5 * 60 * 1000
    if (end_ms - start_ms) > max_clip_ms:
        raise HTTPException(status_code=400, detail="clip too long")

    src_path = Path(doc["stored_path"])
    if not src_path.exists():
        raise HTTPException(status_code=404, detail="stored audio file missing")

    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    clip_name = f"{audio_id}_{start_ms}_{end_ms}_{uuid.uuid4().hex[:8]}.mp3"
    clip_path = CLIP_DIR / clip_name

    try:
        clip_audio_to_mp3(src_path=src_path, dst_path=clip_path, start_ms=int(start_ms), end_ms=int(end_ms))
    except Exception:
        raise HTTPException(status_code=500, detail="failed to generate clip")

    background_tasks.add_task(lambda p=str(clip_path): Path(p).unlink(missing_ok=True))

    return FileResponse(path=str(clip_path), media_type="audio/mpeg", filename=clip_name)


@router.get("/docs/{audio_id}/segments")
def list_audio_segments_api(audio_id: str, current_user: UserInDB = Depends(get_current_user)):
    doc = audio_db.get_audio_document(audio_id)
    if not doc:
        raise HTTPException(status_code=404, detail="audio not found")

    _get_allowed_and_check(current_user, doc.get("visibility") or "")
    segs = audio_db.list_audio_segments(audio_id)
    return {
        "audio_id": audio_id,
        "visibility": (doc.get("visibility") or "public"),
        "segment_count": len(segs),
        "segments": segs,
    }


@router.get("/docs/{audio_id}/transcript")
def get_audio_transcript_api(audio_id: str, current_user: UserInDB = Depends(get_current_user)):
    doc = audio_db.get_audio_document(audio_id)
    if not doc:
        raise HTTPException(status_code=404, detail="audio not found")

    _get_allowed_and_check(current_user, doc.get("visibility") or "")
    out = audio_db.get_audio_transcript(audio_id)
    out["visibility"] = (doc.get("visibility") or "public")
    return out


@router.delete("/docs/{audio_id}")
def delete_audio_doc_api(audio_id: str, current_user: UserInDB = Depends(get_current_user)):
    check_permission(current_user,"kb.manage_docs")

    doc = audio_db.get_audio_document(audio_id)
    if not doc:
        raise HTTPException(status_code=404, detail="audio not found")

    # 1) delete vectors
    vec_deleted = 0
    try:
        vec_deleted = int(delete_by_audio_id(audio_id) or 0)
    except Exception:
        vec_deleted = 0

    # 2) delete db rows
    db_deleted = audio_db.delete_audio_document_cascade(audio_id)

    # 3) delete files
    files_deleted: list[str] = []
    errors: list[str] = []

    # raw audio
    try:
        p = Path(doc.get("stored_path") or "")
        if p.exists() and p.is_file():
            p.unlink()
            files_deleted.append(str(p))
    except Exception as e:
        errors.append(f"delete raw failed: {e}")

    # wav
    try:
        wav = WAV_DIR / f"{audio_id}.wav"
        if wav.exists() and wav.is_file():
            wav.unlink()
            files_deleted.append(str(wav))
    except Exception as e:
        errors.append(f"delete wav failed: {e}")

    # clips
    try:
        if CLIP_DIR.exists():
            for fp in CLIP_DIR.glob(f"{audio_id}_*.mp3"):
                try:
                    fp.unlink()
                    files_deleted.append(str(fp))
                except Exception:
                    pass
    except Exception as e:
        errors.append(f"delete clips failed: {e}")

    return {
        "audio_id": audio_id,
        "vectors_deleted": vec_deleted,
        "db_deleted": db_deleted,
        "files_deleted": files_deleted,
        "errors": errors,
    }


@router.post("/docs/{audio_id}/reindex")
def reindex_audio_doc_api(audio_id: str, current_user: UserInDB = Depends(get_current_user)):
    check_permission(current_user,"kb.manage_docs")

    if audio_db.is_audio_running(audio_id):
        raise HTTPException(status_code=409, detail="audio is running, try later")

    doc = audio_db.get_audio_document(audio_id)
    if not doc:
        raise HTTPException(status_code=404, detail="audio not found")

    job_id = f"job-{uuid.uuid4().hex[:12]}"
    audio_job_db.create_job(job_id, audio_id, overwrite=False, delete_old_file=False, old_stored_path=None)

    async_result = audio_reindex_task.apply_async(
        args=[job_id, audio_id],
        queue=getattr(settings, "celery_audio_queue", "audio"),
    )
    audio_job_db.bind_task(job_id, async_result.id)

    return {
        "job_id": job_id,
        "audio_id": audio_id,
        "celery_task_id": async_result.id,
        "status_url": f"/audio/jobs/{job_id}",
    }