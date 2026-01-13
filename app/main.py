from app.api import kb_api
from app.api.kb_api import normalize_visibility
from app.db import kb_db
from app.deps import get_vs
from app.ingestion.loader import load_single_file,split_with_visibility,load_docs,split_docs
from app.config import settings
import time
import uuid#全局唯一标识符
from pathlib import Path
from typing import Optional
import chromadb
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel#--->把类变成jason

from app.model.auth_model import UserInDB
from app.chroma.chroma_kb_admin import delete_by_doc_id
from app.router_graph import router_graph
from app.db.redis_session import load_session, save_session
from app.api.auth_api import router as auth_router, get_current_user
from app.api.rbac_api import router as rbac_router
from app.rbac.rbac_check_permission import check_permission
from app.api.audio_api import router as audio_router

from app.api.audio_admin_api import router as audio_admin_router



app = FastAPI(title="Enterprise KB Assistant")
app.include_router(auth_router)
app.include_router(rbac_router)

app.include_router(kb_api.router)
app.include_router(audio_router)
app.include_router(audio_admin_router)




# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境建议改为具体域名，如 ["http://localhost:3000", "http://your-frontend.com"]
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有方法（GET, POST 等）
    allow_headers=["*"],  # 允许所有 headers
)
DATA_DOCS_DIR = Path("./data/docs")
DATA_DOCS_DIR.mkdir(parents=True, exist_ok=True)
SESSIONS: dict[str, dict] = {}

class ChatReq(BaseModel):
    text: str
    user_role: str = "public"
    requester: str = "anonymous"
    mode: Optional[str] = None
    session_id: Optional[str] = None

class ChatResp(BaseModel):
    answer: str
    session_id: Optional[str] = None
    active_route: Optional[str] = None

@app.post("/chat", response_model=ChatResp)
def chat(req: ChatReq):
    payload = req.model_dump()
    text = payload.get("text") or payload.get("question") or ""

    # 1) get or create session id
    sid = payload.get("session_id") or f"sid-{uuid.uuid4().hex[:10]}"
    payload["session_id"] = sid

    # 2) load previous state from redis and merge
    prev_state = load_session(sid)
    if prev_state:
        merged = {**prev_state, **payload}
        merged["text"] = text
        payload = merged

    # 3) run router graph
    out = router_graph.invoke(payload)

    # 4) save new state to redis
    new_state = {**payload, **out}
    save_session(sid, new_state)

    return {
        "answer": out.get("answer"),
        "session_id": sid,
        "active_route": new_state.get("active_route"),
    }




@app.post("/ingest")
async def ingest(    #假象多线程
    file: UploadFile = File(...),
    visibility: str = Form("public"),#从前端拿可见性
    doc_id: Optional[str] = Form(None),#从前端拿文件ID
# 添加这一行：要求有管理文档的权限
    overwrite: bool = Form(False),
    delete_old_file: bool = Form(False),
    current_user: UserInDB = Depends(get_current_user),
):
    """
    Upload a single document and upsert into Chroma.

    - Saves file to ./data/docs/
    - Loads & splits into chunks
    - Attaches visibility/doc_id metadata
    - Upserts into the configured Chroma collection
    """
    check_permission(current_user, "kb.manage_docs")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Empty filename")#无文件抛异常

    visibility = normalize_visibility(visibility or "public")#取可见性
    doc_id = (doc_id or f"doc-{uuid.uuid4().hex[:12]}").strip()

    existed = kb_db.get_kb_document(doc_id)
    if existed and not overwrite:
        raise HTTPException(status_code=409, detail=f"doc_id already exists: {doc_id}")

    old_path = existed["stored_path"] if existed else None
    # old_path里面放的是旧文档存放的路径

    # 1) 先把新文件保存下来
    suffix = Path(file.filename).suffix
    safe_name = f"{int(time.time())}_{uuid.uuid4().hex}{suffix}"
    save_path = DATA_DOCS_DIR / safe_name

    content = await file.read()  # 因为上传文件时间较长
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    save_path.write_bytes(content)  # 新文件没问题，做写出操作

    # 2) 先解析新文件、切分出 chunks（确保新文件 OK）
    docs = load_single_file(save_path)
    if not docs:
        raise HTTPException(status_code=400, detail=f"Unsupported or empty file type: {suffix}")

    extra_meta = {
        "original_filename": file.filename,
        "stored_path": str(save_path),
        "uploader_user_id": current_user.id,
        "uploader_username": current_user.username,
        "uploaded_at": int(time.time()),
    }
    chunks = split_with_visibility(docs, visibility=visibility, doc_id=doc_id, extra_meta=extra_meta)
    # 程序到此处的时候，新文件已经彻底被分割并放好元数据

    # 3) 如果overwrite：现在再删旧的chroma chunks（此时新 chunks 已经准备好）
    if existed and overwrite:  # 旧文件要被覆盖，新文件也没问题，要彻底替换
        delete_by_doc_id(doc_id)

    # 4) 写入向量库
    vs = get_vs()
    vs.add_documents(chunks)

    # 5) 更新注册表——此处的注册表只是一个叫法，实际上就是mysql，和windwos的注册表无关
    from app.chroma.chroma_kb_admin import count_by_doc_id
    chroma_cnt = count_by_doc_id(doc_id)

    kb_db.upsert_kb_document(
        doc_id=doc_id,
        original_filename=file.filename,
        stored_path=str(save_path),
        visibility=visibility,
        uploader_user_id=current_user.id,
        uploader_username=current_user.username,
        chunk_count=chroma_cnt,
    )

    # 6) overwrite 时可选删除旧文件（最后一步做）
    deleted_old_file = False
    if delete_old_file and old_path and old_path != str(save_path):
        try:
            p = Path(old_path)
            if p.exists() and p.is_file():  # p.is_file是担心对文件夹有影响
                p.unlink()  # unlink想像成为删除文件
                deleted_old_file = True
        except Exception:
            deleted_old_file = False

    return {
        "saved_as": str(save_path),
        "visibility": visibility,
        "doc_id": doc_id,
        "chunks": chroma_cnt,
        "overwrote": bool(existed and overwrite),
        "deleted_old_file": deleted_old_file,
    }





@app.post("/reindex")
def reindex(
    visibility_default: str = Form("public"),
# 重新索引也需要管理权限
    current_user: UserInDB = Depends(get_current_user),
):
    """
    Full rebuild of the collection from ./data/docs.

    WARNING: This deletes the current collection first.
    """
    check_permission(current_user, "kb.manage_docs")
    visibility_default = (visibility_default or "public").strip().lower()

    # 1) Delete & recreate collection via chromadb client
    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    try:
        client.delete_collection(settings.collection_name)
    except Exception:
        pass
    client.get_or_create_collection(settings.collection_name)

    # 2) Rebuild using LangChain wrapper
    vs = get_vs()#获得向量数据库
    raw_docs = load_docs(str(DATA_DOCS_DIR))
    if not raw_docs:
        return {"chunks": 0, "docs": 0, "message": "No documents found in data/docs"}

    chunks = split_docs(raw_docs)
    for c in chunks:
        c.metadata = dict(c.metadata or {})
        c.metadata.setdefault("visibility", visibility_default)

    vs.add_documents(chunks)
    try:
        vs.persist()
    except Exception:
        pass

    return {"docs": len(raw_docs), "chunks": len(chunks), "visibility_default": visibility_default}


@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}