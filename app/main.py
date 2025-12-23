from app.api import kb_api
from app.db import kb_db
from app.deps import get_vs,get_embeddings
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
from app.router_graph import router_graph
from app.db.redis_session import load_session, save_session
from app.api.auth_api import router as auth_router, get_current_user
from app.api.rbac_api import router as rbac_router
from app.secutiry.rbac.perm import check_permission

app = FastAPI(title="Enterprise KB Assistant")
app.include_router(auth_router)
app.include_router(rbac_router)

app.include_router(kb_api.router)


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

    visibility = (visibility or "public").strip().lower()#取可见性
    doc_id = (doc_id or f"doc-{uuid.uuid4().hex[:12]}").strip()

    existed = kb_db.get_kb_document(doc_id)
    if existed and not overwrite:
        raise HTTPException(status_code=409, detail=f"doc_id already exists: {doc_id}")

    if existed and overwrite:
        from app.rag.chroma_admin import delete_by_doc_id

        try:
            delete_by_doc_id(doc_id)
        except Exception:
            print(f"{doc_id}删除文档向量失败")

    suffix = Path(file.filename).suffix
    safe_name = f"{int(time.time())}_{uuid.uuid4().hex}{suffix}"#时间辍叠加uuid表示标识符
    save_path = DATA_DOCS_DIR / safe_name#构建一个文件的保存路径

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")#验证文件是否为空
    save_path.write_bytes(content)#保存文件内容到指定路径

    docs = load_single_file(save_path)#加载并解析文件
    if not docs:
        raise HTTPException(status_code=400, detail=f"Unsupported or empty file type: {suffix}")#验证文件解析结果
    extra_meta = {
        "original_filename": file.filename,
        "stored_path": str(save_path),
        "uploader_user_id": current_user.id,
        "uploader_username": current_user.username,
        "uploaded_at": int(time.time()),
    }

    chunks = split_with_visibility(docs, visibility=visibility, doc_id=doc_id, extra_meta=extra_meta)
    #分割文档片段

    vs = get_vs()
    vs.add_documents(chunks)

    try:
        vs.persist()
    except Exception:
        pass

    try:
        from app.rag.chroma_admin import count_by_doc_id

        chroma_cnt = count_by_doc_id(doc_id)
    except Exception:
        chroma_cnt = len(chunks)

    try:
        kb_db.upsert_kb_document(
            doc_id=doc_id,
            original_filename=file.filename,
            stored_path=str(save_path),
            visibility=visibility,
            uploader_user_id=current_user.id,
            uploader_username=current_user.username,
            chunk_count=chroma_cnt,
        )
    except Exception:
        pass

    return {
        "saved_as": str(save_path),
        "visibility": visibility,
        "doc_id": doc_id,
        "chunks": len(chunks),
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