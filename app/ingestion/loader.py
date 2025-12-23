from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import docx
from app.config import settings

def load_pdf(path: Path) -> List[Document]:#读取pdf的内容转化为文档并存入docs列表
    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": str(path), "page": i+1}
            ))
    return docs

def load_docx(path: Path) -> List[Document]:#读取文档内容存入docs列表
    d = docx.Document(str(path))
    text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
    return [Document(page_content=text, metadata={"source": str(path)})] if text else []

def load_docs(dir_path: str) -> List[Document]:#分文件类型读取内容
    p = Path(dir_path)
    docs: List[Document] = []
    for f in p.rglob("*"):
        if f.suffix.lower() == ".pdf":
            docs.extend(load_pdf(f))
        elif f.suffix.lower() in [".docx", ".doc"]:
            docs.extend(load_docx(f))
        elif f.suffix.lower() in [".md", ".txt"]:
            docs.append(Document(page_content=f.read_text(encoding="utf-8"),
                                 metadata={"source": str(f)}))
    return docs

def split_docs(docs: List[Document]) -> List[Document]:#将长文档分割成小文档并保留语义的连贯性
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,# 每个片段的最大字符数
        chunk_overlap=settings.chunk_overlap# 相邻片段的重叠字符数
    )
    return splitter.split_documents(docs)


def load_single_file(path: Path) -> List[Document]:#为了应对后续文件单独追加而设计的，他就是处理一个单独的文件而已
    """根据文件后缀加载文件，返回LangChain的 Document列表"""
    suf = path.suffix.lower()
    if suf == ".pdf":
        return load_pdf(path)
    if suf in [".docx", ".doc"]:
        return load_docx(path)
    if suf in [".md", ".txt"]:
        text = path.read_text(encoding="utf-8")
        return [Document(page_content=text, metadata={"source": str(path)})] if text.strip() else []
    return []



def split_with_visibility(docs: List[Document], visibility: str, doc_id: str | None = None,extra_meta: dict | None = None,) -> List[Document]:
    chunks = split_docs(docs)#第二个函数主要是把一批Document切成小块，并且给每一小块贴上权限标签visibility和文档ID。
    for c in chunks:
        c.metadata = dict(c.metadata or {})#取出文档本身的原数据放入字典
        c.metadata["visibility"] = visibility#原数据-->数据的数据（描述数据或文件的数据）
        if doc_id:
            c.metadata["doc_id"] = doc_id
        for k, v in extra_meta.items():
            if v is not None:
                c.metadata[k] = v

    return chunks

if __name__ == "__main__":
    docs=split_docs(load_docs("/data/docs"))
    for _ in docs:
        print(_)
