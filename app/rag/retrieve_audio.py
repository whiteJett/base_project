from __future__ import annotations

from app.deps import get_audio_vs


def audio_similarity_search_for_user(query: str, k: int = 6, threshold: float = 9000):
    vs = get_audio_vs()
    # 使用带分数的方法。Chroma 返回的是距离(Distance)，值越小越相似
    try:
        results = vs.similarity_search_with_score(query, k=k, filter={"visibility": {"$in": ["public"]}})
    except TypeError:
        results = vs.similarity_search_with_score(query, k=k, where={"visibility": {"$in": [ "public"]}})

    # 只保留距离小于 threshold 的结果（0.6 是个常见的临界点）
    docs = []
    for doc, score in results:
        # print(f"DEBUG: Found doc with text: {doc.page_content[:10]}... Score: {score}")
        if score < threshold:
            doc.metadata["score"] = score  # 将分数存入元数据供前端显示
            docs.append(doc)

    return docs, ["public"]



