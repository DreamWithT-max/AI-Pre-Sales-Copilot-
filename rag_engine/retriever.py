from knowledge_base.vector_store import load_vector_store

def retrieve(query: str, store_name="product", k=4):
    """
    从指定知识库中检索与 query 最相关的 k 个文本片段
    返回: List[Document]，每个 Document 包含 page_content 和 metadata (含 page)
    """
    vector_store = load_vector_store(store_name)
    if vector_store is None:
        raise ValueError(f"知识库 '{store_name}' 不存在，请先构建。")
    docs = vector_store.similarity_search(query, k=k)
    return docs