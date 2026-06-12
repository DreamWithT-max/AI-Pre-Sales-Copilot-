import os
import re
import logging
import shutil
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from zhipuai import ZhipuAI
from config import OPENAI_API_KEY, EMBEDDING_MODEL, VECTOR_STORE_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

client = ZhipuAI(api_key=OPENAI_API_KEY)

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    text = re.sub(r'[\u200b\u200c\u200d\u2060\ufeff]', '', text)
    if len(text) > 1500:
        text = text[:1500]
    return text.strip()

class ZhipuEmbeddings(Embeddings):
    """单条调用智谱 Embedding API，用于查询向量化"""
    def __init__(self, api_key: str, model: str):
        self.client = ZhipuAI(api_key=api_key)
        self.model = model
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        for t in texts:
            resp = self.client.embeddings.create(model=self.model, input=[t if t.strip() else " "])
            embeddings.append(resp.data[0].embedding)
        return embeddings
    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    batch_size = 1   # 稳定起见，逐条调用
    all_embeddings = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i:i+batch_size]
        batch = [t if t and t.strip() else " " for t in batch]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        all_embeddings.extend([item.embedding for item in resp.data])
    return all_embeddings

def create_vector_store(documents: List[Document], store_name: str = "default"):
    cleaned = []
    for doc in documents:
        c = clean_text(doc.page_content)
        if c:
            cleaned.append(Document(page_content=c, metadata=doc.metadata))
    if not cleaned:
        raise ValueError("无有效文本")
    texts = [d.page_content for d in cleaned]
    metas = [d.metadata for d in cleaned]
    logger.info(f"生成 {len(texts)} 个片段的向量...")
    embeddings = get_embeddings_batch(texts)
    # 占位 embedding 对象，不会被调用（因为我们已经提供了向量）
    from langchain_openai import OpenAIEmbeddings
    dummy = OpenAIEmbeddings(model="text-embedding-ada-002")
    vs = FAISS.from_embeddings(
        text_embeddings=list(zip(texts, embeddings)),
        embedding=dummy,
        metadatas=metas
    )
    path = os.path.join(VECTOR_STORE_DIR, store_name)
    os.makedirs(path, exist_ok=True)
    vs.save_local(path)
    logger.info(f"保存至 {path}")
    return vs

def load_vector_store(store_name: str = "default"):
    """加载时使用真正的智谱 Embeddings 对象（用于查询）"""
    real_embeddings = ZhipuEmbeddings(api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)
    path = os.path.join(VECTOR_STORE_DIR, store_name)
    if not os.path.exists(os.path.join(path, "index.faiss")):
        return None
    return FAISS.load_local(path, real_embeddings, allow_dangerous_deserialization=True)

def list_stores():
    """列出 VECTOR_STORE_DIR 下所有子目录名（即已构建的知识库）"""
    if not os.path.exists(VECTOR_STORE_DIR):
        return []
    return [d for d in os.listdir(VECTOR_STORE_DIR)
            if os.path.isdir(os.path.join(VECTOR_STORE_DIR, d))]

def delete_store(store_name: str):
    """删除指定名称的知识库文件夹"""
    store_path = os.path.join(VECTOR_STORE_DIR, store_name)
    if os.path.exists(store_path):
        shutil.rmtree(store_path)
        return True
    return False