from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from config import OPENAI_API_KEY, OPENAI_BASE_URL, EMBEDDING_MODEL, VECTOR_STORE_DIR
import os

def get_embeddings():
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
        openai_api_base=OPENAI_BASE_URL,
    )

def create_vector_store(documents, store_name="default"):
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(documents, embeddings)
    save_path = os.path.join(VECTOR_STORE_DIR, store_name)
    vector_store.save_local(save_path)
    return vector_store

def load_vector_store(store_name="default"):
    embeddings = get_embeddings()
    save_path = os.path.join(VECTOR_STORE_DIR, store_name)
    if not os.path.exists(os.path.join(save_path, "index.faiss")):
        return None
    return FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)