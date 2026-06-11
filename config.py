import os
from dotenv import load_dotenv

load_dotenv()

# 智谱 API 配置
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")        # 你填的智谱地址
LLM_MODEL = os.getenv("MODEL_NAME", "glm-4-flash")    # 你的 .env 里已有
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embedding-2")

# 知识库存储路径
VECTOR_STORE_DIR = os.path.join(os.path.dirname(__file__), "vector_store")
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)