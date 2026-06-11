from rag_engine.retriever import retrieve
from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL
import json
import re

def clean_json_response(text):
    """从LLM回复中提取纯净的JSON字符串"""
    # 移除可能的代码块标记
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()
    return text

def judge_satisfy(requirement, docs):
    context = ""
    for doc in docs:
        page = doc.metadata.get("page", "?")
        context += f"[页码 {page}] {doc.page_content}\n"

    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENAI_API_KEY,
        openai_api_base=OPENAI_BASE_URL,
        temperature=0
    )
    prompt = f"""根据产品白皮书内容，判断以下客户需求是否满足。
返回格式必须严格是 JSON：{{"status": "满足/部分满足/不满足", "evidence": "依据描述及来源页码(P12)"}}

产品白皮书片段：
{context}

客户需求：
{requirement}
"""
    response = llm.invoke(prompt)
    raw = response.content
    cleaned = clean_json_response(raw)
    try:
        result = json.loads(cleaned)
        return result.get("status", "未判定"), result.get("evidence", "")
    except:
        # 如果彻底解析失败，把整段文本当作证据
        return "未判定", raw

def generate_matrix(requirements):
    """
    输入：需求列表，每个元素是字符串
    输出：列表 of 字典，每个字典包含字段：
        - 需求描述
        - 满足状态（满足/部分满足/不满足）
        - 证据及页码
        - 检索到的片段（可选，用于展示）
    """
    matrix = []
    for idx, req in enumerate(requirements, 1):
        # 检索知识库，获取相关文档片段（使用 k=3，可以根据需要调整）
        docs = retrieve(req, store_name="product", k=3)
        status, evidence = judge_satisfy(req, docs)
        matrix.append({
            "序号": idx,
            "需求描述": req,
            "满足状态": status,
            "证据及页码": evidence,
            # 可选：展示检索到的片段预览（方便调试）
            # "检索片段预览": "\n".join([d.page_content[:100] for d in docs[:2]])
        })
    return matrix