from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL
import pymupdf as fitz
import json
import re

def parse_pdf_text(file_path):
    """读取招标文件全部文本，合并成一整段"""
    doc = fitz.open(file_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text

def clean_json_response(text):
    """从LLM回复中提取纯净的JSON字符串"""
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()
    return text

def extract_requirements(pdf_path):
    text = parse_pdf_text(pdf_path)
    # 如果文本太长，可截断（智谱上下文足够处理一般招标文件）
    if len(text) > 8000:
        text = text[:8000]

    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENAI_API_KEY,
        openai_api_base=OPENAI_BASE_URL,
        temperature=0
    )
    prompt = f"""你是一个招标文件分析专家。请从以下招标文件内容中提取所有明确的**功能需求项**或**技术要求项**。
返回一个 JSON 列表，每个元素是一个字符串，描述一条需求。不要包含编号，只写需求描述本身。
例如：["支持私有化部署", "支持国产数据库", "支持权限管理"]。
如果文本中没有明显需求，返回空列表 []。

招标文件内容：
{text}
"""
    response = llm.invoke(prompt)
    raw = response.content
    cleaned = clean_json_response(raw)
    try:
        requirements = json.loads(cleaned)
        if isinstance(requirements, list):
            return requirements
        else:
            return []
    except:
        # 如果JSON解析失败，按行分割作为后备方案
        lines = raw.strip().split("\n")
        return [line.strip("-· ") for line in lines if line.strip()]