from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL

def build_prompt(query, docs):
    context_parts = []
    for i, doc in enumerate(docs):
        page = doc.metadata.get("page", "?")
        context_parts.append(f"[{i+1}] (页码 {page})\n{doc.page_content}")
    context = "\n\n".join(context_parts)

    prompt = f"""你是一个严谨的售前顾问。根据以下产品白皮书内容回答问题。
要求：
- 回答必须基于提供的资料，禁止编造。
- 每条关键事实必须在句末用括号注明来源页码，格式如（P12）。
- 如果资料中没有相关信息，直接说明“资料中未提及”。

资料：
{context}

问题：{query}

回答："""
    return prompt

def generate_answer_stream(query, docs):
    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENAI_API_KEY,
        openai_api_base=OPENAI_BASE_URL,
        temperature=0.1,
        streaming=True,      # 启用流式
    )
    prompt = build_prompt(query, docs)
    return llm.stream(prompt)   # 返回迭代器