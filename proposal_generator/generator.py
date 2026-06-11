from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL
from rag_engine.retriever import retrieve

def generate_proposal(background, requirements, budget, store_name="product"):
    # 1. 根据需求和背景检索知识库（取前 4 个片段，增加信息量）
    query = f"{background} {requirements}"
    docs = retrieve(query, store_name=store_name, k=4)

    # 2. 构建知识库上下文
    context_parts = []
    for i, doc in enumerate(docs):
        page = doc.metadata.get("page", "?")
        context_parts.append(f"[{i+1}] (页码 {page}) {doc.page_content}")
    context = "\n\n".join(context_parts)

    # 3. 构造 prompt
    prompt = f"""你是一位资深售前架构师。请根据以下客户信息和产品白皮书内容，撰写一份专业的技术方案初稿。

客户信息：
- 项目背景：{background}
- 核心需求：{requirements}
- 预算范围：{budget}

产品白皮书参考内容（请尽量引用，并在引用处标注页码）：
{context}

方案需包含以下章节：
1. 项目建设目标（2-3 句）
2. 技术架构（简述并提及基于的产品模块）
3. 产品功能模块介绍（列出 3-5 个关键模块）
4. 部署方案（私有云/公有云/混合，说明原因）
5. 实施计划（分 3 个阶段，简要说明）

要求：
- 语言专业、简洁，适合向客户展示
- 必须基于产品白皮书的内容，不可编造功能
- 引用产品信息时需在句末标注来源页码，如（P12）
- 如果某章节无法从资料中获取，请注明“需进一步确认”
"""
    # 4. 调用 LLM 生成
    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENAI_API_KEY,
        openai_api_base=OPENAI_BASE_URL,
        temperature=0.3,    # 适当提高温度，让文字更流畅
    )
    response = llm.invoke(prompt)
    return response.content