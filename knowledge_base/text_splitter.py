from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document  # 更推荐的导入

def split_pages(pages_text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        # 如果不想产生空字符碎片，可以去掉最后的 ""，或者加上 keep_separator=False
    )
    documents = []
    for page_num, text in pages_text:
        if not text or not text.strip():
            continue
        chunks = splitter.split_text(text)
        for chunk in chunks:
            if chunk.strip():  # 过滤掉纯空字符串
                documents.append(Document(
                    page_content=chunk,
                    metadata={"page": page_num}
                ))
    return documents