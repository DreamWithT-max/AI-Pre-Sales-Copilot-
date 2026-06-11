import fitz  # pymupdf

def parse_pdf(file_path):
    """解析 PDF，返回 [(页码, 该页文本), ...]，页码从 1 开始"""
    doc = fitz.open(file_path)
    pages_text = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()
        pages_text.append((page_num + 1, text))
    return pages_text