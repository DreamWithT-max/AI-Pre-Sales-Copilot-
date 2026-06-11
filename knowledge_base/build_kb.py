from .pdf_parser import parse_pdf
from .text_splitter import split_pages
from .vector_store import create_vector_store

def build_knowledge_base(pdf_path, store_name="default"):
    pages_text = parse_pdf(pdf_path)
    documents = split_pages(pages_text)
    vector_store = create_vector_store(documents, store_name)
    return len(documents)