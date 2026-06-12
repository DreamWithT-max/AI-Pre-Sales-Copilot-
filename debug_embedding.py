from knowledge_base.pdf_parser import parse_pdf
from knowledge_base.text_splitter import split_pages
from zhipuai import ZhipuAI
import os
from dotenv import load_dotenv

load_dotenv()
client = ZhipuAI(api_key=os.getenv("OPENAI_API_KEY"))

pdf_path = r"C:\Users\童一曼曼曼\Desktop\DolphinDB白皮书数据库篇.pdf"  # 替换为您的长PDF路径
pages = parse_pdf(pdf_path)
docs = split_pages(pages)
texts = [doc.page_content for doc in docs]
print(f"总切片数: {len(texts)}")

bad_index = None
for idx, t in enumerate(texts[:64]):   # 只测前64条
    # 清洗空字符串
    if not t or not t.strip():
        print(f"第{idx}条为空字符串，跳过")
        continue
    try:
        resp = client.embeddings.create(model="embedding-2", input=[t])
        print(f"第{idx}条成功")
    except Exception as e:
        print(f"第{idx}条失败: {e}")
        bad_index = idx
        print(f"失败文本前300字符: {t[:300]}")
        break

if bad_index is None:
    print("前64条全部成功，问题可能在后半部分或批量调用本身。")