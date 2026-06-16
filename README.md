 AI Pre-Sales Copilot (AI 售前专家系统)
一个面向售前工程师的轻量级 RAG 工作台，支持多知识库管理，通过自然语言交互完成产品问答、需求响应矩阵生成与技术方案初稿撰写。



 功能演示

https://www.bilibili.com/video/BV1egjM6xEdg/


 核心功能

📚 知识库管理：上传产品白皮书 PDF，自动解析、切片、向量化，构建可检索的本地索引。
💬 智能问答：基于 RAG 技术，回答产品相关问题，自动引用白皮书页码（例如 P12）。
 📊 需求响应矩阵：上传招标文件 PDF，自动提取需求项，逐条与知识库比对，输出满足度及依据，支持 CSV 导出。
 📄 技术方案生成：输入客户背景与需求，自动生成结构化技术方案（建设目标、架构、部署等），并引用知识库事实。



 技术栈
界面：Streamlit
大模型：智谱 AI（GLM-4-Flash / GLM-3-Turbo + Embedding-2），OpenAI 兼容接口
编排：LangChain
向量库：FAISS (CPU)
PDF 解析：PyMuPDF
数据处理：Pandas + OpenPyXL
环境管理：python-dotenv



快速开始
环境要求
Python 3.10+
智谱 AI API Key（或其他 OpenAI 兼容接口）


安装步骤

bash

git clone https://github.com/你的用户名/ai-presales-copilot.git

cd ai-presales-copilot

python -m venv venv

source venv/bin/activate  # Windows: venv\\Scripts\\activate

pip install -r requirements.txt

