import streamlit as st
import tempfile
import os
import re
import pandas as pd
from knowledge_base.build_kb import build_knowledge_base
from knowledge_base.vector_store import load_vector_store, list_stores   # 新增 list_stores
from rag_engine.retriever import retrieve
from rag_engine.qa_chain import generate_answer_stream
from requirement_matrix.extract_requirements import extract_requirements
from requirement_matrix.match_requirements import generate_matrix
from proposal_generator.generator import generate_proposal

st.set_page_config(page_title="AI 售前助手", layout="wide")

with st.sidebar:
    st.title("📋 AI 售前助手")
    page = st.radio("导航", ["知识库管理", "智能问答", "需求响应矩阵", "技术方案生成"])

# ----------------- 知识库管理（多库版本） -----------------
if page == "知识库管理":
    st.header("📚 知识库管理")
    from knowledge_base.vector_store import delete_store

    st.subheader("已有知识库")
    stores = list_stores()
    if not stores:
        st.info("暂无知识库，请在下方新建。")
    else:
        for store in stores:
            col1, col2 = st.columns([4, 1])
            col1.write(f"📁 **{store}**")
            if col2.button("删除", key=f"del_{store}"):
                delete_store(store)
                st.success(f"知识库 '{store}' 已删除")
                st.rerun()

    st.divider()

    st.subheader("新建知识库")
    store_name = st.text_input("知识库名称", value="product",
                               help="建议英文名，如 product-A、product-B")
    uploaded_file = st.file_uploader("上传产品白皮书（PDF）", type="pdf", key="new_kb")
    if uploaded_file and store_name:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        if st.button("开始构建"):
            with st.spinner("正在解析 PDF 并建立索引..."):
                try:
                    count = build_knowledge_base(tmp_path, store_name=store_name.strip())
                    st.success(f"知识库 '{store_name}' 构建完成，共生成 {count} 个文本片段。")
                    st.balloons()
                except Exception as e:
                    st.error(f"构建失败：{e}")
            os.unlink(tmp_path)

# ----------------- 智能问答（支持多库切换） -----------------
elif page == "智能问答":
    st.header("💬 智能问答")
    st.markdown("基于已构建的产品知识库回答问题。")

    stores = list_stores()
    if not stores:
        st.warning("⚠️ 尚未创建任何知识库，请先在“知识库管理”中上传 PDF。")
    else:
        selected_store = st.selectbox("选择知识库", stores, key="qa_store")
        kb = load_vector_store(selected_store)
        if kb is None:
            st.warning(f"知识库 '{selected_store}' 加载失败。")
        else:
            query = st.text_input("请输入您的问题：", placeholder="例如：系统支持私有化部署吗？")
            if st.button("提交问题") and query:
                with st.spinner("正在生成答案..."):
                    docs = retrieve(query, store_name=selected_store, k=2)
                    stream = generate_answer_stream(query, docs)
                    answer = st.write_stream(stream)
                    highlighted = re.sub(
                        r'\(P(\d+)\)',
                        r'<span style="color: #d63384; font-weight: bold;">📄 P\1</span>',
                        answer
                    )
                    st.markdown(highlighted, unsafe_allow_html=True)
                    with st.expander("查看参考片段"):
                        for i, doc in enumerate(docs):
                            st.caption(f"片段 {i+1}（页码 {doc.metadata.get('page','未知')}）")
                            st.text(doc.page_content[:200] + "...")

# ----------------- 需求响应矩阵（支持多库切换） -----------------
elif page == "需求响应矩阵":
    st.header("📊 需求响应矩阵")
    st.markdown("上传招标文件 PDF，自动提取需求并与产品知识库比对。")

    stores = list_stores()
    if not stores:
        st.warning("⚠️ 尚未创建任何知识库，请先在“知识库管理”中上传 PDF。")
    else:
        selected_store = st.selectbox("选择知识库", stores, key="req_store")
        kb = load_vector_store(selected_store)
        if kb is None:
            st.warning(f"知识库 '{selected_store}' 加载失败。")
        else:
            bid_file = st.file_uploader("上传招标文件（PDF）", type="pdf", key="bid")
            if bid_file is not None:
                original_name = os.path.splitext(bid_file.name)[0]
                csv_filename = f"{original_name}_需求响应矩阵.csv"

                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(bid_file.read())
                    bid_path = tmp.name

                if st.button("开始分析招标文件"):
                    with st.spinner("提取需求中..."):
                        requirements = extract_requirements(bid_path)
                    if not requirements:
                        st.warning("未提取到需求项，请检查招标文件是否为文字版。")
                    else:
                        st.success(f"共提取到 {len(requirements)} 条需求")
                        with st.spinner("正在匹配知识库并判断满足情况..."):
                            matrix = generate_matrix(requirements, store_name=selected_store)
                        df = pd.DataFrame(matrix)
                        st.dataframe(df, use_container_width=True)

                        csv = df.to_csv(index=False).encode("utf-8-sig")
                        st.download_button(
                            label="导出为 CSV",
                            data=csv,
                            file_name=csv_filename,
                            mime="text/csv"
                        )
                    os.unlink(bid_path)

# ----------------- 技术方案生成（支持多库切换） -----------------
elif page == "技术方案生成":
    st.header("📄 技术方案生成")
    st.markdown("输入客户信息，系统将结合产品知识库自动生成技术方案。")

    stores = list_stores()
    if not stores:
        st.warning("⚠️ 尚未创建任何知识库，请先在“知识库管理”中上传 PDF。")
    else:
        selected_store = st.selectbox("选择知识库", stores, key="prop_store")
        kb = load_vector_store(selected_store)
        if kb is None:
            st.warning(f"知识库 '{selected_store}' 加载失败。")
        else:
            background = st.text_area("项目背景", placeholder="例如：某市政务云平台升级项目...")
            requirements = st.text_area("客户核心需求", placeholder="例如：需支持国产数据库、等保三级、高可用架构...")
            budget = st.text_input("预算范围（可选）", placeholder="例如：500万以内")

            if st.button("生成技术方案"):
                if not background or not requirements:
                    st.warning("请至少填写项目背景和核心需求。")
                else:
                    with st.spinner("正在生成技术方案，请稍候..."):
                        try:
                            proposal = generate_proposal(
                                background, requirements, budget, store_name=selected_store
                            )
                            st.markdown("### 📝 生成的技术方案")
                            highlighted = re.sub(
                                r'\(P(\d+)\)',
                                r'<span style="color: #d63384; font-weight: bold;">📄 P\1</span>',
                                proposal
                            )
                            st.markdown(highlighted, unsafe_allow_html=True)
                            st.code(proposal, language="markdown")
                        except Exception as e:
                            st.error(f"生成失败：{e}")