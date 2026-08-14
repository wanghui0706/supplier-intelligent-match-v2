"""
Streamlit 演示界面
"""
import streamlit as st
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from retrieval.hybrid_search import HybridSearch
from generation.report_generator import ReportGenerator


@st.cache_resource
def load_searcher():
    return HybridSearch("data/mock_suppliers.json")


@st.cache_resource
def load_generator():
    return ReportGenerator(use_llm=False)


st.set_page_config(page_title="供应商智能检索系统", layout="wide")
st.title("🔍 供应商智能检索与推荐系统")
st.caption("基于 RAG + 大模型的 B2B 寻商平台 POC")

searcher = load_searcher()
generator = load_generator()

# 输入区
query = st.text_area(
    "输入采购需求",
    value="找一家能做精密注塑模具的广东供应商，年产值5000万以上，有汽车行业案例",
    height=80
)

col1, col2 = st.columns([1, 4])
with col1:
    search_btn = st.button("🔍 智能匹配", type="primary")

if search_btn:
    with st.spinner("正在解析需求并检索..."):
        # 模拟意图解析（实际应调用 LLM）
        intent = {
            "category_l3": None,
            "region": None,
            "revenue_min": None,
            "case_keyword": None,
        }
        # 简单规则解析
        if "注塑模具" in query:
            intent["category_l3"] = "注塑模具"
        elif "电子" in query:
            intent["category_l3"] = "电子元器件"
        elif "包装" in query:
            intent["category_l3"] = "包装印刷"
        elif "CNC" in query or "加工" in query:
            intent["category_l3"] = "CNC加工"
        elif "物流" in query:
            intent["category_l3"] = "国内物流"
        elif "检测" in query:
            intent["category_l3"] = "产品检测"
        elif "软件" in query:
            intent["category_l3"] = "企业软件"

        if "广东" in query:
            intent["region"] = "广东"
        elif "深圳" in query:
            intent["region"] = "深圳"
        elif "江浙" in query or "长三角" in query:
            intent["region"] = ["浙江", "江苏", "上海"]
        elif "北京" in query:
            intent["region"] = "北京"

        if "5000万" in query:
            intent["revenue_min"] = 5000
        elif "1亿" in query or "一亿" in query:
            intent["revenue_min"] = 10000
        elif "3000万" in query:
            intent["revenue_min"] = 3000

        if "汽车" in query:
            intent["case_keyword"] = "汽车"
        elif "食品" in query:
            intent["case_keyword"] = "食品"
        elif "医药" in query:
            intent["case_keyword"] = "医药"
        elif "新能源" in query:
            intent["case_keyword"] = "新能源"

        results = searcher.search(query, intent, top_k=5)
        report = generator.generate(query, results, use_llm=False)

    # 展示结果
    st.divider()
    st.subheader("📋 推荐报告")

    if report.get("comparison_summary"):
        st.info(report["comparison_summary"])

    for i, rec in enumerate(report.get("recommendations", [])):
        with st.container():
            cols = st.columns([1, 3])
            with cols[0]:
                st.metric("匹配度", f"{rec['match_score']}%")
            with cols[1]:
                st.markdown(f"**{i+1}. {rec['supplier_name']}** ({rec['supplier_id']})")
                st.write(rec['recommendation_reason'])

                if rec.get("strengths"):
                    st.write("✅ **优势**：" + "；".join(rec["strengths"]))
                if rec.get("risks"):
                    st.write("⚠️ **风险**：" + "；".join(rec["risks"]))
            st.divider()

    if report.get("suggestion"):
        st.success(f"💡 **建议**：{report['suggestion']}")

    # 展示原始检索数据
    with st.expander("查看原始检索数据"):
        st.json([{
            "id": r["id"],
            "name": r["name"],
            "category": r["category_l3"],
            "region": r["region"],
            "revenue": r["revenue"],
            "match_score": round(r.get("match_score", 0), 3)
        } for r in results])
