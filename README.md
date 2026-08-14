# 供应商智能检索与推荐系统 (Supplier Intelligent Match)

> 基于 RAG + 大模型的供应商智能检索 POC，服务于 B2B 寻商平台场景。

## 项目背景

在 B2B 寻商平台中，采购方常以自然语言描述需求（如"找一家能做精密注塑模具的广东供应商，年产值5000万以上，有汽车行业案例"），传统关键词检索难以同时满足：
- **结构化条件**：地区、产值、品类等精确过滤
- **语义条件**："靠谱"、"经验丰富"等模糊描述

本项目设计并实现了一套**混合检索 + 大模型生成**的智能匹配方案，作为技术可行性 POC。

## 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/yourname/supplier-intelligent-match.git
cd supplier-intelligent-match

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置 API Key（任选其一）
export OPENAI_API_KEY="your-key"
# 或
export DEEPSEEK_API_KEY="your-key"

# 4. 启动演示界面
streamlit run src/app.py
```

## 项目结构

```
supplier-intelligent-match/
├── README.md                    # 项目介绍
├── docs/
│   ├── solution_design.md       # 解决方案设计文档
│   ├── architecture.png         # 系统架构图（需自行绘制）
│   └── evaluation_report.md     # 效果评估报告
├── data/
│   ├── mock_suppliers.json      # 模拟供应商数据（500条）
│   └── eval_set.json            # 评测集（20条query + 标准答案）
├── src/
│   ├── retrieval/
│   │   └── hybrid_search.py     # 混合检索模块（BM25 + 向量）
│   ├── generation/
│   │   └── report_generator.py  # 报告生成模块
│   ├── evaluation/
│   │   └── evaluator.py         # 评测脚本
│   └── app.py                   # Streamlit 演示界面
├── prompts/
│   ├── intent_parse.txt         # 需求解析 Prompt
│   └── report_generate.txt      # 报告生成 Prompt
└── requirements.txt
```

## 核心能力

| 能力 | 说明 |
|------|------|
| 意图解析 | 将自然语言需求解析为结构化查询条件（品类/地区/产值/案例） |
| 混合检索 | BM25 关键词检索 + 向量语义检索，兼顾精确匹配与语义理解 |
| 智能生成 | 基于检索结果生成推荐理由和供应商对比分析 |
| 效果评估 | 建立评测集，支持准确率、召回率、Badcase 分析 |

## 技术选型

| 模块 | 技术 | 选型理由 |
|------|------|---------|
| 检索 | BM25 + sentence-transformers | 精确条件用 BM25，语义匹配用向量，混合策略适配结构化数据 |
| 生成 | DeepSeek / OpenAI API | 成本低，中文理解好，POC 阶段足够 |
| 界面 | Streamlit | 快速搭建可演示原型，方便业务方体验 |
| 数据 | SQLite + JSON | 轻量，POC 阶段无需重数据库 |

## 演示截图

> 启动 `streamlit run src/app.py` 后访问 http://localhost:8501

**界面示意：**
- 左侧：输入自然语言需求
- 右侧：展示 Top-3 推荐结果，含推荐理由和对比分析

## 效果数据

| 指标 | 结果 |
|------|------|
| Top-3 准确率 | 75% (15/20) |
| Top-1 准确率 | 55% (11/20) |
| 平均响应时间 | 2.3s |

详见 [docs/evaluation_report.md](docs/evaluation_report.md)



## 下一步优化

- [ ] 增加数值解析模块（产值区间精确过滤）
- [ ] 引入同义词扩展词典（如"出口经验"→"外贸"）
- [ ] 增加多轮对话能力（支持需求澄清）

## License

MIT
