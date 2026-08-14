"""
混合检索模块：BM25 关键词检索 + 向量语义检索
"""

import json
import sqlite3
import numpy as np
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MinMaxScaler


class HybridSearch:
    """混合检索器：结合 BM25 和向量相似度"""

    def __init__(self, data_path: str = "data/mock_suppliers.json", alpha: float = 0.5):
        """
        Args:
            data_path: 供应商数据路径
            alpha: BM25 权重，(1-alpha) 为向量权重
        """
        self.alpha = alpha
        self.suppliers = []
        self.bm25 = None
        self.corpus = []
        self.embeddings = None
        self.model = None

        self._load_data(data_path)
        self._init_bm25()
        self._init_vector_model()

    def _load_data(self, path: str):
        """加载供应商数据"""
        with open(path, "r", encoding="utf-8") as f:
            self.suppliers = json.load(f)
        print(f"加载供应商数据: {len(self.suppliers)} 条")

    def _init_bm25(self):
        """初始化 BM25 检索器"""
        # 构建语料：将供应商信息拼接为文本
        self.corpus = []
        for s in self.suppliers:
            text = f"{s['name']} {s['category_l3']} {s['category_l2']} {s['region']} {s['service_desc']}"
            # 加入案例信息
            for case in s.get("cases", []):
                text += f" {case['industry']} {case['description']}"
            self.corpus.append(text.split())  # BM25 需要分词后的列表

        self.bm25 = BM25Okapi(self.corpus)
        print("BM25 初始化完成")

    def _init_vector_model(self):
        """初始化向量模型"""
        print("加载向量模型...")
        self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

        # 预计算所有供应商的向量
        full_texts = []
        for tokens in self.corpus:
            full_texts.append(" ".join(tokens))

        self.embeddings = self.model.encode(full_texts, show_progress_bar=True)
        print(f"向量预计算完成: {self.embeddings.shape}")

    def search(self, 
               query: str, 
               intent: Dict[str, Any],
               top_k: int = 10) -> List[Dict[str, Any]]:
        """
        混合检索

        Args:
            query: 原始查询文本
            intent: 意图解析结果
            top_k: 返回结果数量

        Returns:
            排序后的供应商列表，含匹配分数
        """
        # 1. 结构化过滤（SQL-like）
        candidates = self._structured_filter(intent)

        if len(candidates) == 0:
            # 结构化过滤无结果，回退到全量检索
            candidate_indices = list(range(len(self.suppliers)))
        else:
            candidate_indices = [self.suppliers.index(c) for c in candidates]

        # 2. BM25 检索
        bm25_scores = self._bm25_search(query, candidate_indices)

        # 3. 向量检索
        vector_scores = self._vector_search(query, candidate_indices)

        # 4. 融合排序
        results = self._fuse_scores(candidate_indices, bm25_scores, vector_scores, top_k)

        return results

    def _structured_filter(self, intent: Dict[str, Any]) -> List[Dict]:
        """结构化条件过滤"""
        results = []

        for s in self.suppliers:
            match = True

            # 品类过滤
            if intent.get("category_l3") and s["category_l3"] != intent["category_l3"]:
                match = False

            # 地区过滤
            region = intent.get("region")
            if region:
                if isinstance(region, list):
                    if s["region"] not in region:
                        match = False
                else:
                    if s["region"] != region:
                        match = False

            # 产值过滤
            if intent.get("revenue_min") and s["revenue_num"] < intent["revenue_min"]:
                match = False
            if intent.get("revenue_max") and s["revenue_num"] > intent["revenue_max"]:
                match = False

            # 案例关键词过滤（宽松匹配）
            if intent.get("case_keyword"):
                case_text = " ".join([c["industry"] + " " + c["description"] for c in s.get("cases", [])])
                if intent["case_keyword"] not in case_text:
                    match = False

            if match:
                results.append(s)

        return results

    def _bm25_search(self, query: str, candidate_indices: List[int]) -> np.ndarray:
        """BM25 检索"""
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)

        # 只保留候选集的分数
        candidate_scores = np.array([scores[i] for i in candidate_indices])
        return candidate_scores

    def _vector_search(self, query: str, candidate_indices: List[int]) -> np.ndarray:
        """向量相似度检索"""
        query_vec = self.model.encode([query])[0]

        # 只保留候选集的向量
        candidate_embeddings = self.embeddings[candidate_indices]

        # 计算余弦相似度
        similarities = np.dot(candidate_embeddings, query_vec) / (
            np.linalg.norm(candidate_embeddings, axis=1) * np.linalg.norm(query_vec)
        )
        return similarities

    def _fuse_scores(self, 
                     candidate_indices: List[int],
                     bm25_scores: np.ndarray,
                     vector_scores: np.ndarray,
                     top_k: int) -> List[Dict[str, Any]]:
        """融合 BM25 和向量分数"""
        # 归一化
        if len(bm25_scores) > 1:
            bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-8)
        else:
            bm25_norm = bm25_scores

        if len(vector_scores) > 1:
            vec_norm = (vector_scores - vector_scores.min()) / (vector_scores.max() - vector_scores.min() + 1e-8)
        else:
            vec_norm = vector_scores

        # 加权融合
        final_scores = self.alpha * bm25_norm + (1 - self.alpha) * vec_norm

        # 排序
        sorted_indices = np.argsort(final_scores)[::-1][:top_k]

        results = []
        for idx in sorted_indices:
            orig_idx = candidate_indices[idx]
            supplier = self.suppliers[orig_idx].copy()
            supplier["match_score"] = float(final_scores[idx])
            supplier["bm25_score"] = float(bm25_norm[idx])
            supplier["vector_score"] = float(vec_norm[idx])
            results.append(supplier)

        return results


if __name__ == "__main__":
    # 测试
    searcher = HybridSearch()

    test_intent = {
        "category_l3": "注塑模具",
        "region": "广东",
        "revenue_min": 5000,
        "case_keyword": "汽车"
    }

    results = searcher.search("找一家能做精密注塑模具的广东供应商", test_intent, top_k=3)

    print("\n检索结果:")
    for r in results:
        print(f"  {r['name']} | 匹配度: {r['match_score']:.3f} | 产值: {r['revenue']}")
