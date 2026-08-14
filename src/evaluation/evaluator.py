"""
评测脚本：评估检索系统的核心指标
"""

import json
import time
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from retrieval.hybrid_search import HybridSearch
from generation.report_generator import ReportGenerator


class Evaluator:
    """系统评测器"""

    def __init__(self, 
                 data_path: str = "data/mock_suppliers.json",
                 eval_path: str = "data/eval_set.json"):
        self.searcher = HybridSearch(data_path)
        self.generator = ReportGenerator(use_llm=False)

        with open(eval_path, "r", encoding="utf-8") as f:
            self.eval_set = json.load(f)

    def evaluate_retrieval(self) -> dict:
        """评估检索模块"""
        top1_correct = 0
        top3_correct = 0
        total_recall = 0
        total_queries = len(self.eval_set)
        response_times = []

        badcases = []

        for item in self.eval_set:
            query = item["query"]
            ground_truth = set(item["ground_truth"])
            intent = item.get("conditions", {})

            start = time.time()
            results = self.searcher.search(query, intent, top_k=10)
            elapsed = time.time() - start
            response_times.append(elapsed)

            result_ids = [r["id"] for r in results[:3]]

            # Top-1
            if len(result_ids) > 0 and result_ids[0] in ground_truth:
                top1_correct += 1
            else:
                badcases.append({
                    "query": query,
                    "error_type": "Top-1 错误",
                    "expected": list(ground_truth),
                    "got": result_ids[:3]
                })

            # Top-3
            if any(rid in ground_truth for rid in result_ids):
                top3_correct += 1

            # Recall
            recalled = len(ground_truth & set(result_ids))
            total_recall += recalled / len(ground_truth) if ground_truth else 0

        avg_time = sum(response_times) / len(response_times)

        return {
            "total_queries": total_queries,
            "top1_accuracy": top1_correct / total_queries,
            "top3_accuracy": top3_correct / total_queries,
            "avg_recall": total_recall / total_queries,
            "avg_response_time": avg_time,
            "badcases": badcases[:10]  # 只保留前10个
        }

    def run(self):
        """运行完整评测"""
        print("=" * 60)
        print("供应商智能检索系统 - 效果评测")
        print("=" * 60)

        print("\n[1/2] 检索模块评测...")
        retrieval_results = self.evaluate_retrieval()

        print(f"  评测样本数: {retrieval_results['total_queries']}")
        print(f"  Top-1 准确率: {retrieval_results['top1_accuracy']:.1%} ({int(retrieval_results['top1_accuracy'] * retrieval_results['total_queries'])}/{retrieval_results['total_queries']})")
        print(f"  Top-3 准确率: {retrieval_results['top3_accuracy']:.1%} ({int(retrieval_results['top3_accuracy'] * retrieval_results['total_queries'])}/{retrieval_results['total_queries']})")
        print(f"  平均召回率: {retrieval_results['avg_recall']:.1%}")
        print(f"  平均响应时间: {retrieval_results['avg_response_time']:.3f}s")

        if retrieval_results["badcases"]:
            print(f"\n  Badcase 样例（前3个）:")
            for bc in retrieval_results["badcases"][:3]:
                print(f"    - Query: {bc['query']}")
                print(f"      期望: {bc['expected']}, 实际: {bc['got']}")

        # 保存结果
        output = {
            "retrieval": retrieval_results,
            "summary": {
                "top1_accuracy": retrieval_results['top1_accuracy'],
                "top3_accuracy": retrieval_results['top3_accuracy'],
                "avg_response_time": retrieval_results['avg_response_time']
            }
        }

        with open("evaluation_result.json", "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        print("\n[2/2] 评测结果已保存至 evaluation_result.json")
        print("=" * 60)

        return output


if __name__ == "__main__":
    evaluator = Evaluator()
    evaluator.run()
