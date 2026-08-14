"""
报告生成模块：基于检索结果生成推荐报告
"""

import json
import os
from typing import List, Dict, Any, Optional


class ReportGenerator:
    """推荐报告生成器"""

    def __init__(self, 
                 api_key: Optional[str] = None,
                 model: str = "deepseek-chat"):
        """
        Args:
            api_key: 大模型 API Key
            model: 模型名称
        """
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.model = model

        # 加载 Prompt 模板
        with open("prompts/report_generate.txt", "r", encoding="utf-8") as f:
            self.prompt_template = f.read()

    def generate(self, 
                 query: str,
                 retrieval_results: List[Dict[str, Any]],
                 use_llm: bool = True) -> Dict[str, Any]:
        """
        生成推荐报告

        Args:
            query: 原始需求
            retrieval_results: 检索结果（Top-K 供应商）
            use_llm: 是否使用大模型生成，False 则使用规则生成

        Returns:
            结构化推荐报告
        """
        if use_llm and self.api_key:
            return self._generate_with_llm(query, retrieval_results)
        else:
            return self._generate_with_rules(query, retrieval_results)

    def _generate_with_llm(self, query: str, results: List[Dict]) -> Dict[str, Any]:
        """使用大模型生成报告"""
        try:
            import openai

            # 格式化检索结果
            results_text = json.dumps(results[:3], ensure_ascii=False, indent=2)

            prompt = self.prompt_template.format(
                retrieval_results=results_text,
                user_query=query
            )

            client = openai.OpenAI(
                api_key=self.api_key,
                base_url="https://api.deepseek.com/v1" if "deepseek" in self.model else None
            )

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一位专业的B2B寻商顾问。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=2000
            )

            content = response.choices[0].message.content

            # 提取 JSON
            import re
            json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            if json_match:
                content = json_match.group(1)

            return json.loads(content)

        except Exception as e:
            print(f"LLM 生成失败: {e}，回退到规则生成")
            return self._generate_with_rules(query, results)

    def _generate_with_rules(self, query: str, results: List[Dict]) -> Dict[str, Any]:
        """使用规则生成报告（无需 API Key）"""
        recommendations = []

        for i, r in enumerate(results[:3]):
            # 构建推荐理由
            reasons = []
            if r.get("category_l3"):
                reasons.append(f"主营{r['category_l3']}")
            if r.get("region"):
                reasons.append(f"位于{r['region']}")
            if r.get("revenue"):
                reasons.append(f"年产值{r['revenue']}")
            if r.get("cases"):
                case_industries = [c["industry"] for c in r["cases"]]
                reasons.append(f"服务过{', '.join(case_industries)}行业")

            rec = {
                "supplier_id": r["id"],
                "supplier_name": r["name"],
                "match_score": round(r.get("match_score", 0) * 100, 1),
                "recommendation_reason": "；".join(reasons) + "。",
                "strengths": reasons[:2],
                "risks": ["建议进一步核实资质信息"] if not r.get("cases") else []
            }
            recommendations.append(rec)

        # 对比总结
        names = [r["supplier_name"] for r in recommendations]
        comparison = f"共推荐{len(recommendations)}家供应商：{', '.join(names)}。"
        if len(recommendations) > 1:
            comparison += f"其中{recommendations[0]['supplier_name']}匹配度最高。"

        return {
            "recommendations": recommendations,
            "comparison_summary": comparison,
            "suggestion": "建议优先联系匹配度最高的供应商，并实地考察生产能力。"
        }


if __name__ == "__main__":
    # 测试
    generator = ReportGenerator(use_llm=False)

    test_results = [
        {
            "id": "supplier_001",
            "name": "广东精密模具科技有限公司",
            "category_l3": "注塑模具",
            "region": "广东",
            "revenue": "5000万-1亿",
            "cases": [{"industry": "汽车", "description": "为某车企提供仪表盘模具"}],
            "match_score": 0.92
        }
    ]

    report = generator.generate("找注塑模具厂", test_results, use_llm=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))
