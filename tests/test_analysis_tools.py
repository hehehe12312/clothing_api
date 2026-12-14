import json
import unittest


class AnalysisToolTests(unittest.TestCase):
    def test_blank_text_is_insufficient_without_model(self):
        from agent.tools.analysis_tools import extract_business_fields

        def complete(_prompt: str) -> str:
            raise AssertionError("空文本不应调用模型")

        payload = json.loads(extract_business_fields("  \n", complete))
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "insufficient")
        self.assertIn("资料不足", payload["message"])

    def test_fenced_json_keeps_only_values_present_in_source(self):
        from agent.tools.analysis_tools import extract_business_fields

        source = "商品名称：山脊冲锋衣，SKU：SS-100，库存 12，竞品价 399"
        model = {
            "ok": True,
            "product_name": "山脊冲锋衣",
            "sku": "SS-100",
            "arrive_date": "明天",
            "stock": "12",
            "complaint_point": "拉链坏了",
            "competitor_price": "399",
            "fabric_note": None,
        }

        def complete(_prompt: str) -> str:
            return "```json\n" + json.dumps(model, ensure_ascii=False) + "\n```"

        payload = json.loads(extract_business_fields(source, complete))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["product_name"], "山脊冲锋衣")
        self.assertEqual(payload["sku"], "SS-100")
        self.assertEqual(payload["stock"], "12")
        self.assertEqual(payload["competitor_price"], "399")
        self.assertIsNone(payload["arrive_date"])
        self.assertIsNone(payload["complaint_point"])
        self.assertIsNone(payload["fabric_note"])

    def test_trailing_comma_still_parses(self):
        from agent.tools.analysis_tools import extract_business_fields

        source = "商品名称：山脊冲锋衣"

        def complete(_prompt: str) -> str:
            return (
                '{"ok": true, "product_name": "山脊冲锋衣", "sku": null, '
                '"arrive_date": null, "stock": null, "complaint_point": null, '
                '"competitor_price": null, "fabric_note": null,}'
            )

        payload = json.loads(extract_business_fields(source, complete))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["product_name"], "山脊冲锋衣")

    def test_ungrounded_success_becomes_insufficient(self):
        from agent.tools.analysis_tools import extract_business_fields

        def complete(_prompt: str) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "product_name": "虚构外套",
                    "sku": "NO-SUCH",
                    "arrive_date": None,
                    "stock": None,
                    "complaint_point": None,
                    "competitor_price": None,
                    "fabric_note": None,
                },
                ensure_ascii=False,
            )

        payload = json.loads(extract_business_fields("今天仓库盘点了一下", complete))
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "insufficient")
        self.assertNotIn("product_name", payload)

    def test_unparseable_model_output_has_no_invented_fields(self):
        from agent.tools.analysis_tools import extract_business_fields

        def complete(_prompt: str) -> str:
            return "商品名称应该是山脊冲锋衣，但我没有按 JSON 返回"

        payload = json.loads(extract_business_fields("商品名称：山脊冲锋衣", complete))
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "parse_failed")
        self.assertIn("资料不足", payload["message"])
        self.assertNotIn("product_name", payload)

    def test_risk_tool_stops_when_extract_failed(self):
        from agent.tools.analysis_tools import analyze_risks_and_todos

        def complete(_prompt: str) -> str:
            raise AssertionError("抽取失败不应调用风险模型")

        payload = json.loads(
            analyze_risks_and_todos(
                '{"ok": false, "error": "insufficient", "message": "资料不足"}',
                complete,
            )
        )
        self.assertFalse(payload["ok"])
        self.assertIn("资料不足", payload["message"])
        self.assertNotIn("risk_list", payload)

    def test_risk_tool_parses_fenced_lists_and_drops_incomplete_items(self):
        from agent.tools.analysis_tools import analyze_risks_and_todos

        structured = json.dumps(
            {
                "ok": True,
                "product_name": "山脊冲锋衣",
                "sku": "SS-100",
                "arrive_date": None,
                "stock": "3",
                "complaint_point": None,
                "competitor_price": None,
                "fabric_note": None,
            },
            ensure_ascii=False,
        )

        def complete(_prompt: str) -> str:
            return (
                "分析如下：\n```json\n"
                + json.dumps(
                    {
                        "risk_list": [
                            {"type": "库存", "level": "高", "reason": "库存只剩3"},
                            {"type": "价格", "level": "中"},
                        ],
                        "todo_list": [
                            {"content": "安排补货", "priority": "高"},
                            {"content": "核对竞品价"},
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n```"
            )

        payload = json.loads(analyze_risks_and_todos(structured, complete))
        self.assertEqual(payload["risk_list"], [{"type": "库存", "level": "高", "reason": "库存只剩3"}])
        self.assertEqual(payload["todo_list"], [{"content": "安排补货", "priority": "高"}])

    def test_tools_stay_separate_and_prompt_requires_order(self):
        from agent.tools.analysis_tools import extract_business_info, risk_and_todo_analysis
        from utils.prompt_loader import load_analysis_prompt

        self.assertEqual(extract_business_info.name, "extract_business_info")
        self.assertEqual(risk_and_todo_analysis.name, "risk_and_todo_analysis")
        self.assertNotEqual(extract_business_info.name, risk_and_todo_analysis.name)
        prompt = load_analysis_prompt()
        self.assertIn("extract_business_info", prompt)
        self.assertIn("risk_and_todo_analysis", prompt)
        self.assertIn("资料不足", prompt)
        extract_at = prompt.index("extract_business_info")
        risk_at = prompt.index("risk_and_todo_analysis")
        self.assertLess(extract_at, risk_at)


if __name__ == "__main__":
    unittest.main()
