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

    def test_knowledge_fills_empty_fields_without_overwriting_source(self):
        from agent.tools.analysis_tools import extract_business_fields

        source = "StormShield Pro 硬壳冲锋衣，库存 99"
        record = (
            "商品名称：StormShield Pro 硬壳冲锋衣\n"
            "sku：SS-PRO\n"
            "arrive_date：2026-12-18\n"
            "stock：12\n"
            "complaint_point：拉链易卡\n"
            "competitor_price：899\n"
            "fabric_note：三层压胶硬壳，全压胶接缝\n"
        )

        def complete(_prompt: str) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "product_name": "StormShield Pro 硬壳冲锋衣",
                    "sku": None,
                    "arrive_date": None,
                    "stock": "99",
                    "complaint_point": None,
                    "competitor_price": None,
                    "fabric_note": None,
                },
                ensure_ascii=False,
            )

        payload = json.loads(extract_business_fields(source, complete, lambda _query: record))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["stock"], "99")
        self.assertEqual(payload["sku"], "SS-PRO")
        self.assertEqual(payload["complaint_point"], "拉链易卡")
        self.assertEqual(payload["fabric_note"], "三层压胶硬壳，全压胶接缝")
        self.assertEqual(payload["changes"], [
            {
                "field": "stock",
                "label": "库存",
                "product_name": "StormShield Pro 硬壳冲锋衣",
                "before": "12",
                "after": "99",
            }
        ])

    def test_summary_lines_still_fill_empty_fields(self):
        from agent.tools.analysis_tools import extract_business_fields

        source = "看一下 SS-PRO"
        summary = (
            "- 商品名称：StormShield Pro 硬壳冲锋衣\n"
            "- SKU：SS-PRO\n"
            "- 到货日期：2026-12-18\n"
            "- 库存：12\n"
            "- 投诉点：拉链易卡\n"
            "- 竞品价：899\n"
            "- 面料说明：三层压胶硬壳，全压胶接缝\n"
        )

        def complete(_prompt: str) -> str:
            return '{"ok": false, "error": "insufficient", "message": "资料不足"}'

        payload = json.loads(extract_business_fields(source, complete, lambda _query: summary))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["sku"], "SS-PRO")
        self.assertEqual(payload["stock"], "12")
        self.assertEqual(payload["arrive_date"], "2026-12-18")

    def test_report_joins_same_field_with_enumeration_comma(self):
        from agent.tools.analysis_tools import format_product_report

        text = format_product_report(
            {
                "ok": True,
                "products": [
                    {"product_name": "甲冲锋衣", "sku": "A-1", "stock": "1", "price": "1499", "competitor_price": "北面 1599"},
                    {"product_name": "乙冲锋衣", "sku": "B-2", "stock": "2", "price": "899元", "competitor_price": "北面 999"},
                ],
            }
        )
        self.assertIn("- 商品名称：甲冲锋衣、乙冲锋衣", text)
        self.assertIn("- SKU：A-1、B-2", text)
        self.assertIn("- 库存：1、2", text)
        self.assertIn("- 价钱：1499元、899元", text)
        self.assertIn("- 竞品价：北面 1599元、北面 999元", text)
        self.assertNotIn("未提供元", text)
        self.assertIn("- 到货日期：未提供、未提供", text)
        self.assertEqual(text.count("- 商品名称："), 1)

    def test_named_shell_returns_only_that_jacket(self):
        from agent.tools.analysis_tools import extract_business_fields

        def complete(_prompt: str) -> str:
            return '{"ok": false, "error": "insufficient", "message": "资料不足"}'

        payload = json.loads(extract_business_fields("东面冲锋衣", complete, lambda _query: ""))
        self.assertEqual(payload["product_name"], "东面冲锋衣")
        self.assertEqual(payload["sku"], "DM-01")
        self.assertEqual(payload["stock"], "36")
        self.assertEqual(payload["price"], "1199")
        self.assertEqual(payload["competitor_price"], "北面 Venture轻量 1299")
        self.assertNotIn("products", payload)

        brand = json.loads(extract_business_fields("东面", complete, lambda _query: ""))
        self.assertEqual(brand["product_name"], "东面冲锋衣")
        self.assertEqual(brand["sku"], "DM-01")

        def complete_short_name(_prompt: str) -> str:
            return '{"ok": true, "product_name": "冲锋衣", "sku": null, "arrive_date": null, "stock": null, "complaint_point": null, "competitor_price": null, "fabric_note": null}'

        named = json.loads(extract_business_fields("西面冲锋衣", complete_short_name, lambda _query: ""))
        self.assertEqual(named["product_name"], "西面冲锋衣")
        self.assertEqual(named["sku"], "XM-01")
        self.assertEqual(named["price"], "899")
        self.assertEqual(named["arrive_date"], "2026-12-28")

    def test_arrived_statement_updates_table_and_logs_todo(self):
        from datetime import date

        from agent.tools.analysis_tools import extract_business_fields, format_product_report

        def complete(_prompt: str) -> str:
            return '{"ok": false, "error": "insufficient", "message": "资料不足"}'

        today = date.today().isoformat()
        payload = json.loads(extract_business_fields("西面冲锋衣已到货", complete, lambda _query: ""))
        self.assertEqual(payload["product_name"], "西面冲锋衣")
        self.assertEqual(payload["sku"], "XM-01")
        self.assertEqual(payload["arrive_date"], today)
        self.assertEqual(payload["changes"][0]["before"], "2026-12-28")
        self.assertEqual(payload["changes"][0]["after"], today)
        report = format_product_report(payload, {"risk_list": [], "todo_list": []})
        self.assertIn(f"- 到货日期：{today}", report)
        self.assertIn(f"已更新西面冲锋衣到货日期：由2026-12-28改为{today}", report)
        self.assertNotIn("未改表", report)
        self.assertNotIn("资料不符", report)

    def test_fragment_message_asks_before_changing_several_jackets(self):
        from agent.tools.analysis_tools import extract_business_fields, format_product_report

        source = "供应商微信：冲锋衣新品-01，12月30到仓80件，袖口进水，竞品北面某款 1599"

        def complete(_prompt: str) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "product_name": "冲锋衣",
                    "sku": "新品-01",
                    "arrive_date": "12月30",
                    "stock": "80",
                    "complaint_point": "袖口进水",
                    "competitor_price": "北面某款 1599",
                    "fabric_note": None,
                },
                ensure_ascii=False,
            )

        payload = json.loads(extract_business_fields(source, complete, lambda _query: ""))
        self.assertTrue(payload["ok"])
        names = [item["product_name"] for item in payload["products"]]
        self.assertEqual(set(names), {"南面冲锋衣", "东面冲锋衣", "西面冲锋衣"})
        self.assertTrue(all(item["stock"] != "80" for item in payload["products"]))
        self.assertNotIn("changes", payload)
        self.assertIn("competitor_price", payload["clarify"]["fields"])
        report = format_product_report(payload, {"risk_list": [], "todo_list": []})
        self.assertIn("需要确认：", report)
        self.assertIn("- 竞品价：未提供", report)
        self.assertNotIn("北面 Venture轻量", report)
        self.assertNotIn("未改表", report)

    def test_shell_category_lists_every_shell_jacket(self):
        from agent.tools.analysis_tools import extract_business_fields

        def complete(_prompt: str) -> str:
            return '{"ok": false, "error": "insufficient", "message": "资料不足"}'

        payload = json.loads(extract_business_fields("冲锋衣", complete, lambda _query: ""))
        names = [item["product_name"] for item in payload["products"]]
        self.assertEqual(set(names), {"南面冲锋衣", "东面冲锋衣", "西面冲锋衣"})
        self.assertTrue(all(item["sku"] for item in payload["products"]))
        self.assertTrue(all(str(item["competitor_price"]).startswith("北面") for item in payload["products"]))
        prices = {item["product_name"]: item["price"] for item in payload["products"]}
        self.assertEqual(prices, {"南面冲锋衣": "1499", "东面冲锋衣": "1199", "西面冲锋衣": "899"})
        self.assertFalse(any("防晒衣" in name for name in names))
        self.assertNotIn("clarify", payload)

    def test_named_competitor_updates_that_jacket_and_logs_todo(self):
        from agent.tools.analysis_tools import extract_business_fields, format_product_report

        source = "东面冲锋衣，竞品北面某款 1599"

        def complete(_prompt: str) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "product_name": "东面冲锋衣",
                    "sku": None,
                    "arrive_date": None,
                    "stock": None,
                    "complaint_point": None,
                    "price": None,
                    "competitor_price": "北面某款 1599",
                    "fabric_note": None,
                },
                ensure_ascii=False,
            )

        payload = json.loads(extract_business_fields(source, complete, lambda _query: ""))
        self.assertEqual(payload["product_name"], "东面冲锋衣")
        self.assertEqual(payload["competitor_price"], "北面某款 1599")
        self.assertNotIn("clarify", payload)
        self.assertEqual(payload["changes"][0]["before"], "北面 Venture轻量 1299")
        report = format_product_report(payload, {"risk_list": [], "todo_list": []})
        self.assertNotIn("需要确认", report)
        self.assertIn("- 竞品价：北面某款 1599元", report)
        self.assertIn("已更新东面冲锋衣竞品价：由北面 Venture轻量 1299元改为北面某款 1599元", report)
        self.assertNotIn("资料不符", report)

    def test_followup_name_applies_the_pending_competitor(self):
        from agent.tools.analysis_tools import combine_pending_clarification, extract_business_fields

        prior = "供应商微信：冲锋衣新品-01，12月30到仓80件，袖口进水，竞品北面某款 1599"
        messages = [
            {"role": "user", "content": prior},
            {"role": "assistant", "content": "需要确认：这些信息对应哪一款？东面冲锋衣、西面冲锋衣，还是南面冲锋衣？确认前不改表。"},
            {"role": "user", "content": "东面"},
        ]
        combined = combine_pending_clarification(messages)
        self.assertEqual(combined, f"{prior}\n东面")

        def complete(_prompt: str) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "product_name": "东面冲锋衣",
                    "sku": "新品-01",
                    "arrive_date": "12月30",
                    "stock": "80",
                    "complaint_point": "袖口进水",
                    "price": None,
                    "competitor_price": "北面某款 1599",
                    "fabric_note": None,
                },
                ensure_ascii=False,
            )

        payload = json.loads(extract_business_fields(combined, complete, lambda _query: ""))
        self.assertEqual(payload["product_name"], "东面冲锋衣")
        self.assertEqual(payload["stock"], "80")
        self.assertEqual(payload["arrive_date"], "12月30")
        self.assertEqual(payload["competitor_price"], "北面某款 1599")
        self.assertNotIn("clarify", payload)
        labels = {item["label"] for item in payload["changes"]}
        self.assertIn("库存", labels)
        self.assertIn("竞品价", labels)
        self.assertIsNone(combine_pending_clarification([
            {"role": "user", "content": prior},
            {"role": "assistant", "content": "需要确认：这些信息对应哪一款？"},
            {"role": "user", "content": "东面冲锋衣库存 10"},
        ]))

    def test_knowledge_is_ignored_when_product_is_not_in_source(self):
        from agent.tools.analysis_tools import extract_business_fields

        record = (
            "商品名称：StormShield Pro 硬壳冲锋衣\n"
            "sku：SS-PRO\n"
            "stock：12\n"
        )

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

        payload = json.loads(extract_business_fields("今天仓库盘点了一下", complete, lambda _query: record))
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "insufficient")

    def test_knowledge_lookup_failure_falls_back_to_source(self):
        from agent.tools.analysis_tools import extract_business_fields

        def complete(_prompt: str) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "product_name": "山脊冲锋衣",
                    "sku": None,
                    "arrive_date": None,
                    "stock": None,
                    "complaint_point": None,
                    "competitor_price": None,
                    "fabric_note": None,
                },
                ensure_ascii=False,
            )

        def search(_query: str) -> str:
            raise RuntimeError("向量库还没有打开")

        payload = json.loads(extract_business_fields("商品名称：山脊冲锋衣", complete, search))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["product_name"], "山脊冲锋衣")
        self.assertIsNone(payload["sku"])

    def test_risk_prompt_includes_retrieved_rules(self):
        from agent.tools.analysis_tools import analyze_risks_and_todos

        seen = {}

        def complete(prompt: str) -> str:
            seen["prompt"] = prompt
            return '{"risk_list":[],"todo_list":[]}'

        structured = json.dumps(
            {
                "ok": True,
                "product_name": "StormShield Pro 硬壳冲锋衣",
                "sku": "SS-PRO",
                "arrive_date": None,
                "stock": "12",
                "complaint_point": None,
                "competitor_price": None,
                "fabric_note": None,
            },
            ensure_ascii=False,
        )
        analyze_risks_and_todos(structured, complete, lambda _query: "stock 小于 20：等级高")
        self.assertIn("stock 小于 20：等级高", seen["prompt"])
        self.assertIn("SS-PRO", seen["prompt"])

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
