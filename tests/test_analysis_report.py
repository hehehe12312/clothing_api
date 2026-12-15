import unittest

from pypdf import PdfReader
from io import BytesIO

from api.analysis_report import build_analysis_pdf, report_filename, report_sections


SAMPLE = """## 结构化信息
- 商品名称：南面冲锋衣、东面冲锋衣、西面冲锋衣
- 竞品价：北面 1599、北面 1299、北面 999
## 风险清单
- 客诉风险（中）：东面冲锋衣（DM-01）投诉点为袖口易进水，存在客诉风险
- 客诉风险（中）：南面冲锋衣（NM-01）投诉点为拉链易卡，存在客诉风险
- 库存风险（中）：南面冲锋衣（NM-01）库存仅12，为三款中最低，存在库存不足风险
## 待办清单
- 跟进东面冲锋衣（DM-01）袖口易进水问题，核实并处理客诉（优先级：中）
- 跟进南面冲锋衣（NM-01）拉链易卡问题，核实并处理客诉（优先级：中）
- 关注南面冲锋衣（NM-01）库存（12），评估补货需求（优先级：中）
"""


class AnalysisReportTests(unittest.TestCase):
    def test_sections_keep_three_headings(self):
        sections = report_sections(SAMPLE)
        self.assertEqual([name for name, _body in sections], ["结构化信息", "风险清单", "待办清单"])
        self.assertIn("南面冲锋衣", sections[0][1])
        self.assertIn("袖口易进水", sections[1][1])

    def test_filename_drops_path_characters(self):
        self.assertEqual(report_filename("冲锋衣/分析"), "冲锋衣 分析.pdf")
        self.assertEqual(report_filename("   "), "分析报告.pdf")

    def test_pdf_includes_title_and_products(self):
        data = build_analysis_pdf("冲锋衣", SAMPLE)
        self.assertTrue(data.startswith(b"%PDF"))
        text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages)
        self.assertIn("冲锋衣", text)
        self.assertIn("字段", text)
        self.assertIn("内容", text)
        self.assertIn("商品名称", text)
        self.assertIn("南面冲锋衣、东面冲锋衣、西面冲锋衣", text)
        self.assertIn("北面 1599、北面 1299、北面 999", text)
        self.assertIn("到货日期", text)
        self.assertIn("未提供", text)
        self.assertIn("风险清单", text)
        self.assertIn("待办清单", text)
        self.assertIn("客诉风险（中）：东面冲锋衣（DM-01）投诉点为袖口易进水，存在客诉风险", text)
        self.assertIn("跟进南面冲锋衣（NM-01）拉链易卡问题，核实并处理客诉（优先级：中）", text)
        self.assertIn("关注南面冲锋衣（NM-01）库存（12），评估补货需求（优先级：中）", text)

    def test_confirm_line_is_its_own_section(self):
        content = "需要确认：这条竞品价对应哪一款？东面冲锋衣，还是西面冲锋衣？\n\n" + SAMPLE
        sections = report_sections(content)
        self.assertEqual(sections[0][0], "需要确认")
        self.assertIn("东面冲锋衣", sections[0][1])
        self.assertEqual([name for name, _body in sections[1:]], ["结构化信息", "风险清单", "待办清单"])

    def test_empty_content_is_rejected(self):
        with self.assertRaises(ValueError):
            build_analysis_pdf("冲锋衣", "   ")


if __name__ == "__main__":
    unittest.main()
