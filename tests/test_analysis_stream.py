import json
import unittest
from unittest.mock import patch


class _Agent:
    def execute_stream(self, messages, user_id="1001"):
        yield "## 结构化信息\n山脊冲锋衣"
        yield "\n## 风险清单\n库存偏低"
        yield "\n## 待办清单\n安排补货"


SUMMARY = "## 结构化信息\n山脊冲锋衣\n## 风险清单\n库存偏低\n## 待办清单\n安排补货"


class AnalysisStreamTests(unittest.TestCase):
    def test_stream_reuses_sse_frames_and_stores_assistant_summary(self):
        from api.main import event_stream

        saved = []

        def save_analysis_messages(session_id, messages):
            saved.append((session_id, messages))
            return {"id": session_id, "messages": messages}

        def get_analysis_session(session_id):
            return {"id": 3} if session_id == 3 else None

        def create_analysis_session(title=None, messages=None):
            raise AssertionError("已有分析会话时不应新建")

        history = [{"role": "user", "content": "山脊冲锋衣，SKU SS-100，库存 12"}]
        with (
            patch("api.main.save_analysis_messages", save_analysis_messages),
            patch("api.main.get_analysis_session", get_analysis_session),
            patch("api.main.create_analysis_session", create_analysis_session),
        ):
            frames = list(event_stream(_Agent(), history, "default", "3"))

        self.assertTrue(frames[0].startswith("event: token\n"))
        self.assertTrue(frames[-1].startswith("event: done\n"))
        done = json.loads(frames[-1].split("data:", 1)[1].strip())
        self.assertEqual(done["text"], SUMMARY)
        self.assertEqual(done["session_id"], 3)
        self.assertEqual(saved[-1][0], 3)
        self.assertEqual(saved[-1][1][-1], {"role": "assistant", "content": SUMMARY})
        self.assertEqual(saved[-1][1][0], history[0])

    def test_new_chat_creates_analysis_session_then_stores_summary(self):
        from api.main import event_stream

        saved = []

        def save_analysis_messages(session_id, messages):
            saved.append((session_id, messages))
            return {"id": session_id, "messages": messages}

        def get_analysis_session(session_id):
            return None

        def create_analysis_session(title=None, messages=None):
            saved.append(("create", messages))
            return {"id": 9, "messages": messages or []}

        history = [{"role": "user", "content": "今天没有商品资料"}]
        with (
            patch("api.main.save_analysis_messages", save_analysis_messages),
            patch("api.main.get_analysis_session", get_analysis_session),
            patch("api.main.create_analysis_session", create_analysis_session),
        ):
            frames = list(event_stream(_Agent(), history, "default", None))

        done = json.loads(frames[-1].split("data:", 1)[1].strip())
        self.assertEqual(done["session_id"], 9)
        self.assertEqual(saved[0], ("create", history))
        self.assertEqual(saved[-1][1][-1]["role"], "assistant")
        self.assertIn("结构化信息", saved[-1][1][-1]["content"])
        self.assertIn("风险清单", saved[-1][1][-1]["content"])
        self.assertIn("待办清单", saved[-1][1][-1]["content"])


if __name__ == "__main__":
    unittest.main()
