from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from agent.tools.middleware import monitor_tool, log_before_model
from agent.tools.analysis_tools import (
    extract_business_info,
    is_extract_failure,
    risk_and_todo_analysis,
)
from model.factory import chat_model
from utils.prompt_loader import load_analysis_prompt
from utils.config_handler import memory_conf

# 原客服问答已停用，不再注册 RAG、天气和用户记忆工具：
# from agent.tools.agent_tools import (
#     rag_summarize,
#     get_weather,
#     save_user_memory,
#     recall_user_memory,
# )
# _RAG_MARKERS = ("尺码", "身高", "体重", "推荐", "冲锋", "防晒", ...)
# def required_tools_for(text): 需要店铺资料或天气时强制 rag_summarize / get_weather

MAX_TOOL_CALLS = 5
_LIMIT_REPLY = "本轮查询已经达到上限，请换个说法再问一次。"
_INSUFFICIENT_REPLY = "资料不足"
ANALYSIS_TOOLS = [extract_business_info, risk_and_todo_analysis]


def _message_text(token) -> str:
    content = getattr(token, "content", "")
    if isinstance(content, list):
        return "".join(str(part) for part in content)
    return str(content or "")


class ReactAgent(object):
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_analysis_prompt(),
            tools=ANALYSIS_TOOLS,
            # 原客服工具列表：
            # tools=[rag_summarize, get_weather, save_user_memory, recall_user_memory],
            middleware=[
                monitor_tool,
                log_before_model,
                ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="end"),
            ],
        )
        self.max_history = int(memory_conf.get("max_history_messages", 20))

    def execute_stream(self, messages, user_id: str = "1001"):
        """Yield 模型 token 增量。messages: [{"role": "user"|"assistant", "content": "..."}, ...]"""
        # 只把 user/assistant 文本消息交给模型，并截断过长历史
        kept = []
        for item in messages:
            role = item.get("role")
            content = item.get("content") if isinstance(item.get("content"), str) else ""
            description = item.get("imageDescription") if isinstance(item.get("imageDescription"), str) else ""
            spoken = content.strip()
            description = description.strip()
            if role not in ("user", "assistant") or not (spoken or description):
                continue
            model_content = spoken
            if role == "user" and description:
                model_content = f"{spoken}\n\n这张图片里看到的内容：\n{description}".strip()
            kept.append(({"role": role, "content": model_content}, spoken if role == "user" else None))
        if self.max_history > 0:
            kept = kept[-self.max_history:]
        cleaned = [message for message, _spoken in kept]
        executed: list[str] = []
        context = {"report": False, "user_id": str(user_id), "executed_tools": executed}
        required = {"extract_business_info"}
        extract_failed = False
        pending: list[str] = []
        limit_hit = False

        for token, metadata in self.agent.stream(
            {"messages": cleaned},
            stream_mode="messages",
            context=context,
        ):
            if metadata.get("langgraph_node") == "tools":
                # 只根据抽取工具的结果决定是否继续。风险工具自己的失败标记不能当成资料不足。
                seen_extract = "extract_business_info" in executed
                seen_risk = "risk_and_todo_analysis" in executed
                if seen_extract and not seen_risk:
                    if context.get("extract_failed") or is_extract_failure(_message_text(token)):
                        extract_failed = True
                if seen_extract and not context.get("extract_failed"):
                    required.add("risk_and_todo_analysis")
                pending.clear()
                continue
            if getattr(token, "type", None) not in ("ai", "AIMessageChunk"):
                continue
            text = token.text
            if not text:
                continue
            if "call limit reached" in text:
                limit_hit = True
                pending.clear()
                continue
            if extract_failed or not required.issubset(set(executed)):
                pending.append(text)
                continue
            if pending:
                yield "".join(pending)
                pending.clear()
            yield text

        if extract_failed or "extract_business_info" not in set(executed):
            yield _INSUFFICIENT_REPLY
            return
        if limit_hit or not required.issubset(set(executed)):
            yield _LIMIT_REPLY
            return
        if pending:
            yield "".join(pending)


if __name__ == "__main__":
    from model.factory import get_chat_model
    # 客服 RAG 已停用：
    # from model.factory import get_embed_model
    # from agent.tools.agent_tools import init_knowledge, sync_documents

    get_chat_model()
    # get_embed_model()
    # init_knowledge()
    # sync_documents()
    agent = ReactAgent()
    demo_messages = [
        {"role": "user", "content": "山脊冲锋衣 SKU SS-100，库存 12，竞品价 399"},
    ]
    for chunk in agent.execute_stream(demo_messages, user_id="default"):
        print(chunk, end="", flush=True)
