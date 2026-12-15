from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from agent.tools.middleware import monitor_tool, log_before_model
from agent.tools.analysis_tools import (
    analyze_risks_and_todos,
    extract_business_fields,
    extract_business_info,
    combine_pending_clarification,
    format_product_report,
    is_extract_failure,
    parse_json_object,
    risk_and_todo_analysis,
    search_ops_knowledge,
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


def _reportable(payload: dict | None) -> bool:
    if not isinstance(payload, dict) or payload.get("ok") is False:
        return False
    products = payload.get("products")
    if isinstance(products, list) and products:
        return True
    return bool(payload.get("product_name") or payload.get("sku"))


def _catalog_reply(user_text: str) -> str:
    """模型没调用抽取工具时，品类列出全部命中，点名某一款只列出这一款。"""
    if not user_text.strip():
        return ""
    try:
        raw = extract_business_fields(
            user_text,
            lambda _prompt: '{"ok": false, "error": "insufficient", "message": "资料不足"}',
            search_ops_knowledge,
        )
        payload = parse_json_object(raw)
    except Exception:
        return ""
    if not _reportable(payload):
        return ""
    risk_payload = parse_json_object(analyze_risks_and_todos(raw, _empty_risk_model, search_ops_knowledge))
    return format_product_report(payload, risk_payload if isinstance(risk_payload, dict) else None)


def _empty_risk_model(_prompt: str) -> str:
    return '{"risk_list":[],"todo_list":[]}'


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
        combined = combine_pending_clarification(cleaned)
        if combined:
            for message in reversed(cleaned):
                if message["role"] == "user":
                    message["content"] = combined
                    break
        user_text = ""
        for message, spoken in reversed(kept):
            if message["role"] == "user":
                user_text = message["content"] if combined else (spoken or "")
                break
        executed: list[str] = []
        context = {"report": False, "user_id": str(user_id), "executed_tools": executed}
        required = {"extract_business_info"}
        extract_failed = False
        extract_payload: dict | None = None
        risk_payload: dict | None = None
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
                tool_payload = parse_json_object(_message_text(token))
                if isinstance(tool_payload, dict) and (
                    "products" in tool_payload or "product_name" in tool_payload
                ):
                    extract_payload = tool_payload
                if isinstance(tool_payload, dict) and "risk_list" in tool_payload:
                    risk_payload = tool_payload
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
            if extract_failed or not required.issubset(set(executed)) or _reportable(extract_payload):
                pending.append(text)
                continue
            if pending:
                yield "".join(pending)
                pending.clear()
            yield text

        if _reportable(extract_payload):
            yield format_product_report(extract_payload, risk_payload)
            return
        if extract_failed or "extract_business_info" not in set(executed):
            catalog_text = _catalog_reply(user_text)
            if catalog_text:
                yield catalog_text
                return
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
