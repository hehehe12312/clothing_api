import json
import re

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from utils.logger_handler import logger

FIELDS = (
    "product_name",
    "sku",
    "arrive_date",
    "stock",
    "complaint_point",
    "competitor_price",
    "fabric_note",
)
_ALIASES = {
    "product_name": ("product_name", "商品名称", "商品名"),
    "sku": ("sku", "SKU"),
    "arrive_date": ("arrive_date", "到货日期", "到货时间"),
    "stock": ("stock", "库存"),
    "complaint_point": ("complaint_point", "投诉点", "客诉"),
    "competitor_price": ("competitor_price", "竞品价", "竞品价格"),
    "fabric_note": ("fabric_note", "面料说明", "面料"),
}
_INSUFFICIENT = "资料不足"


def _marker(error: str) -> str:
    return json.dumps({"ok": False, "error": error, "message": _INSUFFICIENT}, ensure_ascii=False)


def parse_json_object(text: str) -> dict | None:
    raw = (text or "").strip()
    if not raw:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        raw = fenced.group(1).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    snippet = re.sub(r",\s*([}\]])", r"\1", raw[start : end + 1])
    try:
        data = json.loads(snippet)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def is_extract_failure(payload: str) -> bool:
    data = parse_json_object(payload)
    if isinstance(data, dict):
        return data.get("ok") is False
    return _INSUFFICIENT in (payload or "")


def _as_text(value) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    elif isinstance(value, (int, float)):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip()
    else:
        return None
    return text or None


def _appears(value: str, source: str) -> bool:
    folded_source = re.sub(r"\s+", "", source).casefold()
    folded_value = re.sub(r"\s+", "", value).casefold()
    return bool(folded_value) and folded_value in folded_source


def _pick(data: dict, key: str):
    for alias in _ALIASES[key]:
        if alias in data:
            return data[alias]
    return None


def _model_text(result) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, list):
        content = "".join(str(part) for part in content)
    return str(content or "")


def _complete_with_model(prompt: str) -> str:
    from model.factory import get_chat_model

    return _model_text(get_chat_model().bind(temperature=0).invoke(prompt))


def _extract_prompt(text: str) -> str:
    return (
        "只根据下面的运营原文提取字段，输出一个 JSON 对象，不要输出其他文字。\n"
        "字段只能是 product_name、sku、arrive_date、stock、complaint_point、competitor_price、fabric_note。\n"
        "原文里没有写明的字段必须为 null。禁止编造、禁止推测、禁止把原文没有的数字或名称补进去。\n"
        "原文没有足够商品运营信息时，只输出"
        ' {"ok": false, "error": "insufficient", "message": "资料不足"}。\n'
        "能抽到至少一项时，输出"
        ' {"ok": true, "product_name": null, "sku": null, "arrive_date": null, '
        '"stock": null, "complaint_point": null, "competitor_price": null, "fabric_note": null}，'
        "并把原文中明确出现的值填进对应字段，值必须是原文里的连续文字。\n\n"
        f"原文：\n{text}"
    )


def extract_business_fields(text: str, complete) -> str:
    source = (text or "").strip()
    if not source:
        return _marker("insufficient")
    raw = complete(_extract_prompt(source))
    data = parse_json_object(_model_text(raw))
    if data is None:
        logger.warning("[extract_business_info] JSON 解析失败")
        return _marker("parse_failed")
    if data.get("ok") is False:
        return _marker("insufficient")
    fields = {}
    for key in FIELDS:
        value = _as_text(_pick(data, key))
        fields[key] = value if value and _appears(value, source) else None
    if not any(fields.values()):
        return _marker("insufficient")
    return json.dumps({"ok": True, **fields}, ensure_ascii=False)


def _risk_prompt(structured: str) -> str:
    return (
        "根据下面已经抽取好的商品运营 JSON 做风险和待办分析。只输出一个 JSON 对象。\n"
        '格式：{"risk_list":[{"type":"","level":"","reason":""}],'
        '"todo_list":[{"content":"","priority":""}]}\n'
        "type、level、reason、content、priority 都必须有内容，缺任何一项就不要输出该条。\n"
        "只能依据 JSON 里非 null 的字段下结论。没有依据就输出空数组，禁止编造原文里不存在的事实。\n"
        "level 和 priority 只用高、中、低。\n\n"
        f"结构化数据：\n{structured}"
    )


def _named_items(items, spec: tuple[tuple[str, tuple[str, ...]], ...]) -> list[dict]:
    if not isinstance(items, list):
        return []
    kept = []
    for item in items:
        if not isinstance(item, dict):
            continue
        row = {}
        for field, aliases in spec:
            value = None
            for alias in aliases:
                if alias in item:
                    value = _as_text(item.get(alias))
                    break
            if not value:
                row = None
                break
            row[field] = value
        if row:
            kept.append(row)
    return kept


def analyze_risks_and_todos(structured: str, complete) -> str:
    data = parse_json_object(structured)
    if not isinstance(data, dict) or data.get("ok") is not True:
        return _marker("insufficient")
    raw = complete(_risk_prompt(structured))
    parsed = parse_json_object(_model_text(raw))
    if parsed is None:
        logger.warning("[risk_and_todo_analysis] JSON 解析失败")
        return json.dumps(
            {"ok": False, "error": "parse_failed", "message": "风险待办解析失败"},
            ensure_ascii=False,
        )
    return json.dumps(
        {
            "risk_list": _named_items(
                parsed.get("risk_list"),
                (
                    ("type", ("type", "类型")),
                    ("level", ("level", "等级")),
                    ("reason", ("reason", "原因")),
                ),
            ),
            "todo_list": _named_items(
                parsed.get("todo_list"),
                (
                    ("content", ("content", "内容")),
                    ("priority", ("priority", "优先级")),
                ),
            ),
        },
        ensure_ascii=False,
    )


@tool(
    description=(
        "从原始零散运营文本抽取商品名称、sku、到货日期、库存、投诉点、竞品价、面料说明。"
        "只接收原文。信息不足或 JSON 解析失败时返回失败标记，禁止编造。"
    )
)
def extract_business_info(text: str, runtime: ToolRuntime) -> str:
    """抽取商品运营字段。必须先于风险待办工具单独调用。"""
    result = extract_business_fields(text, _complete_with_model)
    context = getattr(runtime, "context", None)
    if isinstance(context, dict):
        context["extract_failed"] = is_extract_failure(result)
    return result


@tool(
    description=(
        "根据 extract_business_info 成功返回的结构化 JSON，单独生成风险清单和待办清单。"
        "不要接收原始运营文本。抽取失败时不要调用。"
    )
)
def risk_and_todo_analysis(structured_data: str) -> str:
    """基于已抽取的结构化数据生成风险和待办。不能代替抽取工具。"""
    return analyze_risks_and_todos(structured_data, _complete_with_model)
