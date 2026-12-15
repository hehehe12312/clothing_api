import json
import re
from datetime import date

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from utils.logger_handler import logger

FIELDS = (
    "product_name",
    "sku",
    "arrive_date",
    "stock",
    "complaint_point",
    "price",
    "competitor_price",
    "fabric_note",
)
_ALIASES = {
    "product_name": ("product_name", "商品名称", "商品名"),
    "sku": ("sku", "SKU"),
    "arrive_date": ("arrive_date", "到货日期", "到货时间"),
    "stock": ("stock", "库存"),
    "complaint_point": ("complaint_point", "投诉点", "客诉"),
    "price": ("price", "价钱", "售价", "价格"),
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


_OPS_LINE = re.compile(
    r"^(?:[-*]\s*)?(商品名称|sku|arrive_date|到货日期|stock|库存|complaint_point|投诉点|客诉|price|价钱|售价|价格|competitor_price|竞品价|竞品价格|fabric_note|面料说明|面料)\s*[:：]\s*(.+)$",
    re.IGNORECASE,
)
_OPS_KEYS = {
    "商品名称": "product_name",
    "sku": "sku",
    "arrive_date": "arrive_date",
    "到货日期": "arrive_date",
    "stock": "stock",
    "库存": "stock",
    "complaint_point": "complaint_point",
    "投诉点": "complaint_point",
    "客诉": "complaint_point",
    "price": "price",
    "价钱": "price",
    "售价": "price",
    "价格": "price",
    "competitor_price": "competitor_price",
    "竞品价": "competitor_price",
    "竞品价格": "competitor_price",
    "fabric_note": "fabric_note",
    "面料说明": "fabric_note",
    "面料": "fabric_note",
}


def search_ops_knowledge(query: str) -> str:
    """检索运营知识库。库没打开或检索失败时返回空字符串。"""
    try:
        from agent.tools import agent_tools

        store = agent_tools.vector_store
        if store is None:
            return ""
        docs = store.vector_store.similarity_search(query, k=4)
    except Exception as exc:
        logger.warning(f"[analysis] 知识库检索失败: {exc}")
        return ""
    parts = []
    for doc in docs:
        text = getattr(doc, "page_content", "")
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts)


def parse_ops_records(context: str) -> list[dict[str, str]]:
    records = []
    for chunk in re.split(r"\n\s*\n", context or ""):
        row: dict[str, str] = {}
        for line in chunk.splitlines():
            matched = _OPS_LINE.match(line.strip())
            if not matched:
                continue
            label = matched.group(1)
            key = _OPS_KEYS.get(label) or _OPS_KEYS.get(label.casefold())
            if not key:
                continue
            row[key] = matched.group(2).strip()
        if row.get("product_name") or row.get("sku"):
            records.append(row)
    return records


def _model_token(product_name: str) -> str:
    return re.split(r"[\u4e00-\u9fff]", product_name, maxsplit=1)[0].strip()


def _brand(product_name: str) -> str:
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", product_name or ""))
    for category in ("冲锋衣", "防晒衣"):
        if cjk.endswith(category) and len(cjk) > len(category):
            return cjk[: -len(category)]
    return ""


def _specific_match(record: dict[str, str], source: str) -> bool:
    name = record.get("product_name") or ""
    sku = record.get("sku") or ""
    model = _model_token(name)
    brand = _brand(name)
    return bool(
        (name and _appears(name, source))
        or (sku and _appears(sku, source))
        or (model and _appears(model, source))
        or (len(brand) >= 2 and _appears(brand, source))
    )


def _standalone(fragment: str, source: str) -> bool:
    for found in re.finditer(re.escape(fragment), source):
        before = source[found.start() - 1] if found.start() else ""
        if not before or not re.match(r"[\u4e00-\u9fff]", before):
            return True
    return False


def _category_match(record: dict[str, str], source: str) -> bool:
    name = record.get("product_name") or ""
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", name))
    if len(cjk) < 3:
        return False
    for size in range(len(cjk), 2, -1):
        for index in range(0, len(cjk) - size + 1):
            fragment = cjk[index : index + size]
            if _standalone(fragment, source):
                return True
    return False


def _dedupe_records(records: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    unique = []
    for record in records:
        key = (record.get("sku") or record.get("product_name") or "").casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return unique


def matched_ops_records(source: str, records: list[dict[str, str]]) -> list[dict[str, str]]:
    records = _dedupe_records(records)
    specific = [record for record in records if _specific_match(record, source)]
    if specific:
        return specific
    return [record for record in records if _category_match(record, source)]


def matched_ops_record(source: str, records: list[dict[str, str]]) -> dict[str, str] | None:
    matched = matched_ops_records(source, records)
    if len(matched) == 1:
        return matched[0]
    return None


def load_ops_catalog() -> list[dict[str, str]]:
    try:
        from utils.config_handler import chroma_conf
        from utils.file_handler import listdir_with_allowed_type
        from utils.path_tools import get_abs_path

        records: list[dict[str, str]] = []
        folder = get_abs_path(chroma_conf["data_path"])
        for path in listdir_with_allowed_type(folder, ("txt",)):
            with open(path, encoding="utf-8") as handle:
                records.extend(parse_ops_records(handle.read()))
        return _dedupe_records(records)
    except Exception as exc:
        logger.warning(f"[analysis] 读取运营资料失败: {exc}")
        return []


def _lookup_context(query: str, search) -> str:
    if search is None:
        return ""
    try:
        return search(query) or ""
    except Exception as exc:
        logger.warning(f"[analysis] 知识库检索失败: {exc}")
        return ""


def _apply_ops_record(fields: dict[str, str | None], record: dict[str, str]) -> None:
    for key in FIELDS:
        if fields.get(key):
            continue
        value = _as_text(record.get(key))
        if value:
            fields[key] = value


def _extract_prompt(text: str) -> str:
    return (
        "只根据下面的运营原文提取字段，输出一个 JSON 对象，不要输出其他文字。\n"
        "字段只能是 product_name、sku、arrive_date、stock、complaint_point、price、competitor_price、fabric_note。\n"
        "原文里没有写明的字段必须为 null。禁止编造、禁止推测、禁止把原文没有的数字或名称补进去。\n"
        "原文没有足够商品运营信息时，只输出"
        ' {"ok": false, "error": "insufficient", "message": "资料不足"}。\n'
        "能抽到至少一项时，输出"
        ' {"ok": true, "product_name": null, "sku": null, "arrive_date": null, '
        '"stock": null, "complaint_point": null, "price": null, "competitor_price": null, "fabric_note": null}，'
        "并把原文中明确出现的值填进对应字段，值必须是原文里的连续文字。\n\n"
        f"原文：\n{text}"
    )


def _fields_from_source(data: dict, source: str) -> dict[str, str | None]:
    fields: dict[str, str | None] = {}
    for key in FIELDS:
        value = _as_text(_pick(data, key))
        fields[key] = value if value and _appears(value, source) else None
    return fields


def _catalog_for(source: str, context: str) -> list[dict[str, str]]:
    return _dedupe_records([*load_ops_catalog(), *parse_ops_records(context)])


_CONCRETE_FIELDS = (
    "sku",
    "arrive_date",
    "stock",
    "complaint_point",
    "price",
    "competitor_price",
    "fabric_note",
)


def _source_carries_facts(fields: dict[str, str | None], matched: list[dict[str, str]]) -> bool:
    """原文里的具体字段优先出表。仅有「冲锋衣」这类品类碎片时仍走资料库。"""
    if any(fields.get(key) for key in _CONCRETE_FIELDS):
        return True
    name = fields.get("product_name")
    if not name:
        return False
    return not any(
        name != (record.get("product_name") or "") and name in (record.get("product_name") or "")
        for record in matched
    )


def _arrived_today(source: str) -> str | None:
    if re.search(r"已到货|已经到货|今日到货|今天到货|到货了|已到仓|到仓了", source or ""):
        return date.today().isoformat()
    return None


def _received_fields(source: str, source_fields: dict[str, str | None]) -> dict[str, str | None]:
    received = dict(source_fields)
    stated = _as_text(received.get("arrive_date"))
    today = _arrived_today(source)
    if today and not (stated and re.search(r"\d", stated)):
        received["arrive_date"] = today
    return received


def _same_fact(field: str, catalog: str, received: str) -> bool:
    left = re.sub(r"\s+", "", catalog)
    right = re.sub(r"\s+", "", received)
    if left == right:
        return True
    if field in ("stock", "price"):
        left_digits = re.sub(r"\D", "", left)
        right_digits = re.sub(r"\D", "", right)
        return bool(left_digits) and left_digits == right_digits
    return False


def _catalog_only(record: dict[str, str]) -> dict[str, str | None]:
    fields = {key: None for key in FIELDS}
    _apply_ops_record(fields, record)
    return fields


def _apply_received(fields: dict[str, str | None], received: dict[str, str | None]) -> list[dict[str, str]]:
    """用收到的值改表格，并记下每一处改动。相同的值不记。"""
    changes = []
    product_name = _as_text(fields.get("product_name")) or ""
    for key, label in _FIELD_LABELS:
        if key == "product_name":
            continue
        incoming = _as_text(received.get(key))
        if not incoming:
            continue
        current = _as_text(fields.get(key))
        if current and _same_fact(key, current, incoming):
            continue
        fields[key] = incoming
        changes.append(
            {
                "field": key,
                "label": label,
                "product_name": product_name,
                "before": current or "未提供",
                "after": incoming,
            }
        )
    return changes


def _choice(names: list[str]) -> str:
    if len(names) >= 2:
        return f"{'、'.join(names[:-1])}，还是{names[-1]}"
    return names[0] if names else "哪一款"


def _unassigned_fields(products: list[dict], received: dict[str, str | None]) -> list[str]:
    pending = []
    for key, _label in _FIELD_LABELS:
        if key == "product_name":
            continue
        incoming = _as_text(received.get(key))
        if not incoming:
            continue
        current_values = [
            value for value in (_as_text(item.get(key)) for item in products) if value
        ]
        if current_values and all(_same_fact(key, value, incoming) for value in current_values):
            continue
        pending.append(key)
    return pending


def _clarify_question(products: list[dict], pending: list[str]) -> str:
    names = [_as_text(item.get("product_name")) or "" for item in products]
    names = [name for name in names if name]
    choice = _choice(names)
    if pending == ["competitor_price"]:
        return f"这条竞品价对应哪一款？{choice}？确认前不写入竞品价。"
    return f"这些信息对应哪一款？{choice}？确认前不改表。"


def _result_from_matches(
    source: str,
    context: str,
    source_fields: dict[str, str | None],
) -> str | None:
    matched = matched_ops_records(source, _catalog_for(source, context))
    if not matched:
        return None
    received = _received_fields(source, source_fields)
    if len(matched) == 1:
        fields = _catalog_only(matched[0])
        if not any(fields.values()):
            return None
        changes = _apply_received(fields, received)
        payload = {"ok": True, **fields}
        if changes:
            payload["changes"] = changes
        return json.dumps(payload, ensure_ascii=False)
    products = []
    for record in matched:
        fields = _catalog_only(record)
        if any(fields.values()):
            products.append(fields)
    if not products:
        return None
    payload = {"ok": True, "products": products}
    pending = _unassigned_fields(products, received) if _source_carries_facts(received, matched) else []
    if pending:
        payload["clarify"] = {"question": _clarify_question(products, pending), "fields": pending}
    return json.dumps(payload, ensure_ascii=False)


def _names_only_one_product(text: str) -> bool:
    matched = matched_ops_records(text, load_ops_catalog())
    if len(matched) != 1 or not _specific_match(matched[0], text):
        return False
    record = matched[0]
    leftover = text
    for token in (
        record.get("product_name") or "",
        record.get("sku") or "",
        _model_token(record.get("product_name") or ""),
        _brand(record.get("product_name") or ""),
    ):
        if token:
            leftover = leftover.replace(token, "")
    leftover = re.sub(r"[\s，,。！？、：:的款]+", "", leftover)
    return leftover == ""


def combine_pending_clarification(messages: list[dict]) -> str | None:
    """上一条在追问是哪一款，这一条只点了名时，把两段原文拼在一起再抽取。"""
    kept = [
        item
        for item in messages
        if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str) and item.get("content").strip()
    ]
    if len(kept) < 3:
        return None
    latest, previous_assistant, previous_user = kept[-1], kept[-2], kept[-3]
    if latest.get("role") != "user" or previous_assistant.get("role") != "assistant" or previous_user.get("role") != "user":
        return None
    if "需要确认：" not in previous_assistant.get("content", ""):
        return None
    latest_text = latest["content"].strip()
    prior = previous_user["content"].strip()
    if not prior or not _names_only_one_product(latest_text):
        return None
    return f"{prior}\n{latest_text}"


def extract_business_fields(text: str, complete, search=None) -> str:
    source = (text or "").strip()
    if not source:
        return _marker("insufficient")
    context = _lookup_context(source, search)
    raw = complete(_extract_prompt(source))
    data = parse_json_object(_model_text(raw))
    if data is None or data.get("ok") is False:
        filled = _result_from_matches(source, context, {key: None for key in FIELDS})
        if filled:
            return filled
        if data is None:
            logger.warning("[extract_business_info] JSON 解析失败")
            return _marker("parse_failed")
        return _marker("insufficient")
    filled = _result_from_matches(source, context, _fields_from_source(data, source))
    if filled:
        return filled
    fields = _fields_from_source(data, source)
    if not any(fields.values()):
        return _marker("insufficient")
    return json.dumps({"ok": True, **fields}, ensure_ascii=False)


_FIELD_LABELS = (
    ("product_name", "商品名称"),
    ("sku", "SKU"),
    ("arrive_date", "到货日期"),
    ("stock", "库存"),
    ("complaint_point", "投诉点"),
    ("price", "价钱"),
    ("competitor_price", "竞品价"),
    ("fabric_note", "面料说明"),
)


def _with_yuan(value: str) -> str:
    text = value.strip()
    if not text or text == "未提供" or text.endswith("元"):
        return text
    return f"{text}元"


def _clarify(extract_payload: dict) -> dict:
    clarify = extract_payload.get("clarify")
    return clarify if isinstance(clarify, dict) else {}


def _change_todos(extract_payload: dict) -> list[dict]:
    raw = extract_payload.get("changes")
    if not isinstance(raw, list):
        return []
    todos = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        label = _as_text(item.get("label"))
        after = _as_text(item.get("after"))
        if not label or not after:
            continue
        before = _as_text(item.get("before")) or "未提供"
        if item.get("field") in ("price", "competitor_price"):
            before = _with_yuan(before)
            after = _with_yuan(after)
        product = _as_text(item.get("product_name")) or "该商品"
        todos.append(
            {
                "content": f"已更新{product}{label}：由{before}改为{after}",
                "priority": "中",
            }
        )
    return todos


def format_product_report(extract_payload: dict, risk_payload: dict | None = None) -> str:
    products = extract_payload.get("products")
    if not isinstance(products, list) or not products:
        products = [{key: extract_payload.get(key) for key, _label in _FIELD_LABELS}]
    clarify = _clarify(extract_payload)
    question = _as_text(clarify.get("question")) or ""
    hide_competitor = "competitor_price" in (clarify.get("fields") or [])
    lines = []
    if question:
        lines.extend([f"需要确认：{question}", ""])
    lines.append("## 结构化信息")
    usable = [product for product in products if isinstance(product, dict)]
    for key, label in _FIELD_LABELS:
        if key == "competitor_price" and hide_competitor:
            lines.append(f"- {label}：未提供")
            continue
        values = [_as_text(product.get(key)) or "未提供" for product in usable]
        if key in ("price", "competitor_price"):
            values = [_with_yuan(value) for value in values]
        if values:
            lines.append(f"- {label}：{'、'.join(values)}")
    lines.extend(["", "## 风险清单"])
    risks = (risk_payload or {}).get("risk_list") if isinstance(risk_payload, dict) else None
    if not isinstance(risks, list) or not risks:
        lines.append("无")
    else:
        for item in risks:
            if not isinstance(item, dict):
                continue
            lines.append(f"- {item.get('type', '')}（{item.get('level', '')}）：{item.get('reason', '')}")
    lines.extend(["", "## 待办清单"])
    todos = _change_todos(extract_payload)
    extra_todos = (risk_payload or {}).get("todo_list") if isinstance(risk_payload, dict) else None
    if isinstance(extra_todos, list):
        todos.extend(item for item in extra_todos if isinstance(item, dict))
    if not todos:
        lines.append("无")
    else:
        for item in todos:
            lines.append(f"- {item.get('content', '')}（优先级：{item.get('priority', '')}）")
    return "\n".join(lines).strip()


def _risk_prompt(structured: str, knowledge: str = "") -> str:
    reference = ""
    if knowledge.strip():
        reference = f"\n可参考的知识库资料（没有写到的事实不要编造）：\n{knowledge.strip()}\n"
    return (
        "根据下面已经抽取好的商品运营 JSON 做风险和待办分析。只输出一个 JSON 对象。\n"
        '格式：{"risk_list":[{"type":"","level":"","reason":""}],'
        '"todo_list":[{"content":"","priority":""}]}\n'
        "type、level、reason、content、priority 都必须有内容，缺任何一项就不要输出该条。\n"
        "只能依据 JSON 里非 null 的字段，以及知识库里明确写出的规则下结论。"
        "没有依据就输出空数组，禁止编造原文和知识库里不存在的事实。"
        "changes 里的改表记录由系统写入待办，不要再输出已更新。\n"
        "level 和 priority 只用高、中、低。\n"
        f"{reference}\n"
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


def analyze_risks_and_todos(structured: str, complete, search=None) -> str:
    data = parse_json_object(structured)
    if not isinstance(data, dict) or data.get("ok") is not True:
        return _marker("insufficient")
    query = " ".join(
        part
        for part in (_as_text(data.get("product_name")), _as_text(data.get("sku")))
        if part
    )
    knowledge = _lookup_context(query or structured, search)
    raw = complete(_risk_prompt(structured, knowledge))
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
        "从原始零散运营文本抽取商品名称、sku、到货日期、库存、投诉点、价钱、竞品价、面料说明。"
        "只接收原文。信息不足或 JSON 解析失败时返回失败标记，禁止编造。"
    )
)
def extract_business_info(text: str, runtime: ToolRuntime) -> str:
    """抽取商品运营字段。必须先于风险待办工具单独调用。"""
    result = extract_business_fields(text, _complete_with_model, search_ops_knowledge)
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
    return analyze_risks_and_todos(structured_data, _complete_with_model, search_ops_knowledge)
