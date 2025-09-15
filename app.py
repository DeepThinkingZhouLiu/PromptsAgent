import asyncio
import json
import gradio as gr
import threading
import html
from dotenv import load_dotenv
import os


from memory_service import Memory
from prompt_agent import PromptAgent, OutputFormat, OutputFormatRegistry


# ---------- Helper: run coroutine in sync ----------
def run_async(coro):
    """Run an async coroutine in a fresh event loop (for Gradio sync handlers)."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # In environments where an event loop is already running (e.g. Jupyter),
            # use asyncio.run to avoid nested loops
            return asyncio.run(coro)
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ---------- Core agent & config ----------
memory = Memory()
_AGENT_LOCK = threading.RLock()
GLOBAL_AGENT: PromptAgent | None = None
MAX_PARAMS = 10
FMT_MAX_PARAMS = 10

def _get_agent() -> tuple[PromptAgent | None, str | None]:
    with _AGENT_LOCK:
        if GLOBAL_AGENT is None:
            return None, "请先在顶部填写并应用 API Key、Base URL 与 Model Name"
        return GLOBAL_AGENT, None


def _parse_arguments(arguments_json: str) -> tuple[dict, str | None]:
    """将 JSON 文本解析为 dict，失败返回错误信息。"""
    try:
        arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        if not isinstance(arguments, dict):
            return {}, "参数需为 JSON 对象，如 {\"key\": \"描述\"}"
        return arguments, None
    except Exception as exc:
        return {}, f"参数 JSON 解析失败: {exc}"

def _kv_rows_to_dict(rows) -> tuple[dict, str | None]:
    """将 Dataframe 的 KV 行转换为 dict。允许 rows 为 list[list] 或 list[dict]。"""
    result: dict[str, str] = {}
    if rows is None:
        return result, None
    try:
        for row in rows:
            if not row:
                continue
            if isinstance(row, dict):
                key = str(row.get("Key") or row.get("key") or "").strip()
                value = row.get("Value") if ("Value" in row or "value" in row) else row.get("value")
            else:
                key = str(row[0]).strip() if len(row) > 0 and row[0] is not None else ""
                value = row[1] if len(row) > 1 else ""
            if not key:
                continue
            result[key] = "" if value is None else str(value)
        return result, None
    except Exception as exc:
        return {}, f"参数表解析失败: {exc}"

def _resolve_output_format(selection: str, custom_text: str) -> str:
    sel = (selection or "").strip()
    extra = (custom_text or "").strip()
    if sel == "其他":
        # 自定义格式由输入框提供
        return extra or "text"
    # 非“其他”时，将补充说明拼接在格式说明后
    if extra:
        return f"{sel}（{extra}）" if sel else extra
    return sel or "text"

def _dict_to_inline_text(d: dict) -> str:
    if not d:
        return ""
    try:
        return "；".join([f"{k}:{v}" for k, v in d.items()])
    except Exception:
        return str(d)

def _build_chat_pairs():
    """从内存中构造 (user, assistant) 聊天对话对列表。"""
    sid = memory.get_session_id("prompt_agent_test")
    hist = memory.get_history(sid)
    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None
    for m in hist:
        role = m.get("role")
        content = m.get("content", "")
        content = html.escape(content)
        if role == "user":
            if pending_user is None:
                pending_user = content
            else:
                pairs.append((pending_user, ""))
                pending_user = content
        elif role == "assistant":
            if pending_user is None:
                pairs.append(("", content))
            else:
                pairs.append((pending_user, content))
                pending_user = None
        else:
            continue
    if pending_user is not None:
        pairs.append((pending_user, ""))
    return pairs

def get_raw_history(session_name: str):
    """按 session 名称（session_key）返回内存中的原始历史 JSON 文本。"""
    session_name = (session_name or "").strip()
    if not session_name:
        return json.dumps({"error": "请输入 session 名称"}, ensure_ascii=False, indent=2)
    sid = memory.get_session_id(session_name)
    hist = memory.get_history(sid)
    return json.dumps(hist, ensure_ascii=False, indent=2)

# ---------- Multi-turn chat for generation ----------
def _render_fields(lines_dict: dict) -> str:
    if not lines_dict:
        return ""
    return "\n".join([f"- {k}: {v}" for k, v in lines_dict.items()])


def start_generation_chat(task_description, *args):
    """开始一次多轮生成，返回 prompt/raw/question。
    期望 inputs: [task_description] + keys[MAX] + values[MAX] + [param_count, output_select, output_other, example, state]
    """
    keys = list(args[0:MAX_PARAMS])
    values = list(args[MAX_PARAMS:2*MAX_PARAMS])
    param_count = args[2*MAX_PARAMS]
    output_format_select = args[2*MAX_PARAMS + 1]
    fmt_name_custom = args[2*MAX_PARAMS + 2]
    fmt_offset = 2*MAX_PARAMS + 3
    fmt_keys = list(args[fmt_offset:fmt_offset + FMT_MAX_PARAMS])
    fmt_values = list(args[fmt_offset + FMT_MAX_PARAMS:fmt_offset + 2*FMT_MAX_PARAMS])
    fmt_count = args[fmt_offset + 2*FMT_MAX_PARAMS]
    fmt_custom_text = args[fmt_offset + 2*FMT_MAX_PARAMS + 1]
    example = args[fmt_offset + 2*FMT_MAX_PARAMS + 2]
    state = args[fmt_offset + 2*FMT_MAX_PARAMS + 3]

    arguments = {}
    try:
        count = int(param_count or 0)
    except Exception:
        count = 0
    for i in range(min(count, MAX_PARAMS)):
        k = (keys[i] or "").strip() if i < len(keys) else ""
        v = values[i] if i < len(values) else ""
        if k:
            arguments[k] = "" if v is None else str(v)

    # 组装格式字段 KV（仅 JSON/XML 使用）
    fmt_kv: dict[str, str] = {}
    try:
        fcnt = int(fmt_count or 0)
    except Exception:
        fcnt = 0
    for i in range(min(fcnt, FMT_MAX_PARAMS)):
        fk = (fmt_keys[i] or "").strip() if i < len(fmt_keys) else ""
        fv = fmt_values[i] if i < len(fmt_values) else ""
        if fk:
            fmt_kv[fk] = "" if fv is None else str(fv)

    sel = (output_format_select or "").strip()
    if sel == "其他":
        output_format_model = OutputFormat(
            name=(fmt_name_custom or "custom").strip() or "custom",
            description="自定义格式",
            details=(fmt_custom_text or "").strip(),
        ).model_dump()
    elif sel in ("JSON", "XML"):
        details_intro = "请严格按以下字段输出：\n" + _render_fields(fmt_kv)
        desc = f"使用{sel}格式输出"
        output_format_model = OutputFormat(
            name=sel,
            description=desc,
            details=details_intro,
        ).model_dump()
    else:
        output_format_model = OutputFormat(name=sel or "text").model_dump()

    agent, conf_err = _get_agent()
    if conf_err:
        return state, "", json.dumps({"error": conf_err}, ensure_ascii=False), ""

    # 初始化状态
    state = {
        "task_description": task_description or "",
        "arguments": arguments,
        "output_format": output_format_model,
        "example": example or "",
        "answers": []
    }

    data = run_async(agent.generate_prompt(
        task_description=state["task_description"],
        arguments=state["arguments"],
        output_format=state["output_format"],
        example=state["example"] or None,
    ))

    raw_text = json.dumps(data, ensure_ascii=False, indent=2)
    question = data.get("question", "")
    prompt = data.get("prompt", "")

    return state, prompt, raw_text, question


def reply_generation_chat(user_answer: str, state: dict):
    """用户回答后，带上补充信息再次请求生成"""
    if not user_answer.strip():
        return state, "", "", ""

    agent, conf_err = _get_agent()
    if conf_err:
        return state, "", json.dumps({"error": conf_err}, ensure_ascii=False), ""

    # 缓存回答
    state = state or {}
    answers = state.get("answers", [])
    answers.append(user_answer.strip())
    state["answers"] = answers

    augmented_desc = (state.get("task_description", "") +
                      "\n补充信息：" + "；".join(answers))

    data = run_async(agent.generate_prompt(
        task_description=augmented_desc,
        arguments=state.get("arguments", {}),
        output_format=state.get("output_format", ""),
        example=state.get("example") or None,
    ))

    raw_text = json.dumps(data, ensure_ascii=False, indent=2)
    question = data.get("question", "")
    prompt = data.get("prompt", "")

    return state, prompt, raw_text, question


# ---------- Multi-turn chat for modification ----------
def start_modification_chat(original_prompt: str, requirements: str,
                            state: dict):
    """开始一次多轮修改，返回 prompt/raw/question"""
    if not original_prompt.strip():
        return state, "", json.dumps({"error": "缺少原始提示词"}, ensure_ascii=False), ""
    if not requirements.strip():
        return state, "", json.dumps({"error": "缺少修改要求"}, ensure_ascii=False), ""

    agent, conf_err = _get_agent()
    if conf_err:
        return state, "", json.dumps({"error": conf_err}, ensure_ascii=False), ""

    state = {
        "original_prompt": original_prompt,
        "requirements": requirements,
        "answers": []
    }

    data = run_async(agent.modify_prompt(
        prompt=state["original_prompt"],
        requirements=state["requirements"],
    ))

    raw_text = json.dumps(data, ensure_ascii=False, indent=2)
    question = data.get("question", "")
    prompt = data.get("prompt", "")

    return state, prompt, raw_text, question


def reply_modification_chat(user_answer: str, state: dict):
    """用户回答后，带上补充信息再次请求修改"""
    if not user_answer.strip():
        return state, "", "", ""

    agent, conf_err = _get_agent()
    if conf_err:
        return state, "", json.dumps({"error": conf_err}, ensure_ascii=False), ""

    state = state or {}
    answers = state.get("answers", [])
    answers.append(user_answer.strip())
    state["answers"] = answers

    augmented_req = state.get("requirements", "") + "\n补充信息：" + "；".join(answers)

    data = run_async(agent.modify_prompt(
        prompt=state.get("original_prompt", ""),
        requirements=augmented_req,
    ))

    raw_text = json.dumps(data, ensure_ascii=False, indent=2)
    question = data.get("question", "")
    prompt = data.get("prompt", "")

    return state, prompt, raw_text, question

load_dotenv("SK.env")
api_key = os.environ.get("API_KEY")
base_url = os.environ.get("BASE_URL")
model = os.environ.get("MODEL_NAME")

with gr.Blocks(title="PromptAgent UI") as demo:
    gr.Markdown("## PromptAgent 界面")

    # 顶部配置区
    with gr.Row():
        cfg_api_key = gr.Textbox(label="API Key", type="password", value=api_key if api_key else "")
        cfg_base_url = gr.Textbox(label="Base URL", value=base_url if base_url else "http://api.example.com/v1/chat/completions")
        cfg_model_name = gr.Textbox(label="Model Name", value=model if model else "gpt-4o")
    apply_btn = gr.Button("应用配置")
    cfg_status = gr.Textbox(label="配置状态", interactive=False)
    cfg_state = gr.State({})

    def apply_config(api_key: str, base_url: str, model_name: str, state: dict):
        state = state or {}
        state.update({
            "api_key": (api_key or "").strip(),
            "base_url": (base_url or "").strip(),
            "model_name": (model_name or "").strip(),
        })
        ok = bool(state["api_key"]) and bool(state["base_url"]) and bool(state["model_name"])
        # 创建/替换全局 PromptAgent
        global GLOBAL_AGENT
        with _AGENT_LOCK:
            GLOBAL_AGENT = PromptAgent(memory, api_key=state["api_key"], base_url=state["base_url"], model_name=state["model_name"])
            # 在应用配置时注册常用输出格式（示例，可扩展）
            OutputFormatRegistry.register(OutputFormat(name="JSON", description="使用JSON格式输出", details="键值对字段，严格遵守字段语义"))
            OutputFormatRegistry.register(OutputFormat(name="XML", description="使用XML格式输出", details="字典中的键值对代表标签名+标签内容描述"))
        return state, ("已应用" if ok else "请填写完整 API Key、Base URL 与 Model Name")

    apply_btn.click(
        fn=apply_config,
        inputs=[cfg_api_key, cfg_base_url, cfg_model_name, cfg_state],
        outputs=[cfg_state, cfg_status],
    )

    with gr.Tab("多轮生成对话"):
        with gr.Row():
            g_task_description = gr.Textbox(label="任务描述", lines=4)
        # 参数输入（左列） + 输出格式（右列）同一行布局
        with gr.Row():
            with gr.Column(scale=1):
                # 逐行 + 按钮：仅渲染当前可见行，避免空白
                param_rows = []
                for i in range(MAX_PARAMS):
                    with gr.Row(visible=(i == 0)) as row:
                        k = gr.Textbox(placeholder="参数名", show_label=False)
                        v = gr.Textbox(placeholder="参数描述", show_label=False)
                    param_rows.append((row, k, v))

                param_count_state = gr.State(1)
                add_row_btn = gr.Button("+ 添加参数")

                def _add_row(cnt):
                    cnt = int(cnt or 0)
                    cnt = min(cnt + 1, MAX_PARAMS)
                    vis_updates = [gr.update(visible=(i < cnt)) for i in range(MAX_PARAMS)]
                    # 需要返回每一行 Row 的可见性更新
                    return [cnt] + vis_updates

                add_row_btn.click(
                    fn=_add_row,
                    inputs=[param_count_state],
                    outputs=[param_count_state] + [kv[0] for kv in param_rows],
                )

            with gr.Column(scale=1):
                g_output_format_select = gr.Dropdown(label="输出格式名称", choices=["JSON", "XML", "其他"], value="JSON")
                g_format_name = gr.Textbox(label="自定义格式名称", placeholder="当选择‘其他’时填写，如：YAML / 自定义名…", visible=False)

                def _toggle_format_name(sel: str):
                    return gr.update(visible=((sel or "").strip() == "其他"))

                g_output_format_select.change(_toggle_format_name, inputs=[g_output_format_select], outputs=[g_format_name])

                # 输出格式字段（JSON/XML 使用 KV 对），以及“其他”时的自定义格式文本
                fmt_rows = []
                for i in range(FMT_MAX_PARAMS):
                    with gr.Row(visible=(i == 0)) as row:
                        fk = gr.Textbox(placeholder="字段名/标签名", show_label=False)
                        fv = gr.Textbox(placeholder="字段含义/标签内容说明", show_label=False)
                    fmt_rows.append((row, fk, fv))

                fmt_count_state = gr.State(1)
                fmt_add_btn = gr.Button("+ 添加格式字段")

                def _fmt_add_row(cnt):
                    cnt = int(cnt or 0)
                    cnt = min(cnt + 1, FMT_MAX_PARAMS)
                    vis_updates = [gr.update(visible=(i < cnt)) for i in range(FMT_MAX_PARAMS)]
                    return [cnt] + vis_updates

                fmt_add_btn.click(
                    fn=_fmt_add_row,
                    inputs=[fmt_count_state],
                    outputs=[fmt_count_state] + [r[0] for r in fmt_rows],
                )

                fmt_custom_text = gr.Textbox(label="自定义格式文本", placeholder="当选择‘其他’时填写自定义格式，如：YAML/CSV/自定义指令……", visible=False)

                def _toggle_fmt_inputs(sel: str):
                    is_other = (sel or "").strip() == "其他"
                    row_updates = [gr.update(visible=(not is_other if i == 0 else False)) for i in range(FMT_MAX_PARAMS)]
                    add_btn_update = gr.update(visible=not is_other)
                    custom_update = gr.update(visible=is_other)
                    return row_updates + [add_btn_update, custom_update]

                g_output_format_select.change(
                    _toggle_fmt_inputs,
                    inputs=[g_output_format_select],
                    outputs=[r[0] for r in fmt_rows] + [fmt_add_btn, fmt_custom_text],
                )
        g_example = gr.Textbox(label="示例(可选)", lines=6)
        start_btn = gr.Button("开始对话")

        user_input = gr.Textbox(label="你的回答", lines=2)
        send_btn = gr.Button("发送回答")

        hist_chat = gr.Chatbot(label="对话历史（session: prompt_agent_test）", height=300)
        refresh_btn = gr.Button("刷新历史")

        with gr.Row():
            chat_prompt = gr.Textbox(label="当前 prompt（如已生成）", lines=10)
            chat_raw = gr.Code(label="最近一次返回 JSON", language="json")
            chat_question = gr.Textbox(label="最近一次 question", lines=6)

        g_state = gr.State({})

        # 组装 inputs 顺序：[task]
        #   + keys[MAX] + values[MAX] + [count]
        #   + [format_select, format_name]
        #   + fmt_keys[MAX] + fmt_values[MAX] + [fmt_count] + [fmt_custom_text]
        #   + [example, state]
        start_btn.click(
            fn=start_generation_chat,
            inputs=[
                g_task_description,
                *[kv[1] for kv in param_rows],
                *[kv[2] for kv in param_rows],
                param_count_state,
                g_output_format_select,
                g_format_name,
                *[r[1] for r in fmt_rows],
                *[r[2] for r in fmt_rows],
                fmt_count_state,
                fmt_custom_text,
                g_example,
                g_state,
            ],
            outputs=[g_state, chat_prompt, chat_raw, chat_question],
        ).then(_build_chat_pairs, outputs=[hist_chat])

        send_btn.click(
            fn=reply_generation_chat,
            inputs=[user_input, g_state],
            outputs=[g_state, chat_prompt, chat_raw, chat_question],
            queue=True,
        ).then(_build_chat_pairs, outputs=[hist_chat]).then(lambda: "", None, user_input)

        refresh_btn.click(_build_chat_pairs, outputs=[hist_chat])

    with gr.Tab("多轮修改对话"):
        with gr.Row():
            m_original_prompt = gr.Textbox(label="原始提示词", lines=10)
        with gr.Row():
            m_requirements = gr.Textbox(label="修改要求", lines=4)
        m_start_btn = gr.Button("开始对话")

        m_user_input = gr.Textbox(label="你的回答", lines=2)
        m_send_btn = gr.Button("发送回答")

        m_hist_chat = gr.Chatbot(label="对话历史（session: prompt_agent_test）", height=300)
        m_refresh_btn = gr.Button("刷新历史")

        with gr.Row():
            m_chat_prompt = gr.Textbox(label="当前修改后的 prompt（如已生成）", lines=10)
            m_chat_raw = gr.Code(label="最近一次返回 JSON", language="json")
            m_chat_question = gr.Textbox(label="最近一次 question", lines=6)

        m_state = gr.State({})

        m_start_btn.click(
            fn=start_modification_chat,
            inputs=[m_original_prompt, m_requirements, m_state],
            outputs=[m_state, m_chat_prompt, m_chat_raw, m_chat_question],
        ).then(_build_chat_pairs, outputs=[m_hist_chat])

        m_send_btn.click(
            fn=reply_modification_chat,
            inputs=[m_user_input, m_state],
            outputs=[m_state, m_chat_prompt, m_chat_raw, m_chat_question],
            queue=True,
        ).then(_build_chat_pairs, outputs=[m_hist_chat]).then(lambda: "", None, m_user_input)

        m_refresh_btn.click(_build_chat_pairs, outputs=[m_hist_chat])

    with gr.Tab("原始对话记录"):
        with gr.Row():
            sid_input = gr.Textbox(label="会话名 (session_key)", placeholder="输入 session 名称，例如：prompt_agent_test")
            load_btn = gr.Button("查看")
        raw_view = gr.Code(label="原始历史 JSON", language="json")
        load_btn.click(get_raw_history, inputs=[sid_input], outputs=[raw_view])

if __name__ == "__main__":
    demo.launch()


