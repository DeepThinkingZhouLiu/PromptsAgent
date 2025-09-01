import asyncio
import json
import gradio as gr

from memory_service import Memory
from prompt_agent import PromptAgent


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

def _get_agent_from_conf(conf: dict):
    """基于配置创建 PromptAgent，缺失时返回错误信息。"""
    api_key = (conf or {}).get("api_key", "").strip()
    base_url = (conf or {}).get("base_url", "").strip()
    model_name = (conf or {}).get("model_name", "").strip()
    if not api_key or not base_url or not model_name:
        return None, "请先在顶部填写并应用 API Key、Base URL 与 Model Name"
    return PromptAgent(memory, api_key=api_key, base_url=base_url, model_name=model_name), None


def _parse_arguments(arguments_json: str) -> tuple[dict, str | None]:
    """将 JSON 文本解析为 dict，失败返回错误信息。"""
    try:
        arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        if not isinstance(arguments, dict):
            return {}, "参数需为 JSON 对象，如 {\"key\": \"描述\"}"
        return arguments, None
    except Exception as exc:
        return {}, f"参数 JSON 解析失败: {exc}"

# ---------- Multi-turn chat for generation ----------
def start_generation_chat(task_description: str, arguments_json: str, output_format: str, example: str | None,
                          history: list[tuple[str, str]], state: dict, conf: dict):
    """开始一次多轮生成，会根据返回决定是展示 question 还是 prompt。"""
    arguments, err = _parse_arguments(arguments_json)
    if err:
        history = history + [("", err)]
        return history, state, "", err, ""

    agent, conf_err = _get_agent_from_conf(conf)
    if conf_err:
        history = history + [("", conf_err)]
        return history, state, "", json.dumps({"error": conf_err}, ensure_ascii=False), ""

    # 初始化状态
    state = {
        "task_description": task_description or "",
        "arguments": arguments,
        "output_format": output_format or "",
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

    if question:
        history = history + [("", question)]
    elif prompt:
        history = history + [("", "已生成提示词，见右侧输出区域")] 

    return history, state, prompt, raw_text, question


def reply_generation_chat(user_answer: str, history: list[tuple[str, str]], state: dict, conf: dict):
    """用户回答后，带上补充信息再次请求生成。"""
    if not user_answer.strip():
        return history + [("", "请先输入对问题的回答")], state, "", "", ""

    agent, conf_err = _get_agent_from_conf(conf)
    if conf_err:
        history = history + [(user_answer, conf_err)]
        return history, state, "", json.dumps({"error": conf_err}, ensure_ascii=False), ""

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

    if question:
        history = history + [(user_answer, question)]
    elif prompt:
        history = history + [(user_answer, "已生成提示词，见右侧输出区域")] 

    return history, state, prompt, raw_text, question


# ---------- Multi-turn chat for modification ----------
def start_modification_chat(original_prompt: str, requirements: str,
                            history: list[tuple[str, str]], state: dict, conf: dict):
    """开始一次多轮修改，会根据返回决定是展示 question 还是 prompt。"""
    if not original_prompt.strip():
        history = history + [("", "请先提供原始提示词")]
        return history, state, "", json.dumps({"error": "缺少原始提示词"}, ensure_ascii=False), ""
    if not requirements.strip():
        history = history + [("", "请提供修改要求")]
        return history, state, "", json.dumps({"error": "缺少修改要求"}, ensure_ascii=False), ""

    agent, conf_err = _get_agent_from_conf(conf)
    if conf_err:
        history = history + [("", conf_err)]
        return history, state, "", json.dumps({"error": conf_err}, ensure_ascii=False), ""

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

    if question:
        history = history + [("", question)]
    elif prompt:
        history = history + [("", "已生成修改后的提示词，见右侧输出区域")]

    return history, state, prompt, raw_text, question


def reply_modification_chat(user_answer: str, history: list[tuple[str, str]], state: dict, conf: dict):
    """用户回答后，带上补充信息再次请求修改。"""
    if not user_answer.strip():
        return history + [("", "请先输入对问题的回答")], state, "", "", ""

    agent, conf_err = _get_agent_from_conf(conf)
    if conf_err:
        history = history + [(user_answer, conf_err)]
        return history, state, "", json.dumps({"error": conf_err}, ensure_ascii=False), ""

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

    if question:
        history = history + [(user_answer, question)]
    elif prompt:
        history = history + [(user_answer, "已生成修改后的提示词，见右侧输出区域")]

    return history, state, prompt, raw_text, question


with gr.Blocks(title="PromptAgent UI") as demo:
    gr.Markdown("## PromptAgent 界面")

    # 顶部配置区
    with gr.Row():
        cfg_api_key = gr.Textbox(label="API Key", type="password")
        cfg_base_url = gr.Textbox(label="Base URL", value="http://api.example.com/v1/chat/completions")
        cfg_model_name = gr.Textbox(label="Model Name", value="gpt-4o")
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
        return state, ("已应用" if ok else "请填写完整 API Key、Base URL 与 Model Name")

    apply_btn.click(
        fn=apply_config,
        inputs=[cfg_api_key, cfg_base_url, cfg_model_name, cfg_state],
        outputs=[cfg_state, cfg_status],
    )

    with gr.Tab("多轮生成对话"):
        with gr.Row():
            g_task_description = gr.Textbox(label="任务描述", lines=4)
        with gr.Row():
            g_arguments = gr.Code(label="参数(JSON)", language="json", value="{}")
            g_output_format = gr.Textbox(label="输出格式", value="json")
        with gr.Row():
            g_example = gr.Textbox(label="示例(可选)", lines=3)
        start_btn = gr.Button("开始对话")

        chat = gr.Chatbot(label="与 PromptAgent 的问答", height=300)
        user_input = gr.Textbox(label="你的回答", lines=2)
        send_btn = gr.Button("发送回答")

        with gr.Row():
            chat_prompt = gr.Textbox(label="当前 prompt（如已生成）", lines=10)
            chat_raw = gr.Code(label="最近一次返回 JSON", language="json")
            chat_question = gr.Textbox(label="最近一次 question", lines=10)

        g_state = gr.State({})

        start_btn.click(
            fn=start_generation_chat,
            inputs=[g_task_description, g_arguments, g_output_format, g_example, chat, g_state, cfg_state],
            outputs=[chat, g_state, chat_prompt, chat_raw, chat_question],
        )

        send_btn.click(
            fn=reply_generation_chat,
            inputs=[user_input, chat, g_state, cfg_state],
            outputs=[chat, g_state, chat_prompt, chat_raw, chat_question],
            queue=True,
        ).then(lambda: "", None, user_input)

    with gr.Tab("多轮修改对话"):
        with gr.Row():
            m_original_prompt = gr.Textbox(label="原始提示词", lines=10)
        with gr.Row():
            m_requirements = gr.Textbox(label="修改要求", lines=4)
        m_start_btn = gr.Button("开始对话")

        m_chat = gr.Chatbot(label="与 PromptAgent 的问答（修改）", height=300)
        m_user_input = gr.Textbox(label="你的回答", lines=2)
        m_send_btn = gr.Button("发送回答")

        with gr.Row():
            m_chat_prompt = gr.Textbox(label="当前修改后的 prompt（如已生成）", lines=10)
            m_chat_raw = gr.Code(label="最近一次返回 JSON", language="json")
            m_chat_question = gr.Textbox(label="最近一次 question", lines=10)

        m_state = gr.State({})

        m_start_btn.click(
            fn=start_modification_chat,
            inputs=[m_original_prompt, m_requirements, m_chat, m_state, cfg_state],
            outputs=[m_chat, m_state, m_chat_prompt, m_chat_raw, m_chat_question],
        )

        m_send_btn.click(
            fn=reply_modification_chat,
            inputs=[m_user_input, m_chat, m_state, cfg_state],
            outputs=[m_chat, m_state, m_chat_prompt, m_chat_raw, m_chat_question],
            queue=True,
        ).then(lambda: "", None, m_user_input)


if __name__ == "__main__":
    demo.launch()


