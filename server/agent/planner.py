"""Agent 规划器：意图识别 → 工具选择 → 观察结果 → 最终回答（带思考过程可视化）。

采用“规划（非流式）+ 终答（流式）”两段式：规划阶段模型可以稳定地发出多个
Function Call；终答阶段用同一上下文做 Token 级流式输出，并复用抗幻觉校验。
"""
from __future__ import annotations

import json
import re
from typing import AsyncIterator

from .. import llm
from ..config import settings
from ..rag import answer
from . import tools

GREETING_RE = re.compile(r"^(你好|您好|hi|hello|hey|谢谢|感谢|在吗|早上好|晚上好)[!！。.\s]*$", re.I)

PLANNER_PROMPT = """你是 ScholarAgent 的规划器，负责决定是否需要调用工具来回答问题。
可用工具：本地文献混合检索、文献库清单、arXiv 联网检索、arXiv 入库、引用图谱、学术翻译。

规则：
1. 涉及本地论文内容、数据、对比、图表关系时，必须先调用 search_library 获取原文，禁止凭记忆回答；
2. 涉及“最新 / 找论文 / 推荐”时调用 arxiv_search；
3. 涉及引用关系、基石论文、综述时调用 citation_graph；
4. 简单寒暄或与科研无关的问题不必调用工具；
5. 不要编造工具返回之外的论文、页码或数据。"""

FINAL_PROMPT = """你是 ScholarAgent。请基于上面的工具结果给出最终中文回答：
- 事实性结论必须标注来源编号 [S#]（来自 search_library 返回的片段编号）；
- 多篇文献对比使用 Markdown 表格；
- 工具没有提供的信息不要补全，明确说明“文献中未给出”；
- 先给结论，再给分点依据，篇幅克制。"""


async def run_stream(message: str, history: list[dict] | None = None,
                     paper_ids: list[str] | None = None) -> AsyncIterator[dict]:
    message = (message or "").strip()
    if not message:
        yield {"type": "error", "message": "问题不能为空"}
        return

    state: dict = {"sources": [], "paper_ids": paper_ids}
    if GREETING_RE.match(message) and len(message) <= 20:
        reply = "你好，我是 ScholarAgent。可以帮你检索本地文献、对比实验设置、梳理引用图谱或写论文草稿。"
        yield {"type": "token", "text": reply}
        yield {"type": "done", "answer": reply, "sources": [], "guard": [], "agent": True, "steps": 0}
        return
    messages: list[dict] = [{"role": "system", "content": PLANNER_PROMPT}]
    if paper_ids:
        messages.append({"role": "system",
                         "content": "本次问答限定在用户选定的单篇文献内：search_library 只会检索该文献，"
                                    "不得引用或比较范围外的论文；若该文献未提及，直接说明未提及。"})
    for turn in (history or [])[-6:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": str(turn["content"])[:1500]})
    messages.append({"role": "user", "content": message})

    used_tools = False
    tool_steps = 0
    try:
        for step in range(settings.max_agent_steps):
            yield {"type": "thinking", "step": step + 1,
                   "text": "分析意图，选择需要的工具…" if step == 0 else "根据观察结果继续推理…"}
            msg = await llm.chat_with_tools(messages, tools.TOOL_SCHEMAS)
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                break
            used_tools = True
            tool_steps += 1
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [{
                    "id": c.id, "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                } for c in calls],
            })
            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                yield {"type": "tool_call", "name": name, "args": args}
                result = await tools.execute(name, args, state)
                yield {"type": "tool_result", "name": name, "result": result[:1500]}
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "name": name, "content": result[:4000]})
    except Exception as exc:  # noqa: BLE001
        # 工具规划不可用：已拿到证据就用抽取式回答兜底，否则降级为标准抗幻觉 RAG
        if state.get("sources"):
            src = state["sources"]
            hits_fb = [{"paper_title": s.get("title"), "page": s.get("page"),
                        "text": s.get("text_full") or s.get("snippet", "")} for s in src]
            full = answer._extractive_answer(hits_fb)
            yield {"type": "status", "stage": "fallback",
                   "message": f"工具规划异常（{type(exc).__name__}），已降级为抽取式证据回答"}
            yield {"type": "token", "text": full}
            cited_fb = set(answer.cited_indices(full))
            for s in src:
                s["used"] = s["index"] in cited_fb
            public = [{k: v for k, v in s.items() if k != "text_full"} for s in src]
            yield {"type": "sources", "sources": public}
            issues_fb = [{"level": "warn", "type": "fallback",
                          "message": f"工具规划异常（{type(exc).__name__}），当前为抽取式兜底答案"}]
            confidence_fb = min(answer._confidence(hits_fb, cited_fb), 0.35)
            yield {"type": "guard", "issues": issues_fb, "confidence": confidence_fb}
            yield {"type": "done", "answer": full, "sources": public, "guard": issues_fb,
                   "confidence": confidence_fb, "agent": True, "steps": tool_steps}
            return
        yield {"type": "thinking", "step": 0,
               "text": f"Function Calling 不可用（{type(exc).__name__}），降级为检索问答。"}
        async for event in answer.answer_stream(message, history=history, paper_ids=paper_ids):
            yield event
        return

    if not used_tools:
        async for event in answer.answer_stream(message, history=history, paper_ids=paper_ids):
            yield event
        return

    if state.get("sources"):
        yield {"type": "sources", "sources": [{k: v for k, v in s.items() if k != "text_full"}
                                              for s in state["sources"]]}

    messages.append({"role": "system", "content": FINAL_PROMPT})
    messages.append({"role": "user", "content": "请给出最终回答。"})
    full = ""
    try:
        async for tok in llm.stream_chat(messages, temperature=0.2):
            full += tok
            yield {"type": "token", "text": tok}
    except Exception as exc:  # noqa: BLE001
        sources_fb = state.get("sources", [])
        if sources_fb:
            full = answer._extractive_answer([
                {"paper_title": s.get("title"), "page": s.get("page"),
                 "text": s.get("text_full") or s.get("snippet", "")}
                for s in sources_fb
            ])
            yield {"type": "status", "stage": "fallback",
                   "message": "模型调用失败，已降级为抽取式证据回答"}
            yield {"type": "token", "text": full}
        else:
            yield {"type": "error", "message": f"模型调用失败：{type(exc).__name__}: {exc}"}
            return

    sources = state.get("sources", [])
    hits = [{"paper_title": s.get("title"), "page": s.get("page"),
             "text": s.get("text_full") or s.get("snippet", "")} for s in sources]
    full, removed = answer.strip_invalid_citations(full, len(sources))
    issues = answer.verify(full, hits) if hits else [{
        "level": "info", "type": "evidence",
        "message": "本次未检索原文片段，回答仅基于工具摘要，建议切换到问答获取可溯源证据。"}]
    if removed:
        issues.append({"level": "info", "type": "citation",
                       "message": f"已拦截并移除 {removed} 个越界引用"})
    cited = set(answer.cited_indices(full))
    for s in sources:
        s["used"] = s["index"] in cited
    confidence = answer._confidence(hits, cited) if hits else 0.0
    if answer._is_refusal(full):
        confidence = min(confidence, 0.35)
    yield {"type": "guard", "issues": issues, "confidence": confidence}
    yield {"type": "done", "answer": full.strip(),
           "sources": [{k: v for k, v in s.items() if k != "text_full"} for s in sources],
           "guard": issues, "confidence": confidence, "agent": True, "steps": tool_steps}
