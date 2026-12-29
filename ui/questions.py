"""Single-turn questions. Offline examples use labelled sources, never generated text."""
import streamlit as st

from .common import (REASONS, archive, cards, e, excerpt, heading, keyword_demo,
                     location, ms, request, status, title)

STRATEGIES = {"dense": "向量检索", "bm25": "BM25 关键词", "hybrid": "混合检索 + RRF"}
EXAMPLES = {"年假申请": "leave_1", "E701 排障": "identity_1", "灰度发布": "release_3", "事件复盘": "incident_5"}


def options():
    with st.container(border=True, key="config"):
        a, b, c, d = st.columns([2, 1, 1.4, 2], vertical_alignment="bottom")
        mode = a.selectbox("检索策略", list(STRATEGIES), format_func=STRATEGIES.get)
        k = b.number_input("Top-K", 1, 20, 3)
        rerank = c.toggle("启用重排")
        rule = {
            ("dense", False): ("dense_max_distance", "向量距离上限", .65),
            ("dense", True): ("dense_max_distance", "向量距离上限", .65),
            ("bm25", False): ("bm25_min_score", "BM25 分数下限", 0.0),
            ("hybrid", True): ("rerank_min_score", "重排 Logit 下限", -2.5),
        }.get((mode, rerank))
        choices = (["后端默认"] if mode == "dense" else []) + ["仅空候选拒答"]
        if rule:
            choices.append(rule[1])
        gate = d.selectbox("拒答策略", choices)
        policy = {"enabled": gate != "仅空候选拒答"}
        if rule and gate == rule[1]:
            policy[rule[0]] = st.number_input(rule[1], min_value=None if mode == "hybrid" else 0.,
                                               value=rule[2], step=.05)
        if mode == "hybrid":
            st.caption(f"每路召回 {max(5,k)} 条，RRF 常数 60。启用重排后可设置 Logit 拒答阈值。")
        payload = dict(strategy=mode, top_k=k, rerank=rerank, rejection=policy)
        if mode == "hybrid":
            payload.update(dense_k=max(k,5), bm25_k=max(k,5))
        return payload


def offline(text, k):
    for key, q in archive()[1].items():
        if text == q["question"]:
            return dict(question=text, key=key)
    return dict(question=text, hits=keyword_demo().search(text, k))


def preview(row):
    if "key" not in row:
        if not row["hits"]:
            st.info("没有匹配的关键词，请尝试其他表述。")
        else:
            heading("本地 BM25 匹配", "仅显示检索证据，未生成回答")
            for h in row["hits"]:
                with st.expander(location(h), expanded=h["rank"] == 1):
                    excerpt(h)
        return
    key = row["key"]
    q = archive()[1][key]
    label = "参考答案" if q["answerable"] else "无答案 · 标注依据"
    st.html(f'<div class="panel"><h3>{label}</h3><p>{e(q["reference"])}</p></div>')
    st.caption("V2 评测标注 · AI 生成与复核，未经人工复核 · 未调用模型")
    for i, ev in enumerate(q["evidence"], 1):
        st.caption(f'[{i}]　{ev["doc_id"]}.txt　·　字符 [{ev["start"]}, {ev["end"]})')
        st.html(f'<div class="excerpt">{e(ev["quote"])}</div>')
    if st.button("查看这道题的四路检索回放", icon=":material/compare_arrows:"):
        st.session_state.open_case = key
        st.rerun()


def answer(row):
    decision, times, usage = row["rejection"], row["timings"], row["usage"] or {}
    if decision.get("failed_routes"):
        st.warning("召回已降级，异常路径 " + "、".join(decision["failed_routes"]))
    if decision["rerank_fallback"]:
        st.warning("重排模型加载失败，回退原排序。" if decision["rerank_fallback"] == "load_failed"
                   else "重排推理失败，回退原排序。")
    if decision["rejected"]:
        if decision.get("failed_routes"):
            st.info("部分检索服务不可用，无法确认资料是否充分。未调用对话模型。")
        else:
            st.info("未调用对话模型。" + REASONS.get(decision["reason"], "拒答条件已触发。"))
    else:
        st.html(f'<div class="panel"><h3>模型回答</h3><p>{e(row["answer"])}</p></div>')
        if row["invalid_citations"]:
            st.warning("回答中无法映射的编号 " + str(row["invalid_citations"]))
        if not row["cited_ids"]:
            st.caption("模型未标注有效引用，以下片段仅作为检索依据。")
    if decision["threshold"] is not None:
        score = decision["best_score"]
        st.caption(f'阈值 {decision["threshold"]}　·　最佳值 {round(score, 5) if score is not None else "—"}'
                   f'　·　保留 {decision["retained"]} / {decision["candidates"]} 个候选')
    cards([("search","检索耗时",ms(times["search"]),row["settings"]),
           ("sort","重排耗时",ms(times.get("rerank")),"未执行时显示 —"),
           ("time","服务端总耗时",ms(times["total"]),"生成 " + ms(times.get("chat"))),
           ("chart","对话 Token",usage.get("total_tokens") or "—",
            f'输入 {usage.get("prompt_tokens") or "—"} · 输出 {usage.get("completion_tokens") or "—"}')])
    if row["retrieved_sources"]:
        heading("引用与候选证据", row["model"] or "")
    for h in row["retrieved_sources"]:
        i = h["reference_id"]
        used = i in row["cited_ids"]
        with st.expander(f'[{i}]　{location(h)}　·　{"已引用" if used else "候选"}', expanded=used):
            excerpt(h)


def questions(demo):
    title("知识库问答", "每次提问独立处理，历史记录仅供回看。", "离线查阅" if demo else "在线问答")
    state = st.session_state
    slot = "demo_history" if demo else "live_history"
    history = state.setdefault(slot, [])
    field = slot + "_input"
    ready = demo or status()["chat"]
    if not ready:
        st.warning("缺少后端 API 密钥或对话模型配置，暂时无法生成回答。")
    if demo:
        st.caption("选择示例查看参考标注。自由输入将检索模拟语料，只展示关键词匹配片段。")
    else:
        config = options()
    with st.container(border=True, key="query"):
        heading("试试这些问题", "点击填入问题")
        for col, (label, key) in zip(st.columns(4), EXAMPLES.items()):
            col.button(label, width="stretch", on_click=state.update,
                       args=({field: archive()[1][key]["question"]},))
        with st.form(slot + "_submit"):
            a, b = st.columns([5, 1.2], vertical_alignment="bottom")
            text = a.text_input("你的问题", placeholder="输入一个完整的问题…", max_chars=2000, key=field).strip()
            submitted = b.form_submit_button("查阅" if demo else "提交问题", type="primary",
                                             disabled=not ready, width="stretch")
            if demo:
                k = st.slider("自由输入时返回的片段数", 1, 10, 3)
    if submitted:
        if text:
            with st.spinner("正在查阅模拟语料…" if demo else "正在检索资料并处理回答…"):
                if demo:
                    row = offline(text, k)
                else:
                    row = request("/console/ask", "POST", json=dict(config, question=text))
                    row["settings"] = STRATEGIES[config["strategy"]] + f' · K={config["top_k"]}'
                history.insert(0, row)
                del history[20:]
                state[slot + "_selected"] = 0
        else:
            st.warning("请输入问题。")
    if history:
        a, b = st.columns([5, 1.2], vertical_alignment="bottom")
        chosen = a.selectbox("本次会话记录 · 最近 20 条", range(len(history)), key=slot + "_selected",
                             format_func=lambda i: f'{len(history)-i}　{history[i]["question"]}')
        def clear():
            history.clear()
            state[field] = ""
        b.button("清空记录", on_click=clear, width="stretch")
        (preview if demo else answer)(history[chosen])
