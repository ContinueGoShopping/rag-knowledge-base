"""Side-by-side examination of actual candidate lists."""
import streamlit as st

from .common import (COLORS, ICONS, LABELS, ROUTES, archive, cards, e, excerpt,
                     heading, icon, location, ms, replay, request, status, title)


def identity(hit):
    return (hit.get("document_id"), hit.get("version_id"), hit["chunk_id"])


def score_text(name, h):
    if name == "dense":
        return f"平方 L2  {h['distance']:.4f}"
    if name == "bm25":
        return f"BM25  {h['raw_score']:.3f}"
    if name == "rrf":
        return f"RRF  {h['raw_score']:.6f}"
    logit = h.get("rerank_score")
    return f"Logit  {logit:.3f}" if logit is not None else "已回退"


def movement(h):
    if "pre_rerank_rank" not in h or h.get("rerank_status") == "fallback":
        return "—", ""
    change = h["pre_rerank_rank"] - h["rank"]
    return (f"↑ {change}", "gain") if change > 0 else (f"↓ {-change}", "loss") if change else ("持平", "")


def rank_matrix(pools, k):
    maps = [{identity(h): h for h in pools[r]} for r in ROUTES]
    unique = {}
    for r in reversed(ROUTES):
        for h in pools[r][:k]:
            unique.setdefault(identity(h), h)
    head = ["来源文档与片段", "向量", "BM25", "RRF", "重排", "重排变化"]
    html = '<div class="matrix"><div class="matrixhead">' + ''.join(f'<span>{label}</span>' for label in head) + '</div>'
    for key, h in unique.items():
        label = h.get("title") or h.get("original_filename") or h.get("source") or "来源未知"
        html += (f'<details><summary><span class="doc"><i>{icon("file",16)}</i>'
                 f'<span title="{e(location(h))}">{e(label)}</span><small>#{h["chunk_index"]+1}</small></span>')
        scores = []
        for i, m in enumerate(maps):
            hit = m.get(key)
            if hit:
                n = hit["rank"]
                scores.append(e(score_text(ROUTES[i], hit)))
                style = "winner" if n == 1 else "inrank" if n <= k else "out"
                html += f'<span><b class="{style}" style="--tone:{COLORS[i]}">{n}</b></span>'
            else:
                html += '<span class="muted">—</span>'
        move, shade = movement(maps[-1].get(key, {}))
        html += (f'<span class="{shade}">{move}</span></summary><div class="peek">'
                 f'<strong>{e(location(h))}</strong><div>{"　 ·　 ".join(scores)}</div>'
                 f'<div class="excerpt">{e(h["text"])}</div></div></details>')
    st.html(html + "</div>")


def hit_list(route, hits, k):
    for h in hits[:k]:
        suffix = ""
        if route == "reranked":
            suffix = f' · 原第 {h["pre_rerank_rank"]} 名'
        with st.expander(f'{h["rank"]}　{location(h)}　 ·　{score_text(route,h)}{suffix}', expanded=h["rank"] == 1):
            if h.get("rerank_truncated"):
                st.caption("模型输入发生截断，下方仍为完整原文。")
            for name, detail in h.get("routes", {}).items():
                label = "向量距离" if name == "dense" else "BM25 得分"
                st.caption(f'{label} {detail["raw_score"]:.5f}　·　第 {detail["rank"]} 名')
            excerpt(h)
    if not hits:
        st.caption("该检索路径没有返回候选。")


def display(row, history):
    pools, k, times = row["candidates"], row["top_k"], row["timings"]
    if not any(pools.values()):
        st.info("没有可用候选。请先上传并入库，或检查当前向量模型与索引是否一致。")
        return
    if row.get("failures"):
        st.warning("部分召回失败，融合已降级。故障路径 " + "、".join(row["failures"]))
    fallback = next((h.get("rerank_reason") for h in pools["reranked"] if h.get("rerank_status")=="fallback"), None)
    if fallback:
        st.warning("重排模型加载失败，已显示原始融合顺序。" if fallback=="load_failed" else "推理失败，已回退融合顺序。")
    items = []
    for i, (r, clock) in enumerate(zip(ROUTES, ["dense", "bm25", "rrf", "rerank"])):
        top = pools[r][:1]
        info = score_text(r, top[0]) if top else "无候选"
        items.append((ICONS[i], LABELS[i], ms(times.get(clock)) if times else info,
                      "首位 · " + info if times else "首位片段原始分数"))
    cards(items)
    if history:
        caption = ("缓存向量 · 各阶段独立计时，未含在线向量化" if times else "开发集未记录逐题阶段耗时")
    else:
        caption = f"向量召回含在线编码 · 服务端总耗时 {ms(times.get('total'))}"
    heading("片段排名变化", caption)
    rank_matrix(pools, k)
    st.caption(f"点击行查看原文与分数。浅灰数字表示 Top-{k} 之外的已记录名次，— 表示该路未记录。变化以 RRF 为基准。")
    with st.expander("分数如何解读？"):
        st.write("向量使用平方 L2 距离，越小越近。BM25 衡量关键词匹配，越高越好。"
                 "RRF 只按排名融合，常数为 60。重排 Logit 衡量问题与片段的相关性，越高越相关。"
                 "分数尺度各异，均不代表答案正确的概率。")
    heading("候选片段", f"Top-{k}　·　未执行拒答过滤")
    for tab, r in zip(st.tabs(LABELS), ROUTES):
        with tab:
            hit_list(r, pools[r], k)


def compare(demo):
    title("检索策略对比", "对照同一问题在四种检索策略下的候选与排名。", "历史实验回放" if demo else "实时检索")
    if demo:
        _, cases, _ = archive()
        target = st.session_state.pop("open_case", None)
        if target:
            st.session_state.compare_split = cases[target]["split"]
            st.session_state["pick_" + cases[target]["split"]] = target
        with st.container(border=True, key="casepicker"):
            a, b = st.columns([1, 3.8], vertical_alignment="bottom")
            split = a.selectbox("数据集", ["test", "dev"], format_func=lambda x: "独立测试集" if x=="test" else "开发集",
                                key="compare_split")
            first = "release_3" if split=="test" else "identity_1"
            ids = [first] + [i for i, q in cases.items() if i != first and q["split"] == split]
            key = b.selectbox("评测问题", ids, format_func=lambda i: cases[i]["question"], key="pick_"+split)
            q = cases[key]
            st.html(f'<div class="params"><b>{e(q["type"])}</b><span>固定分块 800 / 160</span>'
                    f'<span>双路召回 5 + 5</span><span>RRF k = 60</span><span>Top-3</span><small>只读回放 · 无 API 调用</small></div>')
        display(replay(key), True)
        with st.expander("查看评测标注与拒答决策"):
            st.write(q["reference"])
            st.caption("重排阈值 −2.5 · " + ("拒答" if archive()[2]["cases"][key]["rejected"] else "放行"))
            for ev in q["evidence"]:
                st.text(ev["doc_id"]+".txt　"+ev["quote"])
    else:
        ready = status()
        if not ready["embedding"]:
            st.warning("后端缺少向量模型配置，四路实时对比不可用。可在模拟演示中回放结果。")
        with st.form("live_compare"):
            a, b, c = st.columns([5, 1, 1.35], vertical_alignment="bottom")
            text = a.text_input("输入问题", placeholder="例如，员工请年假需要提前多久申请？", max_chars=2000)
            k = b.number_input("Top-K", 1, 20, 3)
            submit = c.form_submit_button("开始对比", type="primary", width="stretch", disabled=not ready["embedding"])
            st.caption("两路各召回 max(5, K) 条，RRF 常数 60。共享一次向量查询，可能产生 Embedding 费用，不调用对话模型。")
        if submit:
            st.session_state.pop("comparison", None)
            if not text.strip():
                st.warning("请填写问题。")
            else:
                with st.spinner("正在召回、融合并重排…"):
                    st.session_state.comparison = request("/console/compare", "POST", json=dict(question=text, top_k=k))
        if result := st.session_state.get("comparison"):
            st.text("已提交问题　" + result["question"])
            display(result, False)
