"""Public experiment summaries, with separate denominators for each split."""
import streamlit as st

from .common import COLORS, archive, cards, e, heading, ms, table, title

METRICS = {"recall_at_k":"Recall@3", "hit_at_k":"Hit@3", "mrr_at_k":"MRR@3", "hit_at_1":"Hit@1"}
METHODS = ["向量 500", "向量 800", "BM25", "混合 RRF", "混合 + 重排"]
WINDOWS = ["固定 500 / 100","递归 500 / 100","固定 300 / 60","固定 800 / 160"]
CASES = {
    "test": {"release_3":"重排找回证据 · 第 4 → 第 1",
             "cert_1":"重排首位退步 · 第 1 → 第 2",
             "maintenance_1":"多证据遗漏 · 仅覆盖部分条件",
             "incident_2":"误拒 · 重排首位已含证据",
             "incident_5":"误放行 · 主题匹配但缺少期限"},
    "dev": {"identity_1":"同号干扰 · 两处 E701 的含义",
            "rotation_2":"跨段问题 · 重排后证据仍在前三",
            "secondment_2":"误放行 · 缺少累计期限依据"}
}


def plot(rows):
    html = '<div class="bargrid"><b>检索方案</b>'
    for name in METRICS.values():
        html += f'<b>{name}</b>'
    for label, row in zip(METHODS, rows, strict=True):
        html += f'<strong>{label}</strong>'
        for color, key in zip(COLORS,METRICS):
            html += (f'<div class="bar"><span style="width:{row[key]:.5%};background:{color}"></span>'
                     f'<b>{row[key]:.2%}</b></div>')
    st.html('<div class="tablewrap">' + html + '</div></div>')


def results(labels, rows):
    table(["方案",*METRICS.values(),"多证据完整","覆盖证据"],
          [[label, *[f"{r[m]:.2%}" for m in METRICS], f'{r["multi_complete"]}/{r["multi_count"]}',
            f'{r["evidence_covered"]}/{r["evidence_total"]}'] for label, r in zip(labels,rows,strict=True)])


def ratio(x):
    return f'{x["count"]}/{x["total"]} · {x["rate"]:.1%}'


def dashboard():
    docs, questions, data = archive()
    title("实验评测看板","V2 模拟企业语料 · 70 题开发选型，30 题独立测试 · AI 生成及复核，未经人工复核。","冻结实验数据")
    split = st.segmented_control("评测范围", ["test","dev"],default="test",required=True,
                                 format_func=lambda s: "独立测试集" if s=="test" else "开发集",
                                 label_visibility="collapsed",key="dashboard_split")
    g = data["summaries"][split]
    answerable, total = g["answerable"], g["questions"]
    cards([("file","模拟语料",f"{len(docs)} 份", "人事、财务、技术等"),
           ("book","独立测试集" if split=="test" else "开发集",f"{total} 题",f"可回答 {answerable} · 无答案 {total-answerable}"),
           ("chart","标注证据",f'{g["strategies"][0]["evidence_total"]} 条',
            f'多证据问题 {g["strategies"][0]["multi_count"]} 题'),
           ("merge","融合与重排","5 + 5","RRF k = 60 · 重排 5 → 3")])
    heading("检索效果对比",f"仅统计 {answerable} 道可回答题 · 拒答前 · 横条范围 0–100%")
    plot(g["strategies"])
    st.caption("首行固定 500 / 100，其余固定 800 / 160。仅比较最后两行可观察重排本身的影响。")
    with st.expander("指标口径与完整数据"):
        st.write("Recall 按题平均证据召回比例，Hit 统计至少找到一条证据的题目比例，MRR 取首次命中排名的倒数均值，未命中计 0。多证据完整要求前三个片段找齐该题全部证据。")
        results(METHODS,g["strategies"])
    tabs = ["分块消融","拒答表现","典型案例"]
    if split == "test":
        tabs.append("性能与开销")
    panels = st.tabs(tabs)
    with panels[0]:
        heading("纯向量分块对照","同一语料 · embedding-3 · 1024 维")
        results([f'{name} · {r["count"]} 块' for name,r in zip(WINDOWS,g["chunks"])],g["chunks"])
        st.caption("窗口长度同时改变上下文和候选总数。仅开发集用于选择分块参数。")
    with panels[1]:
        heading("拒答与放行","对话调用次数为估计值，实验未生成回答")
        names = ["向量 500 · 距离 0.65","混合 · 仅空候选","重排 · Logit −2.5"]
        table(["方案","误拒","正确拒答","证据不足拒答","无关拒答","预计调用"],
              [[label,*[ratio(row[k]) for k in ("false_rejection","correct_rejection","insufficient","unrelated")],
                row["estimated_chat_calls"]] for label,row in zip(names,g["gates"])])
        st.caption("相关性分数无法保证证据充分。无答案样本有限，不能据此推断真实业务中的拒答率。")
    with panels[2]:
        for key,label in CASES[split].items():
            a,b = st.columns([6,1],vertical_alignment="center")
            a.html(f'<div class="panel"><small>{e(label)}</small><p>{e(questions[key]["question"])}</p></div>')
            if b.button("回放",key="example_"+key,width="stretch"):
                st.session_state.open_case = key
                st.rerun()
    if split=="test":
        with panels[3]:
            heading("独立测试集阶段耗时", "800 / 160 · 单独计时，缓存耗时不含在线向量化")
            labels = {"D.dense5":"缓存向量 Top-5","D.bm25":"BM25","D.rrf":"RRF","D.rerank":"重排 5 → 3",
                      "D.hybrid_cached":"缓存混合链路","D.reranked_cached":"缓存混合与重排","online_batches":"在线向量化 · 按批"}
            times = data["latency"]
            table(["阶段","样本","P50","P95"],[[name,times[k]["n"],ms(times[k]["p50"]),ms(times[k]["p95"])]
                                             for k,name in labels.items()])
            t = data["truncation"]
            st.caption(f'重排输入截断 {t["truncated"]}/{t["pairs"]} 对，涉及 {t["affected_questions"]} 道题。'
                       '在线向量化是批量请求，与缓存阶段不能直接相加作为单题响应时间。')
