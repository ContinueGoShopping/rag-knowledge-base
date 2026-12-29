"""Session UI helpers and a read-only, offline corpus. No imports of model clients."""
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

import httpx
import streamlit as st
from dotenv import dotenv_values

from evaluation.dataset import load_dataset
from ui import DATASET


def api_address():
    address = os.getenv("RAG_API_URL")
    if not address and not os.getenv("PYTHON_DOTENV_DISABLED"):
        address = dotenv_values(Path(__file__).resolve().parents[1] / ".env", interpolate=False).get("RAG_API_URL")
    return (address or "http://127.0.0.1:8000").rstrip("/")


API = api_address()
ROUTES = ("dense", "bm25", "rrf", "reranked")
LABELS = ("向量检索", "BM25 关键词", "RRF 融合", "Cross-Encoder 重排")
ICONS = ("vector", "search", "merge", "sort")
COLORS = ("#2563eb", "#089580", "#7854ce", "#cf721d")
TITLES = dict(advance="项目备用金", archive="录制素材冷归档", assets="办公设备借还",
              backup="协作盘恢复", booking="多人预约队列", cert="讲师试讲与续聘",
              consignment="寄售物料盘点", dispatch="维修换机", expense="员工日常费用",
              freight="跨境样品运费", identity="临时访客登录", incident="线上事件响应",
              inventory="仓储终端离线作业", lab="测量仪器校准", leave="年假与调休",
              library="图书与标准阅览", maintenance="计划停机与维护", purchase="采购比价与验收",
              rail="团体铁路行程", reconcile="渠道回款认领", release="移动端灰度发布",
              rooms="会议空间使用", rotation="换班与临时顶岗", secondment="人员借调",
              settlement="促销返利", training="外部学习与认证", translation="界面术语与译审",
              travel="境内出差", venue="对外展厅包场", vpn="远程连接排障")
REASONS = dict(no_candidates="未找到候选，请检查文档是否已入库或尝试其他关键词。",
               distance_above_limit="候选距离均超过设定上限。", bm25_below_limit="最高 BM25 得分低于下限。",
               rerank_below_limit="最高重排分低于下限。", rerank_unavailable="重排服务异常，无法执行分数判断。",
               score_unavailable="评分异常，已停止生成。")
PATHS = {
    "logo": "M3 6l9-4 9 4-9 4-9-4ZM3 11l9 4 9-4M3 16l9 5 9-5",
    "vector": "M6 6h12M6 6v12m0 0h12M18 6v12M6 18 18 6M8 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0M20 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0M8 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0M20 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    "search": "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0ZM15 15l6 6",
    "merge": "M4 4v4q0 4 4 4h12m-4-4 4 4-4 4M4 20v-4q0-4 4-4",
    "sort": "M4 5h10M4 10h7M4 15h4M18 5v15m-4-4 4 4 4-4",
    "file": "M5 3h9l5 5v13H5ZM14 3v6h5M9 13h6m-6 4h5",
    "chart": "M3 20h18M6 16v-5m6 5V4m6 12V8",
    "time": "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2",
    "book": "M3 4h6q3 0 3 3 0-3 3-3h6v15h-6q-3 0-3 2 0-2-3-2H3ZM12 7v14",
}


def icon(name, size=18):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" '
           f'stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="{PATHS[name]}"/></svg>')
    return (f'<span style="display:block;width:{size}px;height:{size}px;background:currentColor;'
            f'mask:url(data:image/svg+xml,{quote(svg)}) center / contain no-repeat"></span>')


def e(value):
    return escape(str(value))


def ms(value):
    return "—" if value is None else (f"{value/1000:.2f} s" if value >= 1000 else f"{value:.2f} ms")


def title(name, sub, badge):
    st.html(f'<div class="pagehead"><div><h1>{name}</h1><p>{sub}</p></div>'
            f'<span class="tag">{badge}</span></div>')


def heading(text, note=""):
    st.html(f'<div class="section"><strong>{text}</strong><small>{e(note)}</small></div>')


def cards(items):
    parts = []
    for i, (symbol, label, value, detail) in enumerate(items):
        parts.append(f'<div class="metric" style="--tone:{COLORS[i]}"><div class="metrichead">'
                     f'<i>{icon(symbol)}</i>{e(label)}</div><b>{e(value)}</b><small>{e(detail)}</small></div>')
    st.html('<div class="metrics">' + "".join(parts) + '</div>')


def table(headers, rows):
    def tr(items, tag):
        return "<tr>" + "".join(f"<{tag}>{e(x)}</{tag}>" for x in items) + "</tr>"
    st.html('<div class="tablewrap"><table class="kbtable"><thead>' + tr(headers, "th")
            + '</thead><tbody>' + ''.join(tr(row, "td") for row in rows) + '</tbody></table></div>')


@st.cache_resource(show_spinner=False)
def archive():
    docs, cases, version = load_dataset(DATASET)
    public = json.loads(Path(__file__).with_name("results.json").read_bytes())
    if version != public["version"]:
        raise ValueError("评测数据版本不一致")
    return docs, {q["id"]: q for q in cases}, public


def replay(key):
    docs, questions, data = archive()
    case = data["cases"][key]
    pools = {}
    for route, rows in case["candidates"].items():
        items = []
        for row in rows:
            name, start, end = data["chunks"][row["chunk_id"]]
            score = row["score"]
            items.append(dict(row, text=docs[name][start:end], start_char=start, end_char=end,
                              source=name+".txt", title=TITLES[name], chunk_index=int(row["chunk_id"].split("_")[-1]),
                              distance=score if route == "dense" else None, raw_score=score,
                              rerank_score=score if route == "reranked" else None))
        pools[route] = items
    return dict(case, candidates=pools, top_k=3, depth=5, question=questions[key]["question"])


@st.cache_resource(show_spinner=False)
def keyword_demo():
    from app.services.bm25 import BM25Index
    docs, _, data = archive()
    return BM25Index([dict(id=cid, source=doc+".txt", title=TITLES[doc], text=docs[doc][start:end],
                          start_char=start, end_char=end, chunk_index=int(cid.split("_")[-1]))
                      for cid, (doc, start, end) in data["chunks"].items()])


def location(h):
    name = h.get("original_filename") or h.get("source") or h.get("saved_filename") or "来源未知"
    start, end = h.get("start_page"), h.get("end_page")
    if start:
        name += f" · 第 {start}" + (f"–{end}" if end and end != start else "") + " 页"
    if h.get("chunk_index") is not None:
        name += f" · 片段 {h['chunk_index']+1}"
    return name


def excerpt(h):
    text = e(h["text"])
    if h.get("start_char") is not None:
        st.caption(f"字符区间 [{h['start_char']}, {h['end_char']})")
    st.html(f'<div class="excerpt">{text}</div>')


class ApiError(Exception):
    pass


@st.cache_resource(scope="session", show_spinner=False, on_release=lambda client: client.close())
def connection():
    # Reuse only the HTTP connection pool. No questions, responses or credentials are cached.
    return httpx.Client(timeout=httpx.Timeout(120, connect=3), trust_env=False)


def request(path, method="GET", **kwargs):
    try:
        result = connection().request(method, API + path, **kwargs)
        if result.status_code >= 400:
            try:
                detail = result.json()
            except ValueError:
                detail = {}
            message = detail.get("message") if isinstance(detail, dict) else None
            raise ApiError(message or f"服务请求失败（HTTP {result.status_code}），请核对后端版本。")
        return result.json()
    except httpx.TimeoutException:
        raise ApiError("服务请求超时，请先核对操作状态，避免重复提交。") from None
    except (httpx.HTTPError, ValueError):
        raise ApiError("无法连接 FastAPI 或响应无效，请检查服务地址和启动状态。") from None


def status():
    try:
        state = request("/console/status")
        if not isinstance(state, dict) or not all(type(state.get(k)) is bool for k in ("chat", "embedding")):
            raise ApiError("服务返回的配置状态无效。")
        return state
    except ApiError as exc:
        st.error(f"{exc} 请检查后端及 RAG_API_URL，或切回模拟演示。")
        if st.button("重新连接"):
            st.rerun()
        st.stop()
