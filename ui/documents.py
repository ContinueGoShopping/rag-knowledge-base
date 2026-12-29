"""Read-only corpus browser and explicit HTTP lifecycle actions."""
from collections import Counter

import streamlit as st

from .common import TITLES, ApiError, archive, cards, e, heading, request, status, table, title

STATES = {"uploaded": "待入库", "building": "构建中", "failed": "失败", "active": "生效中", "retired": "已停用"}
METHODS = {"fixed": "固定窗口", "recursive": "递归分块"}


def samples():
    docs, _, data = archive()
    counts = Counter(doc for doc, _, _ in data["chunks"].values())
    cards([("file","模拟文档", len(docs), "TXT · 只读"), ("book","文本片段",len(data["chunks"]), "固定窗口 800 / 160"),
           ("chart","语料总字符",f"{sum(map(len,docs.values())):,}","按解析文本统计"),
           ("search","本地检索","BM25","按需构建内存索引")])
    with st.container(border=True, key="paper"):
        doc = st.selectbox("查阅模拟文档", sorted(docs), index=sorted(docs).index("leave"),
                           format_func=lambda i: TITLES[i] + "　·　" + i + ".txt")
        heading(TITLES[doc], f'{len(docs[doc])} 字符　·　{counts[doc]} 个片段')
        st.html(f'<div class="excerpt">{e(docs[doc])}</div>')
    with st.expander("全部模拟文档"):
        table(["主题","文件名","字符数","片段数"], [[TITLES[k], k+".txt",len(docs[k]),counts[k]] for k in sorted(docs)])
    st.caption("模拟演示不会访问业务库。切换到实时服务后可管理后端文档。")


def filename(row):
    return row["original_filename"] or row["saved_filename"]


def source(file):
    if not file or not file.size or file.size > 10 * 1024 * 1024:
        raise ApiError("请选择非空 PDF 或 TXT 文件，最大 10 MB。")
    return {"file": (file.name, file.getvalue(), file.type)}


def mutate(path, verb="POST", **kwargs):
    state = st.session_state
    state.pop("live_history", None)
    state.pop("comparison", None)
    return request(path, verb, **kwargs)


def build_message(result):
    verb = "内容及配置一致，已复用索引" if result["reused"] else "入库成功"
    return f'{verb}，共 {result["chunk_count"]} 个片段。'


def finish(message, selected=None, failed=False):
    st.session_state.notice = (message, failed)
    if selected:
        st.session_state.next_doc = selected
    st.rerun()


def upload(opts, enabled):
    with st.expander("上传文档", expanded=True):
        with st.form("upload", clear_on_submit=True):
            file = st.file_uploader("添加 PDF 或 TXT 文件 · 最大 10 MB", type=["pdf","txt"], max_upload_size=10)
            index = st.checkbox("上传后立即入库", value=enabled, disabled=not enabled)
            submit = st.form_submit_button("提交上传", type="primary")
        if submit:
            with st.spinner("正在处理文件…"):
                doc = mutate("/documents/upload", files=source(file))
                uid = doc["document_id"]
                if doc["deduplicated"]:
                    finish("内容重复，已定位原文档。未重复生成向量，请检查当前生效版本。", uid)
                if not index:
                    finish("上传成功。可在文档详情中选择建立索引。", uid)
                try:
                    result = mutate("/documents/index/" + doc["saved_filename"], params=opts)
                except ApiError as exc:
                    finish("文件已上传，入库未确认。" + str(exc), uid, True)
                finish(build_message(result), uid)


def manage(doc, opts, enabled):
    uid = doc["document_id"]
    root = "/documents/" + uid
    versions = doc["versions"]
    latest = next(v for v in versions if v["version_id"] == doc["latest_version_id"])
    heading("版本历史", "生效中的版本用于检索")
    table(["版本","原文件名","状态","分块方式","长度 / 重叠","片段","向量模型","创建时间 UTC"],
          [[v["version_id"][:8], filename(v), STATES[v["status"]], METHODS.get(v["strategy"], "—"),
            f'{v["chunk_size"]} / {v["overlap"]}' if v["chunk_size"] else "—", v["chunk_count"] or "—",
            f'{v["model"]} · {v["dimensions"]}' if v["model"] else "—", v["created_at"]] for v in versions])
    if latest["failure"]:
        st.error("最新版本构建失败，错误码 " + latest["failure"])
    with st.expander("文件标识与清理状态"):
        st.text("文档 ID　" + uid)
        for v in versions:
            st.text(f'{v["version_id"]}　{v["saved_filename"]}　{v["file_size"]} B\nSHA-256　{v["sha256"]}'
                    f'\n清理　{v["cleanup"]}　{v["cleanup_error"] or ""}　{v["failure"] or ""}')
    with st.expander("建立索引、更新或删除"):
        st.caption("建立索引和替换文件均使用上方分块参数，失败重试沿用原参数。更新成功后旧版本将停用。")
        confirmed = st.checkbox("确认操作所选文档及最新版本 " + latest["version_id"][:8],
                                key="confirm_"+latest["version_id"])
        blocked = not enabled or not confirmed or latest["status"] == "building"
        a, b, c = st.columns(3)
        reindex = a.button("建立 / 重新索引", disabled=blocked, width="stretch")
        retry = b.button("失败重试", disabled=blocked or latest["status"]!="failed", width="stretch")
        cleanup = c.button("重试向量清理", disabled=not confirmed, width="stretch")
        file = st.file_uploader("替换文件", type=["pdf","txt"], key="replace_"+uid, max_upload_size=10)
        update = st.button("更新并入库", disabled=blocked or not file)
        st.divider()
        remove = st.checkbox("确认删除该文档及其全部版本，立即停止检索",key="remove_"+latest["version_id"])
        delete = st.button("删除文档",disabled=not (confirmed and remove), icon=":material/delete:")
        if any([reindex,retry,update,delete,cleanup]):
            with st.spinner("正在更新文档状态…"):
                try:
                    if delete or cleanup:
                        result = mutate(root, "DELETE") if delete else mutate(root+"/cleanup")
                        message = "文档已删除。" if delete else "已执行清理。"
                        if any(v["cleanup_error"] or v["cleanup"] == "pending" for v in result["versions"]):
                            finish(message+"仍有待清理向量，请检查后端清理状态。", failed=True)
                        finish(message)
                    if update:
                        result = mutate(root, "PUT", params=opts, files=source(file))
                    elif retry:
                        result = mutate(root+"/retry")
                    else:
                        result = mutate(root+"/reindex", params=opts)
                    finish(build_message(result), uid)
                except ApiError as exc:
                    finish(str(exc), failed=True)


def documents(demo):
    title("文档管理", "查阅原文、分块和索引信息。" if demo else "管理上传文件、索引状态和版本历史。",
          "隔离语料" if demo else "实时文档库")
    if demo:
        return samples()
    enabled = status()["embedding"]
    if "notice" in st.session_state:
        msg, error = st.session_state.pop("notice")
        (st.warning if error else st.success)(msg)
    if not enabled:
        st.warning("后端未配置向量模型密钥，可上传文件，暂不能构建索引。")
    with st.container(border=True, key="folder"):
        a, b, c = st.columns([2,1,1])
        strategy = a.selectbox("分块方式",list(METHODS),format_func=METHODS.get)
        size = b.number_input("窗口长度",1,4096,500)
        overlap = c.number_input("重叠字符",0,size-1,min(100,size-1))
        opts = dict(strategy=strategy,chunk_size=size,overlap=overlap)
    upload(opts, enabled)
    a, b = st.columns([5,1])
    with a:
        heading("文档列表","仅显示已纳入生命周期管理的文件")
    b.button("刷新列表")
    rows = request("/console/documents")
    if not rows:
        st.info("暂无文档，请上传 PDF 或 TXT。")
        return
    table(["原文件名","最新版本","最新状态","生效版本","生效片段","文件大小"],
          [[filename(r), r["latest_version_id"][:8], STATES[r["status"]], (r["active_version_id"] or "—")[:8],
            r["active_chunks"] or "—", f'{r["file_size"]:,} B'] for r in rows])
    names = {r["document_id"]:filename(r)+"　·　"+r["document_id"][:8] for r in rows}
    target = st.session_state.pop("next_doc",None)
    if target in names:
        st.session_state.selected_doc = target
    uid = st.selectbox("查看文档详情",list(names),format_func=names.get,key="selected_doc")
    manage(request("/documents/"+uid),opts,enabled)
