"""Browser console. The default demo only reads simulated public data."""
from pathlib import Path

import streamlit as st

from ui.common import ApiError, icon
from ui.comparison import compare


def main():
    st.set_page_config(page_title="企业知识库智能问答系统", page_icon=":material/layers:", layout="wide",
                       initial_sidebar_state="expanded")
    st.html(Path(__file__).with_name("ui") / "theme.css")
    state = st.session_state
    if "page" not in state:
        state.page = "检索策略对比"
    if "mode_value" not in state:
        state.mode_value = "模拟演示"
    if state.get("open_case"):
        state.page = "检索策略对比"
        state.mode_value = "模拟演示"
    with st.sidebar:
        st.html(f'<div class="brand"><i>{icon("logo",28)}</i><div>企业知识库<small>智能问答系统</small></div></div>')
        st.html('<div class="navgroup">工作台</div>')
        nav = [("知识库问答","forum"), ("检索策略对比","compare_arrows"), ("文档管理","folder_open"), ("实验评测看板","bar_chart")]
        for name, glyph in nav:
            st.button(name, key="nav_"+glyph, icon=f":material/{glyph}:", width="stretch",
                      type="primary" if state.page==name else "tertiary",
                      on_click=state.update, args=({"page":name},))
        st.html('<div class="navgroup line">数据源</div>')
        mode = st.segmented_control("工作模式", ["模拟演示","实时服务"], required=True,
                                    key="mode_value", label_visibility="collapsed", width="stretch")
        demo = mode=="模拟演示"
        if demo:
            st.html('<div class="sourcebox"><b>模拟企业知识库</b><p>30 份文档 · 100 道评测题</p><small>本地只读，无需密钥</small></div>')
        else:
            st.caption("连接本地 FastAPI。提交在线请求可能产生模型费用。")
    try:
        if state.page == "检索策略对比":
            compare(demo)
        elif state.page == "知识库问答":
            from ui.questions import questions
            questions(demo)
        elif state.page == "文档管理":
            from ui.documents import documents
            documents(demo)
        else:
            from ui.dashboard import dashboard
            dashboard()
    except ApiError as exc:
        st.error(str(exc))


main()
