"""Run the Portfolio Builder on Streamlit with Streamlit."""

from pathlib import Path
from uuid import uuid4

from langgraph.types import Command
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
import streamlit as st

from app.portfolio_graph import build_graph
from app.portfolio_tools import NAMES, load_snapshot


MODEL = Path(__file__).resolve().parent / "models" / "portfolio_builder.json.gz"
st.set_page_config(page_title="Portfolio Builder", layout="wide")


@st.cache_data
def load_model(path, modified_at):
    return load_snapshot(path)


def show_run(result, graph, config):
    tickers = result["tickers"]
    variant = {"raw": "원본", "rmt": "RMT"}[result["variant"]]
    st.caption(f"평가 요청 · {result['as_of']} · {variant} 공분산 · {' · '.join(tickers)}")

    overview, weights, clusters, trace = st.tabs(["위험 심사", "종목별 비중", "군집", "실행 기록"])
    with overview:
        rows = []
        for name, review in result["risk"].items():
            rows.append({
                "전략": NAMES[name],
                "최대 비중 종목": review["concentration"]["ticker"],
                "최대 비중": f"{review['concentration']['weight']:.2%}",
                "2008 최대 낙폭": f"{review['crisis_loss']['2008']:.2%}",
                "2020 최대 낙폭": f"{review['crisis_loss']['2020']:.2%}",
                "심사": " / ".join(review["reasons"]) or "통과",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "위기 시나리오는 선택한 비중을 기간 초에 배정해 연말까지 보유한 가정입니다. "
            f"거래비용 제외 · 사용자 낙폭 한도 {result['loss_limit']:.0%}"
        )
        status = result["status"]
        if status == "blocked":
            st.error("모든 포트폴리오가 위험 심사에서 반려됐습니다.")
        elif status == "review":
            with st.form(f"approval_{config['configurable']['thread_id']}"):
                selected = st.multiselect(
                    "승인할 포트폴리오", options=result["eligible"], format_func=NAMES.get,
                    default=result["eligible"],
                )
                approve_col, decline_col = st.columns(2)
                submit = approve_col.form_submit_button("선택 승인", type="primary")
                decline = decline_col.form_submit_button("승인 없이 종료")
            if submit or decline:
                st.session_state["portfolio_result"] = graph.invoke(
                    Command(resume=selected if submit else []), config=config
                )
                st.rerun()
        elif status == "approved":
            st.success("승인 · " + ", ".join(NAMES[name] for name in result["approved"]))
        else:
            st.info("승인 없이 종료했습니다.")

    with weights:
        frame = pd.DataFrame({NAMES[name]: series for name, series in result["allocations"].items()})
        st.bar_chart(frame, horizontal=True)
        st.dataframe(frame.style.format("{:.2%}"), width="stretch")

    with clusters:
        data = result["explanation"]
        first, second = st.columns([2, 1])
        with first:
            st.subheader("HRP 계층 트리")
            fig = Figure(figsize=(7.5, max(3.0, len(data["labels"]) * 0.25)), layout="constrained")
            ax = fig.subplots()
            dendrogram(np.array(data["linkage"]), labels=data["labels"], orientation="right", ax=ax)
            ax.set_xlabel("Correlation distance")
            st.pyplot(fig)
        with second:
            st.subheader("NCO 군집 소속")
            members = sorted(data["clusters"].items(), key=lambda item: (item[1], item[0]))
            st.dataframe(pd.DataFrame(members, columns=["ETF", "군집"]), hide_index=True)

    with trace:
        for step in result["trace"]:
            tools = ", ".join(step["tools"])
            label = f"{step['agent']} · {tools}" if tools else step["agent"]
            with st.expander(label):
                st.json(step["output"])


st.title("Portfolio Builder")
st.caption("월말 ETF 배분과 2008·2020년 위기 재현 · 2025년 12월까지의 과거 데이터 · 교육용 모의 심사")
if not MODEL.is_file():
    st.error("동결 스냅샷을 찾을 수 없습니다. models/portfolio_builder.json.gz 파일을 확인하세요.")
    st.stop()

mtime = MODEL.stat().st_mtime_ns
snapshot = load_model(str(MODEL), mtime)
if st.session_state.get("portfolio_model_version") != mtime:
    st.session_state["portfolio_graph"] = build_graph(snapshot)
    st.session_state["portfolio_model_version"] = mtime
    st.session_state.pop("portfolio_result", None)

with st.sidebar:
    st.header("평가 조건")
    as_of = st.selectbox("기준 월말", sorted(snapshot["monthly"], reverse=True))
    universe = snapshot["monthly"][as_of]["tickers"]
    with st.form("portfolio_request"):
        tickers = st.multiselect("편입 ETF", options=universe, default=universe, key=f"tickers_{as_of}")
        variant = st.radio("공분산", ["raw", "rmt"], format_func={"raw": "원본", "rmt": "RMT"}.get)
        loss_pct = st.slider("위기 최대 낙폭 한도 (%)", 0, 100, 25)
        evaluate = st.form_submit_button("포트폴리오 평가", type="primary")

graph = st.session_state["portfolio_graph"]
if evaluate:
    graph = st.session_state["portfolio_graph"] = build_graph(snapshot)
    st.session_state.pop("portfolio_result", None)
    config = {"configurable": {"thread_id": uuid4().hex}}
    try:
        result = graph.invoke({
            "as_of": as_of, "variant": variant, "tickers": tickers, "loss_limit": loss_pct / 100,
        }, config=config)
    except ValueError as error:
        st.error(str(error))
    else:
        st.session_state["portfolio_config"] = config
        st.session_state["portfolio_result"] = result

if "portfolio_result" in st.session_state:
    show_run(st.session_state["portfolio_result"], graph, st.session_state["portfolio_config"])
else:
    st.info("사이드바에서 ETF와 기준 월말을 선택하고 평가를 실행하세요.")
