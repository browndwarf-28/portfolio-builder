"""Route the four tools through a veto and human approval in LangGraph."""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.portfolio_tools import allocate, dendrogram_data, review_risk, stress_test, validate_request


class Flow(TypedDict, total=False):
    as_of: str
    variant: str
    tickers: list[str]
    loss_limit: float
    allocations: dict
    stress: dict
    explanation: dict
    risk: dict
    eligible: list[str]
    approved: list[str]
    status: str
    trace: list[dict]


def build_graph(snapshot):
    def record(state, node, tools, result):
        return [*state.get("trace", []), {"agent": node, "tools": tools, "output": result}]

    def supervisor(state):
        fields = ("as_of", "variant", "tickers", "loss_limit")
        request = {key: state[key] for key in fields}
        validate_request(snapshot, **request)
        return {"trace": record(state, "Supervisor", ["validate_request"], request)}

    def allocation(state):
        month = snapshot["monthly"][state["as_of"]]
        result = allocate(month, state["variant"], state["tickers"])
        return {"allocations": result, "trace": record(state, "Allocation", list(result), result)}

    def stress(state):
        result = stress_test(snapshot["crisis"], state["allocations"])
        return {"stress": result, "trace": record(state, "Stress", ["stress_test", "max_drawdown"], result)}

    def explanation(state):
        model = snapshot["monthly"][state["as_of"]]["variants"][state["variant"]]
        result = dendrogram_data(model, state["tickers"])
        return {"explanation": result, "trace": record(state, "Explainer", ["dendrogram_data"], result)}

    def risk(state):
        result = review_risk(state["allocations"], state["stress"], state["loss_limit"])
        eligible = [name for name, review in result.items() if not review["reasons"]]
        return {
            "risk": result,
            "eligible": eligible,
            "status": "review" if eligible else "blocked",
            "trace": record(state, "Risk", ["concentration", "review_risk"], result),
        }

    def approval(state):
        reply = interrupt({"eligible": state["eligible"]})
        if not isinstance(reply, list) or any(name not in state["eligible"] for name in reply):
            raise ValueError("위험 심사를 통과한 포트폴리오만 승인할 수 있습니다.")
        approved = list(dict.fromkeys(reply))
        status = "approved" if approved else "declined"
        return {
            "approved": approved,
            "status": status,
            "trace": record(state, "Human review", [], {"status": status, "approved": approved}),
        }

    graph = StateGraph(Flow)
    for name, action in (
        ("supervisor", supervisor), ("allocation", allocation), ("stress", stress),
        ("explanation", explanation), ("risk", risk), ("approval", approval),
    ):
        graph.add_node(name, action)
    path = [START, "supervisor", "allocation", "stress", "explanation", "risk"]
    for before, after in zip(path[:-1], path[1:], strict=True):
        graph.add_edge(before, after)
    graph.add_conditional_edges("risk", lambda state: state["status"], {"review": "approval", "blocked": END})
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=InMemorySaver())
