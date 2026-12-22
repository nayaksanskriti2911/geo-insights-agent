"""Agent v2 as a graph: input guard -> route -> tool -> grounding check -> output guard.

Written against the LangGraph API (StateGraph, add_node, add_edge, add_conditional_edges, END,
compile().invoke). If `langgraph` is installed it is used; otherwise a minimal compatible runner
(MiniGraph, below) executes the same graph so the project runs and is tested offline.

Compared with v1 (agent.py), v2 adds hybrid retrieval with reranking, context-window packing,
PII masking, prompt-injection screening, grounding/abstention and an optional web-research tool.

    python -m geo_insights.graph "What is the idle fee?"
"""
import json
import os
import re
import sys
from typing import Any, TypedDict

from . import agent
from .guardrails import ABSTAIN_MESSAGE, find_pii, mask_pii, screen_context
from .retrieval import HybridRetriever, pack_context

ABSTAIN_THRESHOLD = 0.2  # tuned on the dev split (scripts/run_retrieval_eval.py)

try:  # pragma: no cover - exercised in the optional CI job
    from langgraph.graph import END, StateGraph
    BACKEND = "langgraph"
except ImportError:
    BACKEND = "minigraph"
    END = "__end__"

    class StateGraph:  # noqa: D401 - small LangGraph-compatible subset
        """Minimal stand-in for langgraph.graph.StateGraph (same method names and semantics)."""

        def __init__(self, state_type):
            self.nodes, self.edges, self.cond, self.entry = {}, {}, {}, None

        def add_node(self, name, fn):
            self.nodes[name] = fn

        def add_edge(self, src, dst):
            self.edges[src] = dst

        def add_conditional_edges(self, src, fn, mapping):
            self.cond[src] = (fn, mapping)

        def set_entry_point(self, name):
            self.entry = name

        def compile(self):
            graph = self

            class _Compiled:
                def invoke(self, state, max_steps: int = 25):
                    state, node = dict(state), graph.entry
                    for _ in range(max_steps):
                        state.update(graph.nodes[node](state) or {})
                        if node in graph.cond:
                            fn, mapping = graph.cond[node]
                            node = mapping[fn(state)]
                        else:
                            node = graph.edges[node]
                        if node == END:
                            return state
                    raise RuntimeError("graph did not finish")
            return _Compiled()


class AgentState(TypedDict, total=False):
    question: str
    clean_question: str
    pii_found: list
    tool: str
    args: dict
    result: Any
    context: str
    context_tokens: int
    dropped_chunks: int
    grounded: bool
    answer: str
    source: str


_RETRIEVER = None


def retriever():
    global _RETRIEVER
    _RETRIEVER = _RETRIEVER or HybridRetriever()
    return _RETRIEVER


# ----------------------------------------------------------------------------- tools added in v2
def search_docs_v2(query: str, k: int = 3, budget_tokens: int = 300):
    hits = retriever().search(query, k=k)
    safe, dropped = screen_context(hits)
    context, used = pack_context(safe, budget_tokens)
    return {"hits": [{"citation": h.chunk.citation, "text": mask_pii(h.chunk.text), "score": round(h.score, 3)}
                     for h in safe],
            "context": mask_pii(context), "context_tokens": used, "dropped": len(dropped),
            "grounding": retriever().grounding_score(query), "source": "kb/ (hybrid BM25 + dense, reranked)"}


def web_search(query: str, max_results: int = 3):
    """Web research via Tavily when TAVILY_API_KEY is set (pip install tavily-python)."""
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        return {"error": "Web search is not configured (set TAVILY_API_KEY).", "source": "tavily"}
    try:  # pragma: no cover - needs network + key
        from tavily import TavilyClient
        res = TavilyClient(api_key=key).search(query, max_results=max_results)
        return {"hits": [{"citation": r["url"], "text": r["content"]} for r in res.get("results", [])],
                "source": "tavily web search"}
    except Exception as e:  # pragma: no cover
        return {"error": f"Web search failed: {e}", "source": "tavily"}


TOOLS = {**agent.TOOLS, "search_docs": search_docs_v2, "web_search": web_search}
WEB = re.compile(r"on the web|search the web|internet|latest news|online", re.I)


# ----------------------------------------------------------------------------- nodes
def guard_input(state: AgentState):
    q = state["question"]
    return {"clean_question": mask_pii(q), "pii_found": [f.kind for f in find_pii(q)]}


def retrieval_query(masked: str) -> str:
    """Drop clauses that only carry masked PII ("my email is [EMAIL]") so they don't skew retrieval."""
    parts = [p for p in re.split(r"[,.;!?]", masked) if p.strip()]
    keep = [p for p in parts if not re.search(r"\[(EMAIL|PHONE|PAN|AADHAAR|CARD)\]", p)]
    return " ".join(keep).strip() or masked


def route(state: AgentState):
    q = state["clean_question"]
    if WEB.search(q):
        return {"tool": "web_search", "args": {"query": q}}
    tool, args = agent.plan(q)
    if tool == "search_docs":
        args = {"query": retrieval_query(q)}
    return {"tool": tool, "args": args}


def run_tool(state: AgentState):
    res = TOOLS[state["tool"]](**state["args"])
    out = {"result": res, "source": res.get("source")}
    if state["tool"] == "search_docs":
        out.update(context=res["context"], context_tokens=res["context_tokens"], dropped_chunks=res["dropped"])
    return out


def ground(state: AgentState):
    tool, res = state["tool"], state["result"]
    if "error" in res:
        return {"grounded": False, "answer": res["error"]}
    if tool == "search_docs":
        if not res["hits"] or res["grounding"] < ABSTAIN_THRESHOLD:
            return {"grounded": False, "answer": ABSTAIN_MESSAGE}
        best = res["hits"][0]
        return {"grounded": True, "answer": f"{best['text']} [source: {best['citation']}]"}
    if tool == "web_search":  # pragma: no cover - needs a key
        best = res["hits"][0] if res.get("hits") else None
        return {"grounded": bool(best), "answer": f"{best['text']} [source: {best['citation']}]" if best else ABSTAIN_MESSAGE}
    return {"grounded": True, "answer": agent.compose(tool, state["args"], res)}


def guard_output(state: AgentState):
    return {"answer": mask_pii(state["answer"])}


def build_graph():
    g = StateGraph(AgentState)
    for name, fn in [("guard_input", guard_input), ("route", route), ("run_tool", run_tool),
                     ("ground", ground), ("guard_output", guard_output)]:
        g.add_node(name, fn)
    g.set_entry_point("guard_input")
    g.add_edge("guard_input", "route")
    g.add_edge("route", "run_tool")
    g.add_edge("run_tool", "ground")
    g.add_edge("ground", "guard_output")
    g.add_edge("guard_output", END)
    return g.compile()


_GRAPH = None


def ask(question: str):
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    s = _GRAPH.invoke({"question": question})
    return {"question": question, "tool": s["tool"], "args": s["args"], "answer": s["answer"],
            "grounded": s["grounded"], "pii_found": s["pii_found"], "source": s.get("source"),
            "context_tokens": s.get("context_tokens"), "backend": BACKEND}


if __name__ == "__main__":
    print(json.dumps(ask(" ".join(sys.argv[1:]) or "What is the idle fee?"), indent=2))
