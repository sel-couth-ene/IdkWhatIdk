"""The orchestrator: one supervisor that decides which sub-agent runs next.

    START -> mapper -> supervisor -+-> listener ----------------------------> supervisor
                                   +-> prober -> selector -> ask_student* -> diagnoser -> supervisor
                                   +-> compass_writer -> review* -+-> listener (student says "you missed X")
                                                                   +-> END
    (* = human-in-the-loop interrupt)
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import belief as B
from .agents import (LLM, make_compass_writer, make_diagnoser, make_listener,
                     make_mapper, make_prober, selector)
from .state import GraphState

MAX_TURNS = 12          # session budget - stop before the student gets tired
STOP_ENTROPY = 1.0      # bits; below this for every concept, we know enough
MIN_EIG = 0.05          # stop when even the best probe barely tells us anything


def supervisor(state: GraphState) -> GraphState:
    """Routing policy. Deterministic on purpose: debuggable, and cheap.
    (Swap in an LLM router later if you want it to read the room.)"""
    if state.get("done"):
        return {"next": "end"}
    if len(state.get("student_text", [])) > state.get("listened_upto", 0):
        return {"next": "listener"}  # free disclosure first - it beat scripted questions in Brockbank
    max_h = max(B.entropy(p) for p in state["belief"].values())
    best = max((p["eig"] for p in state.get("candidates") or []), default=1.0)
    if state.get("turns", 0) < MAX_TURNS and max_h > STOP_ENTROPY and best > MIN_EIG:
        return {"next": "prober"}
    return {"next": "compass_writer"}


def ask_student(state: GraphState) -> GraphState:
    """Interrupt: show the probe, wait for {text, confidence}. Attempt first, no answer shown."""
    reply = interrupt({"probe": state["current_probe"]["text"],
                       "ask": "Have a go (guessing is great), then rate confidence 1-5."})
    return {"answer": reply}


def review(state: GraphState) -> GraphState:
    """Interrupt: student accepts/rejects compass items and can add 'you missed...' text."""
    reply = interrupt({"compass": state["compass"],
                       "ask": "Which of these are really you? Anything we missed?"})
    status = reply.get("status", {})
    compass = [{**c, "status": status.get(c["concept_id"], "accepted")} for c in state["compass"]]
    extra = reply.get("missed", "").strip()
    return {"compass": compass, "student_text": [extra] if extra else [], "done": not extra}


def build_graph(llm: LLM = None, checkpointer=None):
    g = StateGraph(GraphState)
    g.add_node("mapper", make_mapper(llm))
    g.add_node("supervisor", supervisor)
    g.add_node("listener", make_listener(llm))
    g.add_node("prober", make_prober(llm))
    g.add_node("selector", selector)
    g.add_node("ask_student", ask_student)
    g.add_node("diagnoser", make_diagnoser(llm))
    g.add_node("compass_writer", make_compass_writer(llm))
    g.add_node("review", review)

    g.add_edge(START, "mapper")
    g.add_edge("mapper", "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"], {
        "listener": "listener", "prober": "prober",
        "compass_writer": "compass_writer", "end": END})
    g.add_edge("listener", "supervisor")
    g.add_edge("prober", "selector")
    g.add_conditional_edges("selector", lambda s: "ask_student" if s.get("current_probe") else "compass_writer",
                            {"ask_student": "ask_student", "compass_writer": "compass_writer"})
    g.add_edge("ask_student", "diagnoser")
    g.add_edge("diagnoser", "supervisor")
    g.add_edge("compass_writer", "review")
    g.add_conditional_edges("review", lambda s: "end" if s.get("done") else "listener",
                            {"listener": "listener", "end": END})
    return g.compile(checkpointer=checkpointer or InMemorySaver())
