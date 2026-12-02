"""Run the graph end-to-end with stub agents and scripted student replies.

    python scripts/demo.py            # run the demo session
    python scripts/demo.py --mermaid  # print the LangGraph mermaid diagram
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.types import Command  # noqa: E402

from idkwhatidk import belief as B  # noqa: E402
from idkwhatidk.graph import build_graph  # noqa: E402

graph = build_graph()

if "--mermaid" in sys.argv:
    print(graph.get_graph().draw_mermaid())
    sys.exit()

cfg = {"configurable": {"thread_id": "demo"}}
SCRIPTED = [  # what our pretend student types back
    {"text": "the derivative tells you the slope of the loss", "confidence": 5},
    {"text": "idk", "confidence": 1},
    {"text": "it's wrong to multiply them, you add the gradients I think", "confidence": 4},
    {"text": "you go backwards because forward is wrong somehow", "confidence": 2},
]
i = 0
out = graph.invoke({"topic": "backprop",
                    "material": "derivatives, chain rule, computational graph, backprop",
                    "student_text": ["I guess backprop is sort of like the chain rule but backwards?"]}, cfg)
while "__interrupt__" in out:
    payload = out["__interrupt__"][0].value
    if "probe" in payload:
        reply = SCRIPTED[i % len(SCRIPTED)]; i += 1
        print(f"\nPROBE  > {payload['probe']}\nANSWER > {reply['text']}  (conf {reply['confidence']})")
    else:
        print("\n=== CONFUSION COMPASS ===")
        for c in payload["compass"]:
            print(f"[{c['kind']:>13}] {c['question']}")
        reply = {"missed": ""}
    out = graph.invoke(Command(resume=reply), cfg)

print("\n=== final belief (P[unknown-unknown]) ===")
for cid, p in out["belief"].items():
    print(f"{out['concepts'][cid]['name']:>20}: danger={B.danger(p):.2f}  H={B.entropy(p):.2f} bits")
print("probe yields:", {k: round(B.yield_mean(v), 2) for k, v in out["probe_yield"].items()})
