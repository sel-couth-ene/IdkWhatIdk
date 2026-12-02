# IdkWhatIdk
I don't know what I don't know.

One orchestrator agent (LangGraph) that calls focused sub-agents to surface the confusions you can't name yourself, and hands you a **Confusion Compass**: the specific questions you should be asking.

![architecture](docs/architecture.png)

* Architecture & design rationale: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
* Code: `idkwhatidk/` (`graph.py` orchestrator, `agents.py` sub-agents, `belief.py` Bayesian belief + info gain)

```bash
pip install -r requirements.txt
python scripts/demo.py            # end-to-end run with stub agents
python scripts/demo.py --mermaid  # print the compiled LangGraph
```
