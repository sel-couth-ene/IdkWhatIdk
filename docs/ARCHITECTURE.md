# IdkWhatIdk: architecture

**One concern:** *"I don't know what I don't know. Help me find my confusion."*

**One orchestrator** (a LangGraph supervisor) that calls focused sub-agents. Its only output is a
**Confusion Compass**: a short ranked list of specific questions the student *should* be asking,
each backed by evidence from their own answers. Answering those questions is out of scope for v1.
That's a different problem, and you can paste the compass into any tutor.

---

## 1. What changed from the first draft

| First draft | Refined | Why |
|---|---|---|
| 7 sub-agents, plus specialist answerers | **5 LLM agents, 2 code nodes, 2 human checkpoints** | The concern is *finding* confusion, not resolving it. Answering moves to v2. |
| Confusion-detector reads what you wrote | **Mapper builds the territory first** | You can't find an unknown unknown by reading what the student wrote, because by definition they didn't write it. You need a map of what *should* be known and then you diff against it. |
| Belief-state agent + belief-update agent | **Belief state lives in graph state; updates are Bayesian code** | State isn't an agent. Two LLMs keeping one model in sync is a bug farm. |
| Information-gain selector (agent) | **Selector is pure code** (exact expected entropy reduction) | Deterministic, cheap, testable. The LLM generates candidates and math picks between them. |
| Comprehension-check agent | **Diagnoser** grades each answer *with self-rated confidence* | The signal that matters is **confidence × correctness**. *Wrong + confident* = misconception, the unknown unknown that matters most. |
| 3 states (solid / shaky / unmet) | **4 states: solid / shaky / misconception / unaware** | Separates *known* unknowns (shaky) from both kinds of *unknown* unknowns. |
| Fixed "deep" questions | **Probe types with a learned disclosure yield** | Brockbank: deep prompts lost to small talk and free chat. A question is only worth the disclosure it gets, so the system learns which probe types actually get *this* student to open up. |

## 2. The graph

```mermaid
flowchart TD
    START([start]) --> mapper
    mapper["🗺️ Mapper<br/><i>LLM · builds concept map + rubrics + hidden prereqs</i>"] --> supervisor
    supervisor{"🧭 Supervisor<br/><i>orchestrator · routing policy</i>"}

    supervisor -- "new free text" --> listener["👂 Listener<br/><i>LLM · hedges, hand-waving, contradictions</i>"]
    listener --> supervisor

    supervisor -- "uncertainty high<br/>& budget left" --> prober["❓ Prober<br/><i>LLM · writes candidate probes</i>"]
    prober --> selector["📐 Selector<br/><i>code · expected info gain × disclosure yield</i>"]
    selector -- "best probe" --> ask[/"🙋 Ask student<br/><i>interrupt · attempt first + confidence 1-5</i>"/]
    selector -- "nothing new to ask" --> compass
    ask --> diagnoser["🔬 Diagnoser<br/><i>LLM · grade vs rubric → obs, root cause</i>"]
    diagnoser -- "Bayesian update<br/>+ yield update" --> supervisor

    supervisor -- "confident enough<br/>or out of budget" --> compass["🧭 Compass writer<br/><i>LLM · gaps → questions in your voice</i>"]
    compass --> review[/"🙋 Review<br/><i>interrupt · 'that's me' / 'not me' / 'you missed…'</i>"/]
    review -- "you missed X" --> listener
    review -- "accepted" --> END([end])

    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
    classDef code fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef human fill:#fef3c7,stroke:#d97706,color:#451a03
    classDef orch fill:#dcfce7,stroke:#16a34a,color:#052e16
    class mapper,listener,prober,diagnoser,compass llm
    class selector code
    class ask,review human
    class supervisor orch
```

Purple = LLM sub-agent · Blue = deterministic code · Amber = human-in-the-loop (`interrupt()`) · Green = orchestrator.

The auto-generated version (`python scripts/demo.py --mermaid`) is in [`graph.mmd`](graph.mmd) / [`graph.png`](graph.png).

## 3. The nodes

| Node | Kind | Reads | Writes | Its single job |
|---|---|---|---|---|
| **Mapper** | LLM, runs once | topic, material | `concepts`, prior `belief` | Map the territory: 5–15 concepts, a prereq graph, and a **rubric** per concept. Explicitly asks for *assumed-but-unstated* prerequisites, because that's where unknown unknowns live. |
| **Supervisor** | code (LLM optional later) | everything | `next` | Free text waiting → Listener. Uncertainty high + budget left → Prober. Otherwise → Compass. |
| **Listener** | LLM | new `student_text` | `belief`, `diagnoses` | Passive detection from whatever the student writes (the original "confusion detector"). Told explicitly that **fluency ≠ understanding**. |
| **Prober** | LLM | top-k uncertain concepts | `candidates` | Write short, guess-friendly probes across six types: `explain_back`, `predict`, `apply`, `contrast`, `concrete`, `why_deep`. |
| **Selector** | code | `candidates`, `belief`, `probe_yield` | `current_probe` | `argmax EIG`, where `EIG = yield × (H(belief) − E[H(belief | answer)])`, tie-broken toward high P(unknown unknown). Never repeats a (concept, type) pair. |
| **Ask student** | interrupt | `current_probe` | `answer` | Student **attempts first** and rates confidence. Nothing is graded or shown back. |
| **Diagnoser** | LLM | probe, answer, rubric | `belief`, `probe_yield`, `diagnoses` | Map (correct?, confidence) → one of 5 observations, flag evasive answers as *uninformative*, trace the **root cause** to a prerequisite. |
| **Compass writer** | LLM | `belief`, `diagnoses` | `compass` | Turn each gap into one specific question **in the student's voice**, ranked by P(misconception + unaware). |
| **Review** | interrupt | `compass` | `compass.status`, `student_text` | Student confirms or rejects each item. *"You missed X"* loops back through the Listener. |

## 4. The belief model (`idkwhatidk/belief.py`)

Per concept: `P(solid, shaky, misconception, unaware)`.

The Diagnoser produces one observation: `right_confident · right_unsure · wrong_confident · wrong_unsure · blank`.

```
                 right_conf  right_unsure  wrong_conf  wrong_unsure  blank
solid               .70         .15          .05          .05        .05
shaky               .15         .35          .10          .30        .10
misconception       .05         .05          .70          .15        .05
unaware             .02         .08          .10          .30        .50
```

* **Update:** Bayes' rule. An evasive answer (`informative=false`) leaves the belief unchanged, which is exactly Brockbank's "deep question, shallow disclosure."
* **Disclosure yield:** each probe type has a Beta(a, b) posterior over "does this type get a real answer." It is updated on every diagnosis and multiplies EIG. `concrete` and `apply` start higher than `why_deep` (Brockbank's small-talk result). The student's own data then takes over.
* **Root cause:** if the Diagnoser says an error really comes from a prerequisite, that prerequisite's belief resets to the prior, which puts it back on the table.
* **Stop:** every concept below 1 bit of entropy, **or** best EIG < 0.05, **or** 12 probes (fatigue budget).

## 5. Brockbank → design rules

| Finding | Design rule |
|---|---|
| Free chat beat prompted questions | Supervisor **always processes free text first**; probes are chosen adaptively, not from a fixed list. |
| Deep questions ≤ the disclosure they elicit | **Disclosure yield** is a first-class term in the selector and is learned per student. |
| Partner chattiness predicted accuracy | Maximise student output: short, low-stakes, guess-friendly probes. Treat "idk" as an informative `blank` and never penalise it. |
| Neuroticism under-attributed (people hide it) | Students hide confusion, so **never rely on self-report alone**. The confidence × correctness *mismatch* is the detector. |
| Extraversion over-attributed (loud reads as more) | Fluent or verbose answers get over-credited, so the Diagnoser grades **against the rubric**, and the Listener is told fluency ≠ understanding. |
| Similarity / projection effects | The LLM projects *its own* understanding, so grading is anchored to the Mapper's rubric, not "what I'd say." |

## 6. Interfaces

```python
from idkwhatidk.graph import build_graph
graph = build_graph(llm=my_llm)   # my_llm(system_prompt: str, user_json: str) -> dict
```

`llm=None` runs deterministic stubs, so the routing, interrupts and math can be tested without an API key:

```bash
pip install -r requirements.txt
python scripts/demo.py
```

## 7. v1 → v2

* **v1 (this):** find confusion → Confusion Compass. One subject, one month, log every probe → answer → diagnosis.
  Metric: % of compass items the student confirms as real, and % they say they *wouldn't have named themselves*.
* **v2:** add a `resolver` node after Review that routes accepted items to specialists (math, code-exec, textbook RAG, Socratic tutor), plus a re-probe step to check that the gap closed.
* **v2:** fit the likelihood table and yield priors from logged sessions instead of hand-setting them.
