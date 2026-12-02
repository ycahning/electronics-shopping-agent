# Agent-use log

DSC 200 Electronics Conversational Shopping Decision Assistant

This log covers the documented Agent workstream. The team should add any separate tool use from the recommender and data workstreams before final submission.

| Tool | Role & work performed | Verification & artifacts |
| --- | --- | --- |
| Codex | Assisted with developing and revising Agent orchestration, state handling, catalog/evidence integration, validation, test suites, and source-only release prep. | Compared changes against the M2/Project Update spec, preserved original checkpoints, checked local and published Git trees, and ran fixture and asset-enabled tests. |
| Ollama (`qwen3:4b-q4_K_M`) | Proposed bounded shopping actions during runtime and ran live acceptance prompts. | Logged selected actions, tool outputs, chosen ASINs, and supporting/qualifying evidence; Python independently verified catalog fields and source ownership. |

## Failure case & how we found it

* **What went wrong:** In an earlier Codex-assisted flow, a user asked to compare underwater suitability and fall back to the cheaper item if reviews did not support it. The pipeline retrieved historical prices for both items but found no matching review excerpts, yet the final response omitted the requested price choice.
* **How we noticed:** Inspecting the acceptance trace (`agent-before-repair.json` and Goal Loop acceptance records) showed that the model was only called for initial parsing and never received the tool results afterward to decide how to finish.
* **Fix & verification:** We updated the loop to pass tool observations back to the model, modeled the price-fallback condition separately from the initial review goal, and gated any price decision behind verified evidence status while computing the price comparison in Python. In live testing, it selected the USD 24.99 item over the USD 29.99 item and explicitly disclosed that underwater suitability remained unresolved. A regression test (`test_goal_loop.py`) verifies that a review-source outage does not authorize that fallback on its own.

**Evidence & links:** [decision loop](https://github.com/ycahning/electronics-shopping-agent/blob/89863c8bdf6c3eae05284e210fec5763d78f112d/shopping_agent/decision_loop.py), [fallback and failure tests](https://github.com/ycahning/electronics-shopping-agent/blob/89863c8bdf6c3eae05284e210fec5763d78f112d/test_goal_loop.py), and [CI run](https://github.com/ycahning/electronics-shopping-agent/actions/runs/44827349147). Local artifacts include `agent-before-repair.json`, the three Goal Loop acceptance records, and the December release replay.