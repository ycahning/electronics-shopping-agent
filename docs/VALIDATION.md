# Validation and M2 acceptance

We narrowed the proposal's scope of three to five product categories to Electronics by the November Project Update. This let the team verify product joins, review attribution, and real checkpoint integration on a substantial catalog. The six requirements below use that updated scope.

## Acceptance evidence

| M2 requirement | Evidence and expected behavior |
| --- | --- |
| **FR-01** Discover and personalize | [Catalog tests](../test_electronics.py) check that a `$15.00` ceiling includes `$15.00`, excludes `$15.01`, and keeps missing and range prices pending. The [goal-loop tests](../test_goal_loop.py) cover explicit history use, while the [checkpoint verifier](../integration/verify_checkpoints.py) compares four user/model/Top-N outputs to the original ASIN order. |
| **FR-02** Multi-turn constraints | [State tests](../test_state_constraints.py) cover budget changes, exclusions, and preserved search terms. In a real-catalog regression, the `$40` to `$15` edit removes an over-budget product and the updated list yields a `$5.96` price difference. Two targeted live ordinal replays also passed. |
| **FR-03** Grounded comparisons | [Goal-loop tests](../test_goal_loop.py) and [citation tests](../test_decision_citations.py) cover product-scoped evidence, review gaps, and unavailable data. December live cases checked reviews and selected the `$24.99` item over the `$29.99` item using the requested catalog-price fallback. Both left underwater suitability unresolved. |
| **NFR-01** Provenance integrity | [Catalog tests](../test_electronics.py) reject stale exports and tool requests for the wrong snapshot. [Citation tests](../test_decision_citations.py) reject cross-product and fabricated references. The full review-to-catalog audit found zero orphan ASINs. |
| **NFR-02** Bounded execution | [Catalog audit tests](../test_audit_catalog.py) and [goal-loop tests](../test_goal_loop.py) cover bounded pagination, candidate scope, review limits, repeated actions, and verified partial results. A main candidate page caps at 25 products and a review response at 12 total excerpts and four per product. |
| **NFR-03** State integrity | [Storage tests](../test_storage.py) cover session isolation, cross-connection submission claims, duplicate prevention, and rejection of stale publication. [UI tests](../test_ui.py) check that a Streamlit rerun preserves published state without repeating the tool actions. |

## Verified runs

| Verification layer | Recorded result and scope |
| --- | --- |
| Public GitHub CI | The [source-only workflow for `89863c8`](https://github.com/ycahning/electronics-shopping-agent/actions/runs/44827349147) passed Ruff and pytest. **128 tests and 15 subtests passed**, with **10 catalog-dependent skips**. Scripted providers and synthetic fixtures cover logic and edge cases in this job. |
| Exact source with real assets | On December 1, an isolated extraction of `89863c8` with the authorized catalog and matching exports passed **138 tests and 15 subtests**. This suite checks real catalog-backed behavior with controlled application inputs. |
| Original checkpoint integration | **9 of 9 checks passed**. Two known users, both models, and Top-5 and Top-10 were represented in four independently compared requests. The checks also cover unknown history, cache labeling, catalog alignment and review joins. |
| Real Ollama through Streamlit AppTest | On December 1, **3 of 3 selected scenarios passed across 4 turns** on `89863c8`. Compound discovery and direct ASIN comparison used actual Electronics inputs. The empty-versus-outage case paired a real empty search with an injected catalog failure. Ten other cases were outside this targeted run. |
| Actual browser | On November 19, the team ran the compound request through the local production Streamlit page. The page displayed two catalog products, the `$5.00` price difference, a qualified price choice, and the review coverage limit. This browser run is separate from AppTest. |

During the submission recheck, a fresh installation from the lockfile and local package cache started the synthetic Streamlit server on the documented port. Both pytest runs reproduced their counts. The checkpoint verifier and the three selected live scenarios also passed again.

Earlier live runs covered different revisions and scopes. The initial full suite passed 10 of 13 cases, the focused evidence and ordinal retest passed 7 of 8, and the targeted review-policy retest passed 3 of 3. In a separate controlled observation test, relevant first-round excerpts led to one review lookup. Replacing that first result with unrelated comments on the same task led to a second lookup and a relevant real excerpt. The controlled result checks behavior under a changed observation. The December replay checks behavior on the published source and selected authentic inputs.

The catalog audit checked the CSV schema, unique parent ASINs, price and rating types and ranges, and review source lines. The export had 209,379 unique raw product IDs, including 209,372 titled products. Of the titled products, 95,728 (45.7%) had unknown prices and four lacked an available average rating. The sample contained 48,339 unique source excerpts across 30,471 catalog products, with no orphan joins. These totals and the catalog timing results are in the [benchmark record](../benchmarks/results/catalog_scaling.json).

The December replay used `qwen3:4b-q4_K_M` with Ollama model digest `2bfd38a7daaf4b1037efe517ccb73d1a3bbd4822cf89f1a82be1569050a114e0`. In the conditional comparison, a later real model request received the two product IDs and the review-tool result before the model proposed a price decision. The app independently checked the `$24.99` and `$29.99` prices and kept the suitability claim unresolved. The four turns took 4.12–21.60 seconds. See [scaling](SCALING.md) for the separate catalog measurements.

## Run the checks

### Source-only lint and tests

Run these commands from the repository root.

```bash
uv sync --locked --all-extras --dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync python -m pytest -q -rs
```

### Real-catalog tests and checkpoint parity

Follow the [test asset layout](ASSETS.md#prepare-assets-for-the-test-suite) before rerunning pytest with real data. Set up the checkpoint Python environment and both example-user variables for the parity check. The verifier compares the adapter to the original functions in separate calls.

```bash
mkdir -p artifacts/local
uv run --no-sync python -m pytest -q -rs
uv run --no-sync python -m integration.verify_checkpoints \
  --recommender "$SHOPPING_AGENT_RECOMMENDER" \
  --recommender-python "$SHOPPING_AGENT_RECOMMENDER_PYTHON" \
  --report artifacts/local/checkpoints.json
```

### Live Ollama replay

Start the local model and configure the assets as described in [real-asset setup](ASSETS.md). The harness fingerprints the checkpoints, so it requires the full bundle even for the three catalog-led scenarios. It exercises the Streamlit entry point with AppTest and writes a local trace.

```bash
mkdir -p artifacts/local
uv run --no-sync python -m integration.verify_goal_loop \
  --recommender "$SHOPPING_AGENT_RECOMMENDER" \
  --recommender-python "$SHOPPING_AGENT_RECOMMENDER_PYTHON" \
  --review-snapshot "$SHOPPING_AGENT_REVIEW_SNAPSHOT" \
  --ollama-model qwen3:4b-q4_K_M \
  --only compound-discovery-evidence-choice,empty-vs-outage,exact-asin-conditional-price \
  --output artifacts/local/goal-loop.json
```

Remove `--only` after configuring both example-user variables to run the full suite. Model behavior and latency can vary. Keep the generated traces in the ignored local output directory because they may contain real review data or history-derived fields. To inspect the interface in a browser, start the app and use the compound request in the [README](../README.md#run-with-real-electronics-data).

The historical fixed-flow comparison in [`integration.verify_agent_loop`](../integration/verify_agent_loop.py) requires the original authorized baseline ZIP at the ignored path `reference/pre-loop-shopping-agent.zip` for `--before-repair` and `--compare-fixed`. Training the recommenders again requires the team's original training environment and data. The ranking metrics in the report measure sampled next-item ranking, while the Agent cases measure conversation behavior, state, and evidence.
