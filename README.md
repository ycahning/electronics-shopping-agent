# Electronics Conversational Shopping Decision Assistant

This DSC 200 project helps shoppers build a budget-aware Electronics shortlist, refine it in conversation, and compare products using historical catalog facts and attributed review excerpts. The local Ollama model chooses actions from tool observations. Python verifies prices, product identity, evidence ownership, and which actions are allowed.

## Quick start with synthetic data

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root. The app uses the Python version in [`.python-version`](.python-version) and the dependency versions in [`uv.lock`](uv.lock).

```bash
uv sync --locked --all-extras --dev
SHOPPING_AGENT_MODE=fixture uv run --no-sync python -m streamlit run \
  shopping_agent/ui.py --server.address 127.0.0.1 --server.port 8503
```

Open [the Streamlit app](http://127.0.0.1:8503) and enter `Find appliances under $60`. The public checkout's fixture uses synthetic products and deterministic rules to demonstrate budget checks and conversation state. It runs without Ollama, data downloads, or checkpoint weights.

## Run with real Electronics data

Follow the [asset and Ollama setup](docs/ASSETS.md) for the historical Electronics catalog and review sample. The optional NCF and TIGER checkpoints use a separate Python environment. Catalog search works with **No history**. A configured dataset profile is available for an explicit history-based request, and the sidebar can display its original Top-N ranking.

In live mode, try these requests:

- `Find wireless earbuds under $40.`
- `Could we change the price limitation to $30?`
- `What do reviews say about number two?`
- `Find two smart plugs under $40. Check sampled reviews for underwater use. If the sample lacks relevant evidence, choose the cheaper one by catalog price.`

Expand **Run diagnostics** to inspect model actions, checked product IDs, and review coverage. Numbered references use the most recently published list in the current session. Refreshing the browser page starts a new chat session.

## Architecture

1. [**Streamlit and session state**](shopping_agent/ui.py). The app gives each browser session an ID. The [SQLite store](shopping_agent/storage.py) saves accepted shopping constraints, the active list, and completed turns by that ID.
2. [**Model-led shopping loop**](shopping_agent/decision_loop.py). Ollama receives the current request, accepted constraints, and tool observations. It proposes a structured next action or conclusion. Python validates it and executes an allowed tool, asks for clarification, or publishes the verified result.
3. [**Catalog retrieval**](shopping_agent/electronics.py) and [**optional historical ranking**](shopping_agent/recommendation.py). SQLite FTS5 and BM25 support keyword discovery. With explicit history use, the app can get ranked parent ASINs from the original NCF or TIGER checkpoint and resolve those IDs against the same catalog.
4. [**Verified presentation**](shopping_agent/presentation.py). The application resolves product references, checks catalog values and citation ownership, and distinguishes a missing price, a review coverage gap, and a data source failure.

The catalog contains historical USD values and a bounded review sample. Keyword matches can include accessories. Review excerpts describe individual experiences, and an aspect with no matching excerpt remains unverified.

## Tests and M3 evidence

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync python -m pytest -q -rs
```

- [Validation and acceptance criteria](docs/VALIDATION.md) maps the six M2 requirements to tests and separates the public CI, real-catalog, checkpoint, and live Ollama results. Public CI skips tests that require the team's catalog.
- [Scaling measurements](docs/SCALING.md) gives results from 50,000 through 209,372 titled products, the recorded timings, and a benchmark command.
- [AI-use log](docs/AI_USE_LOG.md) describes the tools used, an observed failure, how the team found it, and the change it prompted.
- [Real-asset instructions](docs/ASSETS.md) identifies the required team assets, fingerprints, and setup.

## Project credits

The team trained and evaluated the NCF and TIGER recommenders and integrated them with the conversational application. The [asset guide](docs/ASSETS.md#asset-fingerprints) records the original inference assets. The source data is [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/main.html).
