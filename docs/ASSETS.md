# Electronics assets and local setup

The [public quick start](../README.md#quick-start-with-synthetic-data) uses a synthetic fixture. The real app requires the team's Electronics serving files. Course staff or other authorized reviewers can contact the submitting team through the course to request the matching bundle and, if needed, the two example dataset IDs. The [fingerprints](#asset-fingerprints) identify the exact version used in the report. The original source data is [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/main.html). See the [dataset maintainers' discussion](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1) for their stated distribution terms.

## Get assets and configure paths

The team bundle uses this layout. Keep the extracted bundle outside this repository.

```text
team-bundle/
  shopping-agent/shopping_agent/fixtures/
    electronics_rankings.json
    electronics_reviews.json.gz
  teammate_code/Recommender_Project-main/
    recommend.py
    ncf_mlp.py
    tiger.py
    config.json
    results.json
    README.md
    data/
      item_catalog.csv
      Electronics_1M.csv
      split.npz
      semantic_ids.npy
    models/
      ncf_mlp_best.pt
      tiger_best.pt
```

For catalog discovery and comparisons you need `item_catalog.csv` and both catalog-bound exports. For live history ranking, keep the original recommender code, input data, and both checkpoints together. The checkpoint verifier also reads the team's README, configuration, and training results.

Run the following from the repository root after installing [uv](https://docs.astral.sh/uv/getting-started/installation/). Replace the first path with the extracted bundle's absolute location.

```bash
uv sync --locked --all-extras --dev
bundle_root="/absolute/path/to/team-bundle"
bundle_fixtures="$bundle_root/shopping-agent/shopping_agent/fixtures"

export SHOPPING_AGENT_RECOMMENDER="$bundle_root/teammate_code/Recommender_Project-main"
export SHOPPING_AGENT_REVIEW_SNAPSHOT="$bundle_fixtures/electronics_reviews.json.gz"
cp "$bundle_fixtures/electronics_rankings.json" shopping_agent/fixtures/
```

The ranking export uses the default fixture path. The review export can stay at the path in `SHOPPING_AGENT_REVIEW_SNAPSHOT`. The app validates the catalog hash recorded by both exports. The file copy into `shopping_agent/fixtures/` is ignored by Git.

## Run the Electronics app

Install [Ollama](https://ollama.com/download). If the service is stopped, run `ollama serve` in another terminal or start the installed app. In the terminal where you configured the asset paths, run the following.

```bash
ollama pull qwen3:4b-q4_K_M
ollama list
export SHOPPING_AGENT_MODE=final
export SHOPPING_AGENT_OLLAMA_MODEL=qwen3:4b-q4_K_M
uv run --no-sync python -m streamlit run shopping_agent/ui.py \
  --server.address 127.0.0.1 --server.port 8503
```

Open [the Streamlit app](http://127.0.0.1:8503). The top status line should show the `team-electronics` catalog and the Ollama model tag. Select **No history** to use catalog discovery and comparison. If the page reports a catalog mismatch, check the hashes of the CSV and both exports against the same bundle. If it reports an Ollama error, check that the service is listening locally and that the exact tag appears in `ollama list`.

### Enable live personalized ranking

Use the checkpoint environment tested on macOS ARM64 with CPU inference. It is separate from the app environment.

```bash
uv venv --python 3.14.6 .venv-recommender
uv pip install --python .venv-recommender/bin/python \
  -r integration/recommender-requirements.txt
export SHOPPING_AGENT_RECOMMENDER_PYTHON="$PWD/.venv-recommender/bin/python"
```

For the named example profiles, privately set `SHOPPING_AGENT_EXAMPLE_USER_A` and `SHOPPING_AGENT_EXAMPLE_USER_B` to the corresponding IDs supplied with the authorized materials. Restart Streamlit after setting environment variables. You can also select **Dataset user ID** and enter an authorized ID directly. The [environment example](../.env.example) lists the names of the settings. Export values in the launching terminal. The app does not automatically source an env file.

The original checkpoint adapter validates its catalog and input versions and labels fresh inference and version-checked cache hits. The app keeps precomputed examples separately labeled. Catalog search and comparison remain available when the checkpoint environment is unavailable.

## Prepare assets for the test suite

The real-catalog pytest cases look for the original recommender at the sibling path `../teammate_code/Recommender_Project-main` and load both exports from the default fixture paths. Use a sibling link if the authorized directory is elsewhere. Leave any existing sibling checkout in place and verify that it points to the matching catalog before running tests.

```bash
mkdir -p ../teammate_code
test_root="../teammate_code/Recommender_Project-main"
if [ ! -e "$test_root" ] && [ ! -L "$test_root" ]; then
  ln -s "$SHOPPING_AGENT_RECOMMENDER" "$test_root"
fi
test -f "$test_root/data/item_catalog.csv"
cp "$SHOPPING_AGENT_REVIEW_SNAPSHOT" shopping_agent/fixtures/electronics_reviews.json.gz
```

The ranking export should already be at the default fixture path from the setup above. Run the [real-catalog and checkpoint checks](VALIDATION.md#real-catalog-tests-and-checkpoint-parity) next. Store raw assets, local profile IDs and generated traces in the authorized bundle or ignored local paths.

## Asset fingerprints

| File | SHA-256 for the recorded run |
| --- | --- |
| `data/item_catalog.csv` | `38f306adc03238ffbfe0347724a19f76ab3e95d7951c4cf0238fde7dad1751c6` |
| `data/split.npz` | `4388755cf07e52e01b0837832219cf4bac3d47c69732468ba40f0b3eb820fe59` |
| `data/semantic_ids.npy` | `311f803b020ec54220fb9825a8c438c41fc09e50540252db540801480de29c80` |
| `recommend.py` | `e8fe3bf861b641510dae00b89d64484ae7d8e198c336b83b28c08e5e62a6bb8c` |
| `models/ncf_mlp_best.pt` | `df57143bf4dab4f1e29469a6ff99c33b821348e87c995b2dd4499970d5f69d7c` |
| `models/tiger_best.pt` | `816ddbba32e65453b059d83495c58bae68d08f5778a16ce56bfcc3c8798ac9fc` |
| `electronics_rankings.json` | `5a1fcbe4b102d07f1602f38bc8a312fe54355d3b6452333520f023db1cde9c5d` |
| `electronics_reviews.json.gz` | `5d0c317f0f9ffb9257f00dc4afbbafdc316d15da7fc10e3943074acfd4b46a44` |

To verify local files, use `shasum -a 256 <file>` on macOS or `sha256sum <file>` on Linux and compare the output to the matching row. With authorized inputs, the [ranking exporter](../integration/export_electronics_rankings.py) and [review exporter](../integration/export_electronics_reviews.py) can build their respective artifacts. Use the recorded exports for exact replay. A regenerated export can change the snapshot or its coverage.
