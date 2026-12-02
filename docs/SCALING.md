# Scaling the Electronics catalog

We measured the released Electronics adapter at 50,000, 100,000, and 209,372 titled products. The largest run used the complete serving catalog, including the raw CSV rows that lack titles, and the matching review sample. The benchmark uses real Electronics rows and a minimal catalog-bound ranking export to initialize the adapter. Checkpoint inference and Ollama calls are outside the catalog benchmark.

## Results

| Titled products | Startup median (s) | Peak RSS median (MiB) | Search p50 (ms) | Search p95 (ms) | Three-product details p95 (ms) | Three-product reviews p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50,000 | 0.38 | 102.9 | 0.99 | 1.87 | 0.038 | 0.033 |
| 100,000 | 0.82 | 164.0 | 2.07 | 4.22 | 0.042 | 0.037 |
| 209,372 | 1.79 | 288.8 | 4.01 | 9.86 | 0.051 | 0.043 |

Startup includes reading and validating the catalog and review files and constructing the in-memory adapter and text index. Peak RSS measures the process through startup. With 4.19 times as many products, median startup rose 4.67 times and search p95 rose 5.26 times in these runs. Fixed three-ID detail and review calls remained below 0.1 ms at p95 at all three sizes. That lookup result describes the three sampled IDs and the query scope used here.

The M2 specification requires bounds on outputs and disclosure of partial results. It sets no numeric latency target. The code limits a main candidate page to 25 products and a review response to 12 excerpts or four per product. This benchmark requested up to 12 candidates per search. The [validation suite](VALIDATION.md) checks the output bounds separately. The implementation also uses a 90-second soft turn scheduling cap. The December 1 replay's four turns finished in 4.12–21.60 seconds, including a controlled outage test. Four recorded cold checkpoint requests at full size took 5.59–7.43 seconds. Those single-size observations include different operations and do not establish a production response-time guarantee.

The measurements help explain two trade-offs. The in-memory index and review structures make fixed-ID lookups inexpensive while increasing startup time and memory use. Broad keyword searches examine more candidate rows than fixed-ID lookups. The multi-step Agent can make more than one model request before responding, so its turn latency includes work outside the catalog. The team did not measure concurrency, training costs by data size, or a tenfold increase beyond the largest catalog.

## Method

- Hardware and runtime were an Apple M4 Mac, macOS ARM64, Python 3.13.13, and SQLite 3.50.4. The measured source was [commit `89863c8`](https://github.com/ycahning/electronics-shopping-agent/commit/89863c8bdf6c3eae05284e210fec5763d78f112d).
- The smaller catalogs were nested subsets shuffled with seed 200. Each size retained the same three review-covered products used for direct lookups. Review data for each subset contained only its product IDs.
- We started three separate processes at each size, rotating the run order without clearing the OS file cache. Each process ran one warm-up pass and 20 measured passes across six browse and keyword searches, one three-ID detail call, and one three-ID review call.
- Per size, the reported call latencies pool 360 searches, 60 detail calls, and 60 review calls. The p95 uses the nearest-rank method. Startup and peak RSS are medians across the three processes. The [recorded results](../benchmarks/results/catalog_scaling.json) include individual timings, outcomes, and source and asset fingerprints.

## Reproduce

Complete the [asset path setup](ASSETS.md#get-assets-and-configure-paths) and run these commands from the repository root. The benchmark only needs the pinned app environment, the catalog CSV, and its matching review sample. It does not require running Ollama or the checkpoint environment.

```bash
mkdir -p artifacts/local
uv run --no-sync python benchmarks/benchmark_catalog.py \
  --repo . \
  --catalog "$SHOPPING_AGENT_RECOMMENDER/data/item_catalog.csv" \
  --reviews "$SHOPPING_AGENT_REVIEW_SNAPSHOT" \
  --output artifacts/local/catalog_scaling.json
```

The [benchmark script](../benchmarks/benchmark_catalog.py) records the current commit and the adapter SHA-256. Compare the adapter and input hashes to the recorded JSON when repeating the report’s measurement. Later documentation commits can have a different Git SHA. Timing varies with the machine and OS file cache.
