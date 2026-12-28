# Local diagnostics

CloudBurst can fail or slow down independently while fetching weather,
building model features, running inference, or rendering the dashboard.
`src/prediction/diagnostics.py` records **local** structured events so those
stages can be told apart during troubleshooting.

Diagnostics are advisory-only research tooling. They do not send telemetry,
do not trigger notifications, and do not change prediction results.

## Default behaviour

Diagnostics are **disabled by default**. Existing callers, return values and
dashboard behaviour stay the same unless recording is opted in:

```bash
export CLOUDBURST_DIAGNOSTICS=1
```

When disabled, `span()` returns a shared no-op and nothing is stored.

## What is recorded

Each event carries:

- a correlation ID shared by nested work
- a stage name (`weather.current`, `features.tabular`, `model.rf`,
  `dashboard.render_map`, ...)
- a monotonic duration in milliseconds
- an outcome code (`ok`, `unavailable`, `not_found`, `timeout`,
  `provider_error`, `contract_error`, `error`)

Durations use an injectable monotonic clock (`time.perf_counter` by default)
so tests can freeze time.

## Storage and export

Events and counters stay in process memory:

- at most 256 events (oldest events are evicted)
- at most 128 metric keys (`stage` + `outcome`)
- updates are guarded by a lock

Optional JSON export:

```python
from src.prediction.diagnostics import configure, export_json

configure(enabled=True)
export_json("cloudburst.diagnostics.json")
```

## Redaction

Events, exported JSON and weather-service log lines strip:

- credentials and API keys
- email addresses and phone numbers
- precise coordinates and raw location queries

Weather queries are stored only as `query_kind` (`name` or `coordinates`).

## Overhead

Reproduce the local benchmark from the repository root:

```bash
python scripts/benchmark_diagnostics.py
```

The script times the same span workload with diagnostics disabled and
enabled, then prints median durations and per-span overhead.

Measured on this change with CPython 3.12.3, 20,000 spans and 7 repeats
(`python scripts/benchmark_diagnostics.py`):

```
CloudBurst local diagnostics overhead
iterations: 20000  repeats: 7
disabled median: 0.018431s (0.922 us/span)
enabled median:  0.262255s (13.113 us/span)
overhead:        0.243824s (12.191 us/span, 14.23x)
```

Disabled instrumentation stays near 1 µs per span. Enabling local recording
adds about 12 µs per span on this machine. Absolute numbers vary by host;
re-run the script to reproduce the comparison.
