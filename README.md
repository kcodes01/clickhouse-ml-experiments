# TabPFN on ClickHouse — demo

An end-to-end pipeline that pulls real data out of a ClickHouse mart,
trains a [TabPFN](https://github.com/PriorLabs/tabpfn) regressor on it, and
prints/saves predictions. Built as a demo to show a working ML pipeline
against real infrastructure, using Prior Labs' own model.

## Architecture

```
ClickHouse container (energy_marts_marts.mart_flexibility_signals)
        |
        |  clickhouse-connect (HTTP, port 8123)
        v
tabpfn-ch-demo container  --  torch + tabpfn (pretrained transformer)
        |
        v
  predictions.csv  (mounted back out to the host)
```

Both containers run on the same Docker network
(`energy-timeseries-platform_default`) so the demo container can reach
ClickHouse by its container name (`clickhouse`) rather than `localhost`.

## Source data

Table: `energy_marts_marts.mart_flexibility_signals`

| column               | type                  |
|----------------------|------------------------|
| `timestamp`          | `DateTime64(6, 'UTC')` |
| `date`                | `Date`                |
| `hour_of_day`         | `UInt8`               |
| `price_eur_mwh`       | `Nullable(Float64)`   |
| `residual_load_mwh`   | `Nullable(Float64)`   |
| `renewable_pct`       | `Nullable(Float64)`   |
| `total_renewable_mwh` | `Nullable(Float64)`   |
| `consumption_signal`  | `String`               |

The script auto-selects numeric columns as features and drops
non-numeric ones (`timestamp`, `date`, `consumption_signal`).

**Target used:** `price_eur_mwh` (predict electricity price from grid
conditions).
**Features used:** `hour_of_day`, `residual_load_mwh`, `renewable_pct`,
`total_renewable_mwh`.

## Setup steps (as actually run)

### 1. Build the image

```bash
cd ~/Documents/tabpfn-clickhouse-demo
docker build -t tabpfn-ch-demo .
```

The Dockerfile installs `torch` (CPU-only wheel, from
`https://download.pytorch.org/whl/cpu`) as its own layer before the rest
of `requirements.txt`, so it's cached independently and doesn't need to
re-download on every rebuild.

### 2. Find the ClickHouse container's real network

The initial assumption of `--network host` / a guessed network name
(`files-3`) was wrong. The actual network was found with:

```bash
docker inspect clickhouse --format "{{json .NetworkSettings.Networks}}"
```

which returned `energy-timeseries-platform_default`, with `clickhouse`
as a valid DNS alias on that network.

### 3. Schema check (no target set)

```bash
docker run --rm --network energy-timeseries-platform_default \
  -e CH_HOST=clickhouse \
  -e CH_USER=clickhouse \
  -e CH_PASSWORD=clickhouse \
  tabpfn-ch-demo
```

Prints the table schema and exits if `TARGET_COLUMN` isn't set.

### 4. Get a TabPFN API token

TabPFN requires a one-time license acceptance and API key to download
model weights (it's gated even for local CPU inference):

1. Register / log in at https://ux.priorlabs.ai
2. Accept the license under the **Licenses** tab
3. Copy the API key from https://ux.priorlabs.ai/account
4. `export TABPFN_TOKEN="<your-api-key>"` in the host shell

### 5. Run the prediction

**Local CPU backend** (default, `BACKEND=local`) — capped at ~1,000 training rows:

```bash
docker run --rm --network energy-timeseries-platform_default \
  -e CH_HOST=clickhouse \
  -e CH_USER=clickhouse \
  -e CH_PASSWORD=clickhouse \
  -e TARGET_COLUMN=price_eur_mwh \
  -e TABPFN_TOKEN=$TABPFN_TOKEN \
  -e ROW_LIMIT=1200 \
  -v $(pwd)/output:/app/output \
  tabpfn-ch-demo
```

`ROW_LIMIT=1200` keeps the 80/20 train split at 960 rows — under
TabPFN's default CPU cap of 1000 training samples (see Issues below).

**Hosted API backend** (`BACKEND=client`, via `tabpfn-client`) — no CPU
row cap, inference runs on Prior Labs' servers, so the full dataset can
be used:

```bash
docker run --rm --network energy-timeseries-platform_default \
  -e CH_HOST=clickhouse \
  -e CH_USER=clickhouse \
  -e CH_PASSWORD=clickhouse \
  -e TARGET_COLUMN=price_eur_mwh \
  -e TABPFN_TOKEN=$TABPFN_TOKEN \
  -e BACKEND=client \
  -e ROW_LIMIT=10000 \
  -v $(pwd)/output:/app/output \
  tabpfn-ch-demo
```

Note: with `BACKEND=client`, training data is sent to Prior Labs'
servers for inference (see their docs — this is a cloud service, not
local compute). Each backend writes its own output file
(`predictions_local.csv` / `predictions_client.csv`) so results from
both runs can be compared side by side.

## Results

```
Fetched 1200 rows, 8 columns.
Using 4 numeric features: ['hour_of_day', 'residual_load_mwh', 'renewable_pct', 'total_renewable_mwh']
Training TabPFN regressor on 960 rows, testing on 240 rows ...

=== Results ===
MAE:  11.9575
RMSE: 16.6472
R^2:  0.9300
```

Sample predictions (actual vs. predicted, € / MWh):

| actual | predicted |
|--------|-----------|
| 368.02 | 305.47    |
| 168.64 | 183.12    |
| 93.43  | 90.43     |
| 27.67  | 19.51     |
| 51.82  | 31.17     |
| 100.56 | 107.55    |
| -1.88  | -2.04     |
| 50.00  | 41.59     |
| 284.33 | 355.62    |
| 126.64 | 136.13    |

Full 240-row output saved to `output/predictions.csv`.

**Reading the results:** R² of 0.93 with zero hyperparameter tuning and
a single forward pass (no training loop) is a strong result for
electricity price, which is a volatile signal. MAE of ~€12/MWh is tight
relative to the price range in the sample (roughly -€2 to €368/MWh).
The largest errors show up at price spikes (368→305, 284→356) — expected,
since spikes are typically driven by factors not present in these four
features (weather shocks, demand surges, grid constraints).

## Issues hit and how they were resolved

| Issue | Cause | Fix |
|-------|-------|-----|
| `docker build` taking 5+ minutes on `apt-get install build-essential` | Not actually needed — all Python deps (`pandas`, `numpy`, `scikit-learn`, `tabpfn`) ship prebuilt wheels for ARM64 | Removed `build-essential` / `apt-get` step from Dockerfile entirely |
| `pip install -r requirements.txt` taking 15–20 min | Slow network + torch as a large, unpinned dependency pulled in via `tabpfn` | Installed `torch` first as its own cached layer using the CPU-only wheel index (`https://download.pytorch.org/whl/cpu`) so it isn't re-downloaded on every rebuild |
| `pull access denied for tabpfn-ch-demo` on `docker run` | Image was never fully built (previous build had been cancelled) | Reran `docker build` to completion before `docker run` |
| Container couldn't reach ClickHouse at `localhost:8123` | ClickHouse runs in its own container, not on the Docker host's `localhost` from inside another container | Found the actual Docker network with `docker inspect clickhouse` and joined the demo container to `energy-timeseries-platform_default`, addressing ClickHouse by its container name |
| `TabPFNLicenseError: ... no interactive terminal available` | TabPFN requires one-time license acceptance + API key to download model weights, even for local inference | Registered at ux.priorlabs.ai, accepted the license, generated an API key, passed it in as `TABPFN_TOKEN` |
| `RuntimeError: Running on CPU with more than 1000 samples is not allowed by default` | TabPFN blocks large CPU training runs by default (would be slow / a bad experience without a GPU) | Reduced `ROW_LIMIT` to 1200 so the 80/20 split keeps training data under 1000 rows, rather than overriding the safety check |
| Stray `docker/getting-started` tutorial container bound to port 80 | Ran a Docker tutorial command unrelated to this project | Stopped and removed the container (`docker stop` / `docker rm`) |

## Environment variables

| Variable        | Default                        | Purpose                              |
|-----------------|---------------------------------|---------------------------------------|
| `CH_HOST`       | `localhost`                     | ClickHouse host                      |
| `CH_PORT`       | `8123`                          | ClickHouse HTTP port                 |
| `CH_USER`       | `clickhouse`                    | ClickHouse user                      |
| `CH_PASSWORD`   | (empty)                         | ClickHouse password                  |
| `CH_DATABASE`   | `energy_marts_marts`            | Database                             |
| `CH_TABLE`      | `mart_flexibility_signals`      | Table                                 |
| `TARGET_COLUMN` | (none — required to train)      | Numeric column to predict            |
| `ROW_LIMIT`     | `10000`                         | Max rows pulled; kept at `1200` here to stay under TabPFN's CPU sample cap |
| `TEST_SIZE`     | `0.2`                           | Train/test split fraction            |
| `TABPFN_TOKEN`  | (none — required)               | Prior Labs API key for model weight download / auth |
| `BACKEND`       | `local`                         | `local` (on-device via `tabpfn`, CPU-capped at ~1000 rows) or `client` (hosted via `tabpfn-client`, no CPU cap, data sent to Prior Labs' servers) |

## What this demonstrates

- Multi-container Docker setup: a purpose-built image joining an existing
  Docker Compose network to talk to a live ClickHouse instance.
- A real prior-fitted-network workflow: no training loop, no
  hyperparameter search — a single forward pass through a pretrained
  transformer, using ClickHouse rows as in-context examples.
- Practical platform considerations surfaced along the way: license/auth
  gating on model access, CPU vs. GPU vs. hosted-API inference tradeoffs
  (`tabpfn` vs. `tabpfn-client`), and dependency/build optimization for
  faster iteration.

The team's existing MLOps stack (`energy-price-forecasting-mlops`, tracked
in MLflow, served at `localhost:8000`) already has a production model
predicting `price_eur_mwh` off the same source table:

| | LightGBM v8 (production) | TabPFN (this demo) |
|---|---|---|
| RMSE | 37.93 EUR/MWh | 16.65 EUR/MWh |
| R² | 0.71 | 0.93 |
| Training rows | 13,295 (Jan 2025 – Jul 2026, ~1.5 years) | 960 |
| Test rows | — | 240 |
| Training process | 8 tracked iterations (v1 → v8), tuned over several days | Single forward pass, zero hyperparameter tuning |
| Split methodology | Not confirmed — likely time-based, appropriate for forecasting | Random 80/20 (`train_test_split`, not time-aware) |

**This is not a valid apples-to-apples comparison, and the numbers above
should not be read as "TabPFN beats production."** TabPFN's better-looking
RMSE and R² are almost certainly an artifact of:

1. **Far less data** — 960 training rows vs. 13,295, likely a much
   narrower and less volatile time window than the ~1.5 years LightGBM
   v8 was validated against.
2. **Random split, not time-based** — for price forecasting, a random
   80/20 split can let the model see rows adjacent in time to its test
   set, which inflates apparent accuracy compared to a proper time-based
   holdout. LightGBM v8's iteration history (v1 RMSE ~54 down to v8's
   37.93) suggests the real difficulty of this forecasting problem is
   higher than what TabPFN's small random sample reflects.
3. **Row cap** — TabPFN's local CPU inference is capped at ~1,000
   training samples by default, which forced a much smaller, easier
   dataset than production trains on.

**For a fair comparison**, TabPFN would need to be evaluated with:
- A time-based train/test split (train on earlier dates, test on later
  ones) matching how LightGBM v8 is presumably validated.
- A comparable row count/date range to the 13,295-row production
  dataset — which requires `tabpfn-client` (hosted inference) to get
  past the local CPU sample cap.

Until that's done, the right framing is: *"TabPFN gives a fast,
zero-tuning baseline check on a small sample — not yet a validated
alternative to the production LightGBM model."*

## Possible next steps

- Add categorical feature support (`consumption_signal` is currently
  dropped).
- Persist the Hugging Face model cache in a volume so weights aren't
  re-downloaded on every container run (local backend only).
- Run the `client` backend on the full 13,295-row dataset (now supported
  — see step 5) and re-run with a time-based train/test split (train on
  earlier dates, test on later ones) to get a fair, apples-to-apples
  RMSE comparison against LightGBM v8's 37.93 EUR/MWh.
- Wire this into the existing Airflow DAG in the project for scheduled
  retraining/inference.
