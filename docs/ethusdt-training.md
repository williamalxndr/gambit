# ETHUSDT perpetual scalping

This pipeline checks and reconstructs local Bybit ETHUSDT linear perpetual
archives. It is separate from the funded allocation environment used for the
previous hourly experiments.

## Rebuild from local data

Install the optional L2 dependencies and preprocess the archives you already have.

```bash
python -m pip install -e '.[l2]'
python scripts/preprocess_l2.py --workers 3 --interval-ms 1000
python scripts/preprocess_l2.py --start 2023-01-19 --end 2023-01-21 --interval-ms 100
```

Use `--raw-root` and `--output-root` for another volume. The command reads
`book/*.zip` and writes `data/processed/ethusdt/1000ms/date=YYYY-MM-DD/book.parquet`
and one quality JSON per date under `quality/1000ms/`. The unchanged archive
and settings are reused on a rerun. To verify a single file, including a
possibly incomplete download, pass it explicitly with `--archive`. The parser
consumes the full stream so a corrupt or truncated member fails before its
output replaces a successful partition.

```python
import pyarrow.dataset as ds
from gambit.l2 import open_features

data = open_features("data/processed/ethusdt", interval_ms=1000)
scanner = data.scanner(
    columns=["decision_ms", "spread", "microprice", "ofi_l1", "book_row_id"],
    filter=(ds.field("date") == "2023-01-19") & ds.field("window_complete"),
    batch_size=8192,
)
for batch in scanner.to_batches():
    print(batch.num_rows)
```

Read individual dates in UTC order. Use adjacent decision times from the
unfiltered grid to identify continuous segments before dropping incomplete rows.
`gambit.l2.read_updates` exposes the original depth and both available clocks.
`book_row_id` is the zero-based message offset in the source ZIP for that date.
Fetch full depth by replaying that archive. The Parquet feature files hold the
best quotes, sizes, spread, mid, microprice, best-level imbalance and order flow
imbalance. They reference the event stream to avoid duplicating hundreds of
price levels at each decision. Order flow here comes from quote changes.

A decision uses book messages with an availability timestamp strictly earlier
than its cutoff. Availability uses the later of the exchange's publication time
and matching-engine time where present, in nondecreasing archive order. It
does not include client receipt or order latency. The default maximum book age
of 500 ms is a data-quality threshold and can be changed with `--max-age-ms`.
A skipped update ID or an empty or crossed book invalidates replay until a new
snapshot. A trailing snapshot from the following UTC day is verified and kept
in the raw tape. It does not enter the earlier day's features.

## Training and deployment protocol

1. **Qualify the actual inputs.** Match order book, public trade prints, mark
   prices, funding settlements and contract rules by symbol and UTC interval.
   Freeze an input manifest with file hashes and keep data gaps visible. Track
   coverage separately for the 500-level and 200-level publication regimes.
2. **Build and calibrate the perpetual replay.** Start with taker-only orders
   and a small position cap chosen for the experiment. `taker_sweep` walks a
   valid book at an already chosen execution time and requires an explicit
   fee fraction. A perpetual simulator still needs the arrival clock, lot and
   price grids, position limits, margin, mark-to-market, funding, and risk
   actions. Use account-specific fees and a measured latency distribution.
   Maker fills require trade prints and a queue model calibrated against
   execution logs. Published L2 gives aggregate size per price level.
3. **Run chronology-based experiments.** Use rolling validation blocks to
   choose features and hyperparameters. Fit normalizers on each training
   block only. Keep enough separation for windows, outstanding orders, and
   positions that could straddle a boundary. Lock a later test period before
   tuning. Start with cash, simple imbalance rules, and a supervised signal
   benchmark using the same execution rules. Train RL on net equity changes
   and compare seed variability, turnover, realized slippage, drawdown,
   inventory risk and net P&L under cost and latency stress.
4. **Measure live behavior separately.** Use shadow or paper execution to
   compare decision and acknowledgement latency, rejects, partial fills,
   inventory reconciliation and stale data handling against the simulator.
   Set an explicit risk budget and validate limits and stop behavior before
   allocating capital.

The current local archive has several days of books. Trade prints, funding and
mark prices are missing locally. The generated features validate tape
reconstruction and data handling. They are insufficient to fit or evaluate a
production scalping model.

## Run training yourself

The initial evaluator is **taker-only**. It has a position and notional cap and
closes positions at episode end using visible depth. Fees and funding reduce
equity, and execution occurs at a configured delay. The replay terminates
with an error if it cannot close its position, or if equity fails. It does not
simulate maker queues, order acknowledgements, market impact, venue margin tiers
or liquidation. For those reasons the script is an offline research step toward
production. The public book alone is insufficient to validate live fills.

Prepare each day with `scripts/build_ethusdt_tape.py`. Its mark Parquet has
`available_ms,mark_price`. The funding CSV has
`settled_ms,funding_rate,settlement_mark_price`, with verified settlements
before and after the day. Timestamps are integer UTC epoch milliseconds.
Use the historical mark and funding applicable to this contract. If funding
coverage is uncertain, leave the day out. The builder writes an independent
Parquet day and omits decisions with an unusable synchronized book or mark.
Train and validation dates are UTC, and their configured endpoints are
exclusive.

```bash
python -m pip install -e '.[l2,experiments]'

# Set these variables using your verified files and execution settings.
python scripts/build_ethusdt_tape.py \
  --archive "$BOOK_ZIP" --mark "$MARK_PARQUET" --funding "$FUNDING_CSV" \
  --funding-from "$FUNDING_FROM" --funding-until "$FUNDING_UNTIL" \
  --funding-max-gap-ms "$FUNDING_MAX_GAP_MS" --latency-ms "$LATENCY_MS" \
  --max-book-age-ms "$MAX_BOOK_AGE_MS" --max-mark-age-ms "$MAX_MARK_AGE_MS" \
  --output data/processed/ethusdt/tape

python experiments/train_ethusdt.py \
  --tape data/processed/ethusdt/tape --algo PPO --seed 0 \
  --train-start "$TRAIN_START" --val-start "$VAL_START" --test-start "$TEST_START" \
  --latency-ms "$LATENCY_MS" --taker-fee "$TAKER_FEE" --initial-equity "$INITIAL_USDT" \
  --max-eth "$MAX_ETH" --max-notional-fraction "$MAX_NOTIONAL_FRACTION" \
  --qty-step "$QTY_STEP" --min-qty "$MIN_QTY" --min-notional "$MIN_NOTIONAL"
```

Use `--algo SAC` for SAC or change `--seed` to repeat a run. Both algorithms
optimize undiscounted log equity. Reward normalization is disabled. Observation
statistics update on training episodes only. Checkpoint selection uses mean net
log return over fixed, non-overlapping validation episodes. The script has no
test fitting or test checkpoint selection. It leaves test days unopened.

The default run directory is `experiments/results/ETHUSDT/PPO/seed_0/`.
It contains the best checkpoint, its normalization state, `run.json`,
`learning_curve.csv`, and `learning_curve.png`. The PNG is updated after each
validation checkpoint. Its training trace is a rolling mean over 50 episodes,
and the validation band shows one sample standard deviation of episode returns,
which is not a confidence interval. To show or recreate an existing chart
without training, run

```bash
python experiments/train_ethusdt.py \
  --plot-only experiments/results/ETHUSDT/PPO/seed_0/learning_curve.csv --show
```
