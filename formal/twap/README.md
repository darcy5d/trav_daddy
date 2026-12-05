# TWAP State Machine — TLA+ Model

A compact TLA+ specification (`TwapStateMachine.tla`, ~240 lines) of the TWAP
execution state machine spanning:

- `order_plans` (`src/data/schema_v7_twap.sql`)
- `order_chunks` (`src/data/schema_v7_twap.sql`)
- `bet_ledger` (`src/data/schema_v5_betting.sql`, plus `exit_cost_usdc` from `src/data/database.py`)
- Polymarket CLOB order lifecycle (`open` / `filled` / `cancelled`)

## Safety Invariants Checked

| Invariant | Meaning | Historical Incident Covered |
| --- | --- | --- |
| `TypeOK` | All state variables remain in their declared domains | Baseline |
| `LedgerStatusCheck` | `bet_ledger.status` satisfies the SQLite `CHECK` constraint (`proposed`, `placed`, `filled`, `cancelled`, `settled`, `errored`) | `4466254` → fixed in `68319de` |
| `NoUntrackedOpenClobOrders` | Every `open` CLOB order is tracked by an active `placed` chunk | Fixed in `3e3e18b` |
| `AtMostOneOpenOrderPerChunk` | No chunk has more than one `open` resting order on the CLOB | Fixed in `3e3e18b` |
| `TerminalPlanHasNoInflightChunks` | A `completed`/`cancelled` plan has no `pending`/`placed` chunks | `finalize_plan_from_chunks` guard |
| `NoOvercountedOpenStake` | When `bet_ledger.status = 'filled'`, `fill_size_usdc <= gross_filled - exited_total` | Fixed in `b9ddb22` |

## How to Run TLC

Requires Java (11+) and [`tla2tools.jar`](https://github.com/tlaplus/tlaplus/releases) (not committed to git).

Download `tla2tools.jar` once:

```bash
curl -fsSL -o /tmp/tla2tools.jar \
  https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar
```

Run TLC on the **current (fixed)** model (expected: exit code `0`, 0 errors):

```bash
java -XX:+UseParallelGC -cp /tmp/tla2tools.jar tlc2.TLC \
  -deadlock -noGenerateSpecTE -cleanup -workers 1 \
  -metadir /tmp/tlc-meta-fixed \
  -config formal/twap/TwapFixed.cfg \
  formal/twap/TwapStateMachine.tla
```

Replay each **historical incident** (expected: non-zero exit code with an invariant counterexample):

```bash
# 1. Commit 4466254 -> fixed in 68319de (violates LedgerStatusCheck at depth 2)
java -XX:+UseParallelGC -cp /tmp/tla2tools.jar tlc2.TLC \
  -deadlock -noGenerateSpecTE -cleanup -workers 1 \
  -metadir /tmp/tlc-meta-68319de \
  -config formal/twap/TwapBug68319de.cfg \
  formal/twap/TwapStateMachine.tla

# 2. Fixed in 3e3e18b (violates NoUntrackedOpenClobOrders at depth 4)
java -XX:+UseParallelGC -cp /tmp/tla2tools.jar tlc2.TLC \
  -deadlock -noGenerateSpecTE -cleanup -workers 1 \
  -metadir /tmp/tlc-meta-3e3e18b \
  -config formal/twap/TwapBug3e3e18b.cfg \
  formal/twap/TwapStateMachine.tla

# 3. Fixed in b9ddb22 (violates NoOvercountedOpenStake at depth 8)
java -XX:+UseParallelGC -cp /tmp/tla2tools.jar tlc2.TLC \
  -deadlock -noGenerateSpecTE -cleanup -workers 1 \
  -metadir /tmp/tlc-meta-b9ddb22 \
  -config formal/twap/TwapBugB9ddb22.cfg \
  formal/twap/TwapStateMachine.tla
```

You can also run the automated pytest wrapper (skips TLC execution cleanly if `java` or `tla2tools.jar` is unavailable; set `TLA2TOOLS_JAR` to override `/tmp/tla2tools.jar`):

```bash
TLA2TOOLS_JAR=/tmp/tla2tools.jar pytest tests/test_formal_twap_spec.py -v
```

## Observed TLC Results

| Config | Bug Switch | Outcome | States Explored | Violated Invariant / Trace |
| --- | --- | --- | --- | --- |
| `TwapFixed.cfg` | None | PASS | 1,660 generated / 795 distinct (depth 14) | None |
| `TwapBug68319de.cfg` | `BugTwapActive = TRUE` | FAIL | depth 2 | `LedgerStatusCheck`: `StartPlan` sets `ledgerStatus = "twap_active"` |
| `TwapBug3e3e18b.cfg` | `BugUnconfirmedCancel = TRUE` | FAIL | depth 4 | `NoUntrackedOpenClobOrders`: `PlaceChunk(1)` → `RepriceChunkUnconfirmedBug(1)` orphans open CLOB order 1 |
| `TwapBugB9ddb22.cfg` | `BugClobberPartialExit = TRUE` | FAIL | depth 8 | `NoOvercountedOpenStake`: `FillChunk(1)` → `Finalize` → `PartialExit` → `Finalize` re-inflates `ledgerFillUsdc` from 0 back to 1 |

## What This Model Does NOT Prove

- **Not intent-correctness**: TLC only checks that `TwapStateMachine.tla` satisfies the invariants written in `TwapStateMachine.tla`. If a requirement was omitted or misstated in the spec, TLC will not notice.
- **Not code verification**: There is no mechanical refinement proof linking the TLA+ transitions to the Python implementation in `scripts/paper_bet_auto_post_toss.py`, `src/integrations/polymarket/clob_fills.py`, and `src/integrations/polymarket/cashout.py`. Python-level bugs (floating-point rounding, SQLite locking/retries, SDK payload quirks, network timeouts) remain outside this abstraction and must still be covered by unit/integration tests.
- **Bounded model checking**: `TwapFixed.cfg` exhaustively checks a single plan with `NumChunks = 2`, `ChunkSize = 1`, `MaxOrders = 4`. Multi-plan concurrency, partial chunk fills (`0 < fill < ChunkSize`), and liveness/fairness properties are not modelled here.
