-------------------------- MODULE TwapStateMachine --------------------------
(*
 * TLA+ model of the TWAP execution state machine spanning:
 *   order_plans <-> order_chunks <-> bet_ledger <-> Polymarket CLOB orders
 *
 * Mirrors transitions in:
 *   - scripts/paper_bet_auto_post_toss.py (_process_twap_plans,
 *       _cancel_order_confirmed, _sweep_orphan_chunks, _resize_plan_to_bankroll)
 *   - src/integrations/polymarket/clob_fills.py (finalize_plan_from_chunks)
 *   - src/integrations/polymarket/cashout.py (partial exit -> exit_cost_usdc)
 *
 * Historical bug switches (replayed via TwapBug*.cfg):
 *   BugTwapActive         : 4466254 -> fixed in 68319de (CHECK constraint violation)
 *   BugUnconfirmedCancel  : fixed in 3e3e18b (orphaned / duplicate CLOB orders)
 *   BugClobberPartialExit : fixed in b9ddb22 (top-up wiping partial-exit decrement)
 *
 * Passing TLC checks only model consistency against the invariants below;
 * it does NOT prove the spec is intent-correct or matches every line of Python.
 *)

EXTENDS Integers, FiniteSets

CONSTANTS
    NumChunks,              \* TWAP chunks per plan (e.g. 2)
    ChunkSize,              \* Notional USDC per chunk in model units (e.g. 1)
    MaxOrders,              \* Bound on distinct CLOB order IDs allocated (e.g. 4)
    BugTwapActive,          \* TRUE replays 4466254 -> 68319de
    BugUnconfirmedCancel,   \* TRUE replays 3e3e18b
    BugClobberPartialExit   \* TRUE replays b9ddb22

Chunks == 1..NumChunks
OrderIds == 1..MaxOrders
NoOrder == 0
NoChunk == 0
MaxNotional == NumChunks * ChunkSize

\* SQLite CHECK constraint on bet_ledger.status (src/data/schema_v5_betting.sql)
ValidLedgerStatuses == {"proposed", "placed", "filled", "cancelled", "settled", "errored"}

VARIABLES
    planStatus,     \* "pending" | "executing" | "completed" | "cancelled"
    chunkStatus,    \* [Chunks -> {"pending", "placed", "filled", "cancelled"}]
    chunkOrderId,   \* [Chunks -> OrderIds \cup {NoOrder}]
    chunkFillUsdc,  \* [Chunks -> 0..ChunkSize]
    ledgerStatus,   \* ValidLedgerStatuses \cup {"twap_active"} (latter illegal)
    ledgerFillUsdc, \* bet_ledger.fill_size_usdc (open stake after partial exits)
    ledgerExitCost, \* bet_ledger.exit_cost_usdc (recorded partial-exit cost)
    clobStatus,     \* [OrderIds -> {"unused", "open", "filled", "cancelled"}]
    clobChunk,      \* [OrderIds -> Chunks \cup {NoChunk}]
    nextOrderId,    \* Next fresh CLOB order ID
    exitedTotal     \* Ghost: true cumulative USDC sold via partial exits

vars == <<planStatus, chunkStatus, chunkOrderId, chunkFillUsdc,
          ledgerStatus, ledgerFillUsdc, ledgerExitCost,
          clobStatus, clobChunk, nextOrderId, exitedTotal>>

RECURSIVE SumFilled(_)
SumFilled(S) ==
    IF S = {} THEN 0
    ELSE LET c == CHOOSE x \in S : TRUE
         IN chunkFillUsdc[c] + SumFilled(S \ {c})

GrossFilled == SumFilled(Chunks)
HasInflightChunk == \E c \in Chunks : chunkStatus[c] \in {"pending", "placed"}

Init ==
    /\ planStatus     = "pending"
    /\ chunkStatus    = [c \in Chunks |-> "pending"]
    /\ chunkOrderId   = [c \in Chunks |-> NoOrder]
    /\ chunkFillUsdc  = [c \in Chunks |-> 0]
    /\ ledgerStatus   = "proposed"
    /\ ledgerFillUsdc = 0
    /\ ledgerExitCost = 0
    /\ clobStatus     = [o \in OrderIds |-> "unused"]
    /\ clobChunk      = [o \in OrderIds |-> NoChunk]
    /\ nextOrderId    = 1
    /\ exitedTotal    = 0

\* 1. Activate pending plan (pending -> executing).
\*    Bug 4466254/68319de: wrote 'twap_active' to bet_ledger.status.
StartPlan ==
    /\ planStatus = "pending"
    /\ planStatus' = "executing"
    /\ ledgerStatus' = IF BugTwapActive THEN "twap_active" ELSE ledgerStatus
    /\ UNCHANGED <<chunkStatus, chunkOrderId, chunkFillUsdc, ledgerFillUsdc,
                   ledgerExitCost, clobStatus, clobChunk, nextOrderId, exitedTotal>>

\* 2. Post a pending chunk as a new limit order on the Polymarket CLOB.
PlaceChunk(c) ==
    /\ planStatus = "executing"
    /\ chunkStatus[c] = "pending"
    /\ nextOrderId <= MaxOrders
    /\ LET oid == nextOrderId
       IN /\ chunkStatus'  = [chunkStatus EXCEPT ![c] = "placed"]
          /\ chunkOrderId' = [chunkOrderId EXCEPT ![c] = oid]
          /\ clobStatus'   = [clobStatus EXCEPT ![oid] = "open"]
          /\ clobChunk'    = [clobChunk EXCEPT ![oid] = c]
          /\ nextOrderId'  = nextOrderId + 1
    /\ UNCHANGED <<planStatus, chunkFillUsdc, ledgerStatus, ledgerFillUsdc,
                   ledgerExitCost, exitedTotal>>

\* 3. Exchange fills a resting CLOB order and daemon records the fill.
FillChunk(c) ==
    /\ chunkStatus[c] = "placed"
    /\ LET oid == chunkOrderId[c]
       IN /\ oid # NoOrder
          /\ clobStatus[oid] = "open"
          /\ clobStatus'    = [clobStatus EXCEPT ![oid] = "filled"]
          /\ chunkStatus'   = [chunkStatus EXCEPT ![c] = "filled"]
          /\ chunkFillUsdc' = [chunkFillUsdc EXCEPT ![c] = ChunkSize]
    /\ UNCHANGED <<planStatus, chunkOrderId, ledgerStatus, ledgerFillUsdc,
                   ledgerExitCost, clobChunk, nextOrderId, exitedTotal>>

\* 4a. Reprice/resize chunk with confirmed cancel (_cancel_order_confirmed, 3e3e18b).
RepriceChunkConfirmed(c) ==
    /\ planStatus = "executing"
    /\ chunkStatus[c] = "placed"
    /\ LET oid == chunkOrderId[c]
       IN /\ oid # NoOrder
          /\ clobStatus[oid] = "open"
          /\ clobStatus'   = [clobStatus EXCEPT ![oid] = "cancelled"]
          /\ chunkStatus'  = [chunkStatus EXCEPT ![c] = "pending"]
          /\ chunkOrderId' = [chunkOrderId EXCEPT ![c] = NoOrder]
    /\ UNCHANGED <<planStatus, chunkFillUsdc, ledgerStatus, ledgerFillUsdc,
                   ledgerExitCost, clobChunk, nextOrderId, exitedTotal>>

\* 4b. Bug 3e3e18b: reset chunk to 'pending' even when CLOB cancel is unconfirmed.
RepriceChunkUnconfirmedBug(c) ==
    /\ BugUnconfirmedCancel
    /\ planStatus = "executing"
    /\ chunkStatus[c] = "placed"
    /\ LET oid == chunkOrderId[c]
       IN /\ oid # NoOrder
          /\ clobStatus[oid] = "open"
          /\ chunkStatus'  = [chunkStatus EXCEPT ![c] = "pending"]
          /\ chunkOrderId' = [chunkOrderId EXCEPT ![c] = NoOrder]
    /\ UNCHANGED <<planStatus, chunkFillUsdc, ledgerStatus, ledgerFillUsdc,
                   ledgerExitCost, clobStatus, clobChunk, nextOrderId, exitedTotal>>

\* 5. Sweep stale resting chunk (4466254) or cancel unfilled chunk at deadline.
CancelChunk(c) ==
    /\ planStatus \in {"pending", "executing"}
    /\ chunkStatus[c] \in {"pending", "placed"}
    /\ LET oid == chunkOrderId[c]
       IN /\ IF chunkStatus[c] = "placed"
             THEN /\ oid # NoOrder /\ clobStatus[oid] = "open"
                  /\ clobStatus' = [clobStatus EXCEPT ![oid] = "cancelled"]
             ELSE UNCHANGED clobStatus
          /\ chunkStatus'  = [chunkStatus EXCEPT ![c] = "cancelled"]
          /\ chunkOrderId' = [chunkOrderId EXCEPT ![c] = NoOrder]
    /\ UNCHANGED <<planStatus, chunkFillUsdc, ledgerStatus, ledgerFillUsdc,
                   ledgerExitCost, clobChunk, nextOrderId, exitedTotal>>

\* 6. finalize_plan_from_chunks() (clob_fills.py): terminalise plan & reconcile
\*    bet_ledger once no chunks remain in flight.
\*    Bug b9ddb22: top-up used GrossFilled instead of GrossFilled - ledgerExitCost.
FinalizeOrReconcilePlan ==
    /\ ~HasInflightChunk
    /\ planStatus' = IF GrossFilled > 0 THEN "completed" ELSE "cancelled"
    /\ IF GrossFilled > 0
       THEN IF ledgerStatus \in {"proposed", "cancelled", "placed"}
            THEN /\ ledgerStatus'   = "filled"
                 /\ ledgerFillUsdc' = GrossFilled - ledgerExitCost
            ELSE IF ledgerStatus = "filled"
                 THEN LET target == IF BugClobberPartialExit THEN GrossFilled
                                    ELSE GrossFilled - ledgerExitCost
                      IN /\ ledgerStatus' = "filled"
                         /\ ledgerFillUsdc' = IF target > ledgerFillUsdc THEN target ELSE ledgerFillUsdc
                 ELSE UNCHANGED <<ledgerStatus, ledgerFillUsdc>>
       ELSE IF ledgerStatus = "proposed"
            THEN /\ ledgerStatus' = "cancelled"
                 /\ UNCHANGED ledgerFillUsdc
            ELSE UNCHANGED <<ledgerStatus, ledgerFillUsdc>>
    /\ UNCHANGED <<chunkStatus, chunkOrderId, chunkFillUsdc, ledgerExitCost,
                   clobStatus, clobChunk, nextOrderId, exitedTotal>>

\* 7. Partial exit (rebalance/cashout SELL): decrement open stake & accrue exit_cost_usdc.
PartialExit ==
    /\ ledgerStatus = "filled"
    /\ ledgerFillUsdc >= 1
    /\ ledgerFillUsdc' = ledgerFillUsdc - 1
    /\ ledgerExitCost' = ledgerExitCost + 1
    /\ exitedTotal'    = exitedTotal + 1
    /\ UNCHANGED <<planStatus, chunkStatus, chunkOrderId, chunkFillUsdc,
                   ledgerStatus, clobStatus, clobChunk, nextOrderId>>

\* 8. Match resolution settles a filled bet_ledger row.
SettleLedger ==
    /\ planStatus = "completed"
    /\ ledgerStatus = "filled"
    /\ ledgerStatus' = "settled"
    /\ UNCHANGED <<planStatus, chunkStatus, chunkOrderId, chunkFillUsdc,
                   ledgerFillUsdc, ledgerExitCost, clobStatus, clobChunk,
                   nextOrderId, exitedTotal>>

Next ==
    \/ StartPlan
    \/ \E c \in Chunks :
          \/ PlaceChunk(c)
          \/ FillChunk(c)
          \/ RepriceChunkConfirmed(c)
          \/ RepriceChunkUnconfirmedBug(c)
          \/ CancelChunk(c)
    \/ FinalizeOrReconcilePlan
    \/ PartialExit
    \/ SettleLedger

Spec == Init /\ [][Next]_vars

(* =========================== SAFETY INVARIANTS =========================== *)

TypeOK ==
    /\ planStatus     \in {"pending", "executing", "completed", "cancelled"}
    /\ chunkStatus    \in [Chunks -> {"pending", "placed", "filled", "cancelled"}]
    /\ chunkOrderId   \in [Chunks -> OrderIds \cup {NoOrder}]
    /\ chunkFillUsdc  \in [Chunks -> 0..ChunkSize]
    /\ ledgerStatus   \in ValidLedgerStatuses \cup {"twap_active"}
    /\ ledgerFillUsdc \in 0..MaxNotional
    /\ ledgerExitCost \in 0..MaxNotional
    /\ clobStatus     \in [OrderIds -> {"unused", "open", "filled", "cancelled"}]
    /\ clobChunk      \in [OrderIds -> Chunks \cup {NoChunk}]
    /\ nextOrderId    \in 1..(MaxOrders + 1)
    /\ exitedTotal    \in 0..MaxNotional

LedgerStatusCheck == ledgerStatus \in ValidLedgerStatuses

NoUntrackedOpenClobOrders ==
    \A o \in OrderIds :
        clobStatus[o] = "open" =>
            \E c \in Chunks : chunkStatus[c] = "placed" /\ chunkOrderId[c] = o

AtMostOneOpenOrderPerChunk ==
    \A c \in Chunks :
        Cardinality({o \in OrderIds : clobStatus[o] = "open" /\ clobChunk[o] = c}) <= 1

TerminalPlanHasNoInflightChunks ==
    planStatus \in {"completed", "cancelled"} => ~HasInflightChunk

NoOvercountedOpenStake ==
    ledgerStatus = "filled" =>
        /\ exitedTotal <= GrossFilled
        /\ ledgerFillUsdc <= GrossFilled - exitedTotal

=============================================================================
