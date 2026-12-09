"""Swap-level prices of the Uniswap V3 USDC/USDT 0.01% pool in the pre-holdout event windows (cost-loss prior).

    .venv/bin/python slides/fetch_event_swaps.py      # -> slides/data/event_swaps.parquet
    .venv/bin/python slides/fetch_event_swaps.py --thresholds 10 12 15 18 20
        # -> slides/data/threshold_sensitivity/swaps.parquet: every swap in the union of the windows [onset, onset + 25 h)
        #    of the pre-holdout onsets at each threshold (threshold sensitivity of the cost-loss prior), keyed by time

Every swap from each of the 35 pool 15 bp onsets of compute_cost_loss_prior.py (read from its cached sims,
slides/data/cost_loss_sims.csv) to 25 h later, from the Uniswap V3 subgraph (GRAPH_API_KEY in the environment or in
../stablecoin-onchain-data/.env). P = USDT per USDC after the swap, from sqrtPriceX96 (both tokens 6 decimals).
"""
import os
import time
from pathlib import Path

import pandas as pd
import requests

S = Path(__file__).resolve().parent
POOL = "0x3416cf6c708da44db2624d63ea0aaef7113527c6"
SUBGRAPH = "https://gateway.thegraph.com/api/{}/subgraphs/id/5zvR82QoaXYFyDEKLZ9t6v9adgnptxYpKpSbxtgVENFV"
Q = """query($pool: String!, $start: Int!, $end: Int!, $first: Int!) {
  swaps(first: $first, where: {pool: $pool, timestamp_gte: $start, timestamp_lt: $end},
        orderBy: timestamp, orderDirection: asc) { id timestamp sqrtPriceX96 amountUSD logIndex } }"""
PAGE = 1000


def api_key():
    if os.environ.get("GRAPH_API_KEY"):
        return os.environ["GRAPH_API_KEY"]
    for line in (S.parents[1] / "stablecoin-onchain-data/.env").read_text().splitlines():
        if line.startswith("GRAPH_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise RuntimeError("GRAPH_API_KEY not found")


def gql(url, variables, retries=6):
    for i in range(retries):
        r = requests.post(url, json={"query": Q, "variables": variables}, timeout=60)
        if r.status_code == 200 and "errors" not in r.json():
            return r.json()["data"]["swaps"]
        time.sleep(0.8 * 2 ** i)
    raise RuntimeError(f"subgraph query failed: {r.status_code} {r.text[:200]}")


def window_swaps(url, start, end):
    """All swaps in [start, end); paged on timestamp, ties de-duplicated by id."""
    out, cursor = {}, start
    while True:
        page = gql(url, {"pool": POOL, "start": cursor, "end": end, "first": PAGE})
        out.update({s["id"]: s for s in page})
        if len(page) < PAGE:
            return list(out.values())
        last = int(page[-1]["timestamp"])
        if last == cursor:                     # > PAGE swaps in one second: cannot page further on timestamp
            raise RuntimeError(f"more than {PAGE} swaps at t={cursor}")
        cursor = last


def to_frame(rows):
    d = pd.DataFrame(rows)
    d["time"] = pd.to_datetime(d.timestamp, unit="s", utc=True)
    return d


def fetch_thresholds(url, thresholds):
    """Swaps in the merged windows of the pre-holdout onsets at every threshold (no onset column)."""
    import sys
    sys.path[:0] = [str(S.parent), str(S)]
    import compute_results as CR
    from early_warning.events import event_onsets
    ew, context, _, _ = CR.setup()
    h0 = pd.Timestamp("2025-01-15 18:00", tz="UTC")
    starts = sorted({int(t.timestamp()) for k in thresholds
                     for t in event_onsets(context, k, ew.depeg_event_reset_hours) if t < h0})
    spans = []
    for a in starts:                                         # merge overlapping [onset, onset + 25 h)
        b = a + 25 * 3600
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    rows = []
    for a, b in spans:
        sw = window_swaps(url, a, b)
        rows += [dict(timestamp=int(s["timestamp"]), log_index=int(s["logIndex"]), id=s["id"],
                      P=(int(s["sqrtPriceX96"]) / 2 ** 96) ** 2, amountUSD=float(s["amountUSD"])) for s in sw]
        print(f"{pd.Timestamp(a, unit='s', tz='UTC')} +{(b - a) / 3600:.0f} h: {len(sw)} swaps", flush=True)
    d = to_frame(rows).drop_duplicates("id").sort_values(["timestamp", "log_index"]).reset_index(drop=True)
    out = S / "data/threshold_sensitivity/swaps.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out, index=False)
    print(f"{len(spans)} windows, {len(d)} swaps -> {out}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", type=float, nargs="*", default=None)
    a = ap.parse_args()
    url = SUBGRAPH.format(api_key())
    if a.thresholds:
        return fetch_thresholds(url, a.thresholds)
    sims = pd.read_csv(S / "data/cost_loss_sims.csv", parse_dates=["t"])
    onsets = sims[sims.kind.eq("event")].drop_duplicates("t").dropna(subset=["peak"]).t.sort_values()
    rows = []
    for t in onsets:
        start = int(t.timestamp())
        sw = window_swaps(url, start, start + 25 * 3600)
        rows += [dict(onset=t, timestamp=int(s["timestamp"]), log_index=int(s["logIndex"]), id=s["id"],
                      P=(int(s["sqrtPriceX96"]) / 2 ** 96) ** 2, amountUSD=float(s["amountUSD"])) for s in sw]
        print(f"{t}: {len(sw)} swaps", flush=True)
    d = pd.DataFrame(rows)
    d["time"] = pd.to_datetime(d.timestamp, unit="s", utc=True)
    d = d.sort_values(["onset", "timestamp", "log_index"]).reset_index(drop=True)   # block order within a second
    d.to_parquet(S / "data/event_swaps.parquet", index=False)
    print(f"{len(d)} swaps -> {S / 'data/event_swaps.parquet'}")


if __name__ == "__main__":
    main()
