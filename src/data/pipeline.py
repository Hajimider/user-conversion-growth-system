from __future__ import annotations

import pandas as pd

CANONICAL_COLUMNS = ["user_id", "timestamp", "event_type", "item_id", "session_id"]
EVENT_ALIASES = {
    "view": "view", "page_view": "view", "page_visit": "view", "product_view": "view", "impression": "view",
    "search": "search", "search_query": "search",
    "add_to_cart": "add_to_cart", "cart": "add_to_cart", "add": "add_to_cart",
    "remove_from_cart": "remove_from_cart", "remove": "remove_from_cart",
    "purchase": "purchase", "buy": "purchase", "transaction": "purchase", "product_buy": "purchase",
}


def normalize_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common public-dataset names to the internal event contract."""
    aliases = {
        "client_id": "user_id", "customer_id": "user_id", "visitorid": "user_id",
        "datetime": "timestamp", "event_time": "timestamp", "date": "timestamp",
        "event": "event_type", "type": "event_type", "sku": "item_id", "product_id": "item_id",
        "session": "session_id", "sessionid": "session_id",
    }
    out = frame.rename(columns={c: aliases.get(c.lower(), c) for c in frame.columns}).copy()
    required = {"user_id", "timestamp", "event_type"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    for col in ["item_id", "session_id"]:
        if col not in out:
            out[col] = pd.NA
    out["user_id"] = out["user_id"].astype(str)
    parsed_timestamp = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)
    if parsed_timestamp.isna().any():
        bad_rows = parsed_timestamp[parsed_timestamp.isna()].index.tolist()[:5]
        raise ValueError(f"unparseable timestamps at rows {bad_rows}")
    out["timestamp"] = parsed_timestamp
    out["event_type_raw"] = out["event_type"].astype(str).str.lower().str.strip()
    out["event_type"] = out["event_type_raw"].map(EVENT_ALIASES).fillna("unknown")
    out["item_id"] = out["item_id"].astype("string")
    out["session_id"] = out["session_id"].astype("string")
    return out[CANONICAL_COLUMNS + ["event_type_raw"]].sort_values("timestamp").reset_index(drop=True)


RECSYS_EVENT_FILES = {
    "product_buy.parquet": "product_buy",
    "add_to_cart.parquet": "add_to_cart",
    "remove_from_cart.parquet": "remove_from_cart",
    "page_visit.parquet": "page_visit",
    "search_query.parquet": "search_query",
}


def deduplicate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicates under the canonical event contract."""
    return events.drop_duplicates(CANONICAL_COLUMNS, keep="first").reset_index(drop=True)


def quality_report(events: pd.DataFrame, source: str, synthetic: bool = False) -> dict:
    timestamps = events["timestamp"].dropna()
    known = {"view", "search", "add_to_cart", "remove_from_cart", "purchase"}
    missing_rates = {str(col): float(events[col].isna().mean()) for col in events.columns}
    duplicate_rows = int(events.duplicated(CANONICAL_COLUMNS).sum())
    return {
        "source": source,
        "synthetic_demo": synthetic,
        "rows": len(events),
        "users": int(events["user_id"].nunique()),
        "items": int(events["item_id"].nunique(dropna=True)),
        "event_counts": {str(k): int(v) for k, v in events["event_type"].value_counts().items()},
        "unknown_event_rows": int((~events["event_type"].isin(known)).sum()),
        "missing_timestamp_rows": int(events["timestamp"].isna().sum()),
        "duplicate_rows": duplicate_rows,
        "duplicate_rate": float(duplicate_rows / max(len(events), 1)),
        "missing_rates": missing_rates,
        "timestamp_anomaly_rows": int(events["timestamp"].isna().sum()),
        "start": timestamps.min().isoformat() if not timestamps.empty else None,
        "end": timestamps.max().isoformat() if not timestamps.empty else None,
        "license_note": "Verify the source license and calendar range after download." if not synthetic else "Fixed-seed teaching data; not real business evidence.",
    }
