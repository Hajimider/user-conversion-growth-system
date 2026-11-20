from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np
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


def load_events(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    elif path.suffix.lower() in {".csv", ".tsv"}:
        frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
    else:
        raise ValueError(f"unsupported event file: {path.suffix}")
    return normalize_events(frame)


RECSYS_EVENT_FILES = {
    "product_buy.parquet": "product_buy",
    "add_to_cart.parquet": "add_to_cart",
    "remove_from_cart.parquet": "remove_from_cart",
    "page_visit.parquet": "page_visit",
    "search_query.parquet": "search_query",
}


def parse_time_bound(value: str | None, *, end_inclusive: bool = False) -> pd.Timestamp | None:
    """Parse a local Parquet timestamp bound with an explicit date-only policy."""
    if value is None:
        return None
    text = str(value).strip()
    bound = pd.Timestamp(text)
    if end_inclusive and len(text) == 10:
        bound = bound + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    return bound


def _select_recsys_users(root: Path, user_limit: int | None) -> tuple[set[object] | None, dict]:
    if user_limit is None:
        return None, {"enabled": False}
    if user_limit < 1:
        raise ValueError("user_limit must be at least 1")
    candidates: set[object] = set()
    try:
        import pyarrow.parquet as pq

        for filename in RECSYS_EVENT_FILES:
            path = root / filename
            if not path.exists():
                continue
            parquet = pq.ParquetFile(path)
            if "client_id" not in parquet.schema.names:
                continue
            for batch in parquet.iter_batches(columns=["client_id"], batch_size=250_000):
                candidates.update(value for value in batch.column("client_id").to_pylist() if value is not None)
    except ImportError:
        for filename in RECSYS_EVENT_FILES:
            path = root / filename
            if path.exists():
                candidates.update(pd.read_parquet(path, columns=["client_id"])["client_id"].dropna().tolist())
    ordered = sorted(candidates, key=lambda value: str(value))
    target = min(user_limit, len(ordered))
    rng = np.random.default_rng(2026)
    selected = {ordered[index] for index in sorted(rng.choice(len(ordered), size=target, replace=False))} if target else set()
    return selected, {
        "enabled": True,
        "candidate_users": len(ordered),
        "requested_users": user_limit,
        "selected_users": len(selected),
        "sampling_rule": "all-event users, deterministic random sample without replacement",
        "sampling_seed": 2026,
    }


def deduplicate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicates under the canonical event contract."""
    return events.drop_duplicates(CANONICAL_COLUMNS, keep="first").reset_index(drop=True)


def load_recsys_directory(directory: str | Path, limit_per_file: int | None = None, start_time: str | None = None, end_time: str | None = None, user_limit: int | None = None) -> pd.DataFrame:
    """Load extracted Synerise event Parquet files into the internal contract."""
    root = Path(directory)
    if not any((root / filename).exists() for filename in RECSYS_EVENT_FILES) and (root / "input").is_dir():
        root = root / "input"
    selected_users, sampling = _select_recsys_users(root, user_limit)
    start_bound = parse_time_bound(start_time)
    end_bound = parse_time_bound(end_time, end_inclusive=True)
    frames = []
    for filename, event_type in RECSYS_EVENT_FILES.items():
        path = root / filename
        if not path.exists():
            continue
        filters = []
        if start_bound is not None:
            filters.append(("timestamp", ">=", start_bound.to_pydatetime()))
        if end_bound is not None:
            filters.append(("timestamp", "<=", end_bound.to_pydatetime()))
        if selected_users is not None:
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(path)
            selected_frames = []
            for batch in parquet.iter_batches(batch_size=250_000):
                part = batch.to_pandas()
                if start_bound is not None or end_bound is not None:
                    part["timestamp"] = pd.to_datetime(part["timestamp"], errors="raise", utc=True).dt.tz_localize(None)
                part = part[part["client_id"].isin(selected_users)]
                if start_bound is not None:
                    part = part[part["timestamp"] >= start_bound]
                if end_bound is not None:
                    part = part[part["timestamp"] <= end_bound]
                if not part.empty:
                    selected_frames.append(part)
            frame = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame(columns=parquet.schema.names)
            if limit_per_file is not None and len(frame) > limit_per_file:
                frame = frame.sample(limit_per_file, random_state=2026).sort_values("timestamp")
        elif filters and limit_per_file is not None:
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(path)
            timestamp_index = parquet.schema.names.index("timestamp")
            candidates = []
            for group_index in range(parquet.num_row_groups):
                stats = parquet.metadata.row_group(group_index).column(timestamp_index).statistics
                if stats and stats.has_min_max:
                    group_start, group_end = pd.Timestamp(stats.min), pd.Timestamp(stats.max)
                    if start_bound is not None and group_end < start_bound:
                        continue
                    if end_bound is not None and group_start > end_bound:
                        continue
                candidates.append(group_index)
            selected_frames = []
            remaining = limit_per_file
            for position, group_index in enumerate(candidates):
                table = parquet.read_row_group(group_index)
                part = table.to_pandas()
                part["timestamp"] = pd.to_datetime(part["timestamp"], errors="raise", utc=True).dt.tz_localize(None)
                if start_bound is not None:
                    part = part[part["timestamp"] >= start_bound]
                if end_bound is not None:
                    part = part[part["timestamp"] <= end_bound]
                take = min(len(part), max(0, int(np.ceil(remaining / max(len(candidates) - position, 1)))))
                if take:
                    indices = np.linspace(0, len(part) - 1, take, dtype=int)
                    selected_frames.append(part.iloc[indices])
                    remaining -= take
            frame = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame(columns=parquet.schema.names)
        elif filters:
            try:
                frame = pd.read_parquet(path, filters=filters)
            except Exception as exc:
                if type(exc).__name__ != "ArrowNotImplementedError":
                    raise
                frame = pd.read_parquet(path)
                frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
                if start_bound is not None:
                    frame = frame[frame["timestamp"] >= start_bound]
                if end_bound is not None:
                    frame = frame[frame["timestamp"] <= end_bound]
        elif limit_per_file is None:
            frame = pd.read_parquet(path)
        else:
            try:
                import pyarrow.parquet as pq
                parquet = pq.ParquetFile(path)
                batches = []
                groups = parquet.num_row_groups
                base, remainder = divmod(limit_per_file, groups)
                for group_index in range(groups):
                    take = base + (group_index < remainder)
                    if take:
                        batches.append(parquet.read_row_group(group_index).slice(0, take).to_pandas())
                frame = pd.concat(batches, ignore_index=True)
            except ImportError:
                frame = pd.read_parquet(path).head(limit_per_file)
        frame = frame.copy()
        frame["event_type"] = event_type
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no RecSys event Parquet files found in {root}")
    events = normalize_events(pd.concat(frames, ignore_index=True, sort=False))
    events.attrs["recsys_sampling"] = sampling
    events.attrs["time_filter"] = {
        "start": start_bound.isoformat() if start_bound is not None else None,
        "end": end_bound.isoformat() if end_bound is not None else None,
        "end_inclusive_for_date_only": True,
    }
    return events


def generate_synthetic_events(seed: int = 20261024, users: int = 240, days: int = 120) -> pd.DataFrame:
    """Create a deterministic offline demo; it is explicitly teaching data."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01", tz="UTC")
    rows: list[dict[str, object]] = []
    propensities = rng.beta(2.0, 7.0, users)
    for i in range(users):
        uid = f"U{i:05d}"
        for day in range(days):
            date = start + pd.Timedelta(days=day)
            active = rng.random() < (0.18 + 0.58 * propensities[i])
            if not active:
                continue
            views = int(rng.poisson(1.3 + 4.0 * propensities[i])) + 1
            for _ in range(views):
                item = f"P{rng.integers(1, 500):04d}"
                stamp = date + pd.Timedelta(minutes=int(rng.integers(0, 1440)))
                rows.append({"user_id": uid, "timestamp": stamp, "event_type": "view", "item_id": item, "session_id": f"S{i}_{day}"})
            if rng.random() < 0.18 + 0.55 * propensities[i]:
                rows.append({"user_id": uid, "timestamp": date + pd.Timedelta(minutes=1450), "event_type": "search", "item_id": pd.NA, "session_id": f"S{i}_{day}"})
            if rng.random() < 0.06 + 0.50 * propensities[i]:
                item = f"P{rng.integers(1, 500):04d}"
                rows.append({"user_id": uid, "timestamp": date + pd.Timedelta(minutes=1460), "event_type": "add_to_cart", "item_id": item, "session_id": f"S{i}_{day}"})
                if rng.random() < 0.08 + 0.68 * propensities[i]:
                    rows.append({"user_id": uid, "timestamp": date + pd.Timedelta(minutes=1470), "event_type": "purchase", "item_id": item, "session_id": f"S{i}_{day}"})
    return normalize_events(pd.DataFrame(rows))


def quality_report(events: pd.DataFrame, source: str, synthetic: bool = False) -> dict:
    timestamps = events["timestamp"].dropna()
    known = {"view", "search", "add_to_cart", "remove_from_cart", "purchase"}
    missing_rates = {str(col): float(events[col].isna().mean()) for col in events.columns}
    duplicate_rows = int(events.duplicated(CANONICAL_COLUMNS).sum())
    return {
        "source": source,
        "synthetic_demo": synthetic,
        "rows": int(len(events)),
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


def build_recsys_manifest(directory: str | Path, download_url: str | None = None, downloaded_at: str | None = None, subset_quality: dict | None = None) -> dict:
    """Create a lightweight, auditable manifest without loading all event rows."""
    root = Path(directory)
    files = []
    event_starts = []
    event_ends = []
    for path in sorted(root.rglob("*.parquet")):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        entry = {"file": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
        try:
            import pyarrow.parquet as pq
            metadata = pq.ParquetFile(path).metadata
            entry["rows"] = int(metadata.num_rows)
            entry["columns"] = list(pq.ParquetFile(path).schema.names)
            if "timestamp" in entry["columns"]:
                timestamp_index = entry["columns"].index("timestamp")
                stats = [metadata.row_group(i).column(timestamp_index).statistics for i in range(metadata.num_row_groups)]
                stats = [stat for stat in stats if stat and stat.has_min_max]
                if stats:
                    entry["start"] = min(str(stat.min) for stat in stats)
                    entry["end"] = max(str(stat.max) for stat in stats)
                    event_starts.append(entry["start"])
                    event_ends.append(entry["end"])
        except ImportError:
            entry["rows"] = None
            entry["columns"] = None
        files.append(entry)
    if not files:
        raise FileNotFoundError(f"no Parquet files found in {root}")
    total_rows = sum(entry.get("rows") or 0 for entry in files)
    event_counts = {
        name.removesuffix(".parquet"): entry.get("rows")
        for name, entry in ((Path(item["file"]).name, item) for item in files)
        if name in RECSYS_EVENT_FILES
    }
    manifest = {
        "source": "RecSys Challenge 2025 / Synerise",
        "directory": root.name,
        "download_url": download_url,
        "downloaded_at": downloaded_at,
        "start": min(event_starts) if event_starts else None,
        "end": max(event_ends) if event_ends else None,
        "total_rows": total_rows,
        "event_file_rows": event_counts,
        "files": files,
        "license_note": "Repository code is MIT; dataset license must follow the official download page and challenge terms.",
        "summary_note": "Full-file metadata and row counts are recorded here; user/item counts and duplicate rates are measured on the controlled subset below.",
    }
    if subset_quality is not None:
        manifest["controlled_subset_quality"] = {
            "rows": subset_quality.get("rows"),
            "rows_before_dedup": subset_quality.get("rows_before_dedup"),
            "rows_removed_by_dedup": subset_quality.get("rows_removed_by_dedup"),
            "users": subset_quality.get("users"),
            "items": subset_quality.get("items"),
            "event_counts": subset_quality.get("event_counts"),
            "input_duplicate_rows": subset_quality.get("input_duplicate_rows"),
            "input_duplicate_rate": subset_quality.get("input_duplicate_rate"),
            "sampling": subset_quality.get("sampling"),
            "time_filter": subset_quality.get("time_filter"),
        }
    return manifest
