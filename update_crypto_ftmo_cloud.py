#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
update_crypto_ftmo_cloud.py
Lean Hourly Raw Exogenous PitVault + USD Red-News Updater (0% strategy/model code).

Emits ONLY:
  - crypto_ftmo_pit_vault.bin     (rolling 3,600 x 64 float64, ~1.87 MB, 5-Gate checksum)
  - crypto_ftmo_red_news_utc.csv  (USD High-Impact calendar, refreshed max 2x/day)
  - crypto_ftmo_last_update.txt   (run status summary)
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
import requests

import crypto_pit_vault as cpv

REPO_DIR = Path(__file__).resolve().parent
PIT_BIN_NAME = "crypto_ftmo_pit_vault.bin"
NEWS_CSV_NAME = "crypto_ftmo_red_news_utc.csv"
STATUS_TXT_NAME = "crypto_ftmo_last_update.txt"

TARGET_ROWS = int(os.environ.get("PIT_TARGET_ROWS", "3600"))
FETCH_HOURS = int(os.environ.get("PIT_FETCH_HOURS", "72"))
UA_HEADER = {"User-Agent": "Mozilla/5.0 (compatible; CryptoFTMO-PitVault/3.3)"}
SECRET_PAT = re.compile(r"(ghp_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|\d{8,10}:[A-Za-z0-9_-]{30,})")


def redact_secrets(text: str) -> str:
    return SECRET_PAT.sub("***REDACTED***", str(text))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(text.encode("utf-8"))
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2)
    path.write_bytes(text.encode("utf-8"))


def _http_get_json(url: str, timeout: float = 10.0):
    for attempt in range(2):
        try:
            r = requests.get(url, headers=UA_HEADER, timeout=timeout)
            if r.status_code == 200:
                return r.json(), ""
            err = f"HTTP {r.status_code}"
        except Exception as exc:
            err = redact_secrets(str(exc))[:120]
        if attempt == 0:
            time.sleep(0.6)
    return None, err


def load_news_timestamps(news_path: Path) -> np.ndarray:
    if not news_path.exists():
        return np.zeros(0, dtype=np.int64)
    vals: List[int] = []
    for ln in news_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if s.isdigit() and int(s) > 1500000000:
            vals.append(int(s))
    return np.unique(np.array(vals, dtype=np.int64)) if vals else np.zeros(0, dtype=np.int64)


def refresh_red_news_if_due(news_path: Path, now_utc: int) -> Tuple[np.ndarray, str]:
    existing = load_news_timestamps(news_path)
    now_dt = datetime.fromtimestamp(now_utc, tz=timezone.utc)
    force = os.environ.get("FORCE_NEWS_REFRESH", "0") == "1"
    due = (not news_path.exists()) or (len(existing) == 0) or (now_dt.hour in (0, 12)) or force
    if not due:
        return existing, f"cached(n={len(existing)})"

    fetched: List[int] = []
    errors: List[str] = []
    for url, optional_404 in (
        ("https://nfs.faireconomy.media/ff_calendar_thisweek.json", False),
        ("https://nfs.faireconomy.media/ff_calendar_nextweek.json", True),
    ):
        data, err = _http_get_json(url)
        if not isinstance(data, list):
            if not (optional_404 and err == "HTTP 404"):
                errors.append(err or "bad_json")
            continue
        for ev in data:
            if not isinstance(ev, dict):
                continue
            if str(ev.get("country", "")).upper() != "USD":
                continue
            if str(ev.get("impact", "")).lower() != "high":
                continue
            raw_d = str(ev.get("date", "")).strip()
            if not raw_d:
                continue
            try:
                ts_e = int(datetime.fromisoformat(raw_d).astimezone(timezone.utc).timestamp())
                if ts_e > 1500000000:
                    fetched.append(ts_e)
            except Exception:
                continue

    cutoff = now_utc - 730 * 86400
    merged = sorted(set([int(x) for x in existing if int(x) >= cutoff] + fetched))
    if merged:
        atomic_write_text(news_path, "\n".join(str(x) for x in merged) + "\n")
        return np.array(merged, dtype=np.int64), f"refreshed(ff={len(fetched)},total={len(merged)})"
    if len(existing) > 0:
        return existing, f"kept_existing(err={';'.join(errors)})"
    raise RuntimeError(f"Red-news missing and fetch failed: {errors}")


def main() -> int:
    t0 = time.perf_counter()
    os.environ.setdefault("CRYPTO_FORCE_US_FALLBACK", "1")
    now_u = int(time.time())
    pit_path = REPO_DIR / PIT_BIN_NAME
    news_path = REPO_DIR / NEWS_CSV_NAME
    status_path = REPO_DIR / STATUS_TXT_NAME

    news_ts, news_status = refresh_red_news_if_due(news_path, now_u)
    chk, srcs, pv_sec = cpv.update_rolling_pit_vault_us_safe(
        pit_path, target_rows=TARGET_ROWS, fetch_hours=FETCH_HOURS, now_utc=now_u
    )
    fails = {k: v for k, v in srcs.items() if "FAIL" in str(v)}
    ts_last_iso = datetime.fromtimestamp(int(chk["ts_last"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    total_sec = time.perf_counter() - t0

    status_lines = [
        "mode=RAW_EXOGENOUS_PITVAULT_V33 (0% strategy code)",
        f"updated_utc={datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"ts_last_utc={int(chk['ts_last'])}",
        f"ts_last_iso={ts_last_iso}",
        f"rows={chk['n_rows']}",
        f"cols={chk['n_cols']}",
        f"bytes={chk['bytes']}",
        f"five_gate_audit={'PASS' if chk['ok'] else 'FAIL'}",
        f"sources_ok={len(srcs) - len(fails)}/{len(srcs)}",
        f"news_status={news_status}",
        f"news_count={len(news_ts)}",
        f"elapsed_sec={total_sec:.2f}",
        f"pv_fetch_sec={pv_sec:.2f}",
    ]
    if fails:
        status_lines.append("source_fails=" + ",".join(sorted(fails.keys())))
        details = ",".join(
            f"{k}:{redact_secrets(str(fails[k])).replace(',', ';').replace(chr(10), ' ')[:80]}"
            for k in sorted(fails.keys())
        )
        status_lines.append("source_fail_details=" + details)
    atomic_write_text(status_path, "\n".join(status_lines) + "\n")
    print("\n".join(status_lines), flush=True)

    if not chk["ok"]:
        raise RuntimeError(f"PitVault 5-Gate audit FAILED: {chk}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
