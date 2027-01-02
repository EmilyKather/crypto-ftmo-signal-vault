#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
crypto_pit_vault.py
US-IP-Safe Raw Exogenous Vault for FTMO_Crypto_Engine V33 Native Core.

Mirrors FTMO_Gold_V6_PitVault.bin architecture:
  - Header  (24B): <qqii  (MAGIC=630202601, VERSION=330, n_rows, n_cols)
  - ts_utc  (8*n_rows): int64 closed-H1 UTC seconds (strictly increasing)
  - vals    (8*n_rows*n_cols): float64 row-major, ZERO NaN/Inf
  - Trailer (8B): <q rolling *31 int64 checksum (same _i64 scheme as Gold PitVault)

ZERO strategy / signal / model code lives in this vault.
Contains ONLY raw exogenous market columns that MT5 CFD bars lack.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_BINANCE_DIR = ROOT / "data_binance"
CACHE_DIR = ROOT / "_crypto_research" / "_v5_cache"
NATIVE_DIR = ROOT / "data_native"

PIT_MAGIC = 630202601
PIT_VERSION = 330
COINS_6 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "LINKUSDT", "AAVEUSDT", "BNBUSDT"]
CB_COINS_5 = COINS_6[:5]
BFX_MAP = {"BTC": "tBTCUSD", "ETH": "tETHUSD", "SOL": "tSOLUSD"}
OKX_MAP = {
    "BTCUSDT": "BTC-USDT-SWAP",
    "ETHUSDT": "ETH-USDT-SWAP",
    "SOLUSDT": "SOL-USDT-SWAP",
    "LINKUSDT": "LINK-USDT-SWAP",
    "AAVEUSDT": "AAVE-USDT-SWAP",
    "BNBUSDT": "BNB-USDT-SWAP",
}
HL_MAP = {
    "BTCUSDT": "BTC",
    "ETHUSDT": "ETH",
    "SOLUSDT": "SOL",
    "LINKUSDT": "LINK",
    "AAVEUSDT": "AAVE",
    "BNBUSDT": "BNB",
}
CB_MAP = {
    "BTCUSDT": "BTC-USD",
    "ETHUSDT": "ETH-USD",
    "SOLUSDT": "SOL-USD",
    "LINKUSDT": "LINK-USD",
    "AAVEUSDT": "AAVE-USD",
}
MON_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
UA_HEADER = {"User-Agent": "Mozilla/5.0 (compatible; CryptoFTMO-PitVault/3.3)"}

# Locked 64-column PitVault schema (all float64, strictly aligned to closed-H1 ts_utc)
PIT_COLS: List[str] = (
    [f"sp_imb_{i}" for i in range(6)]        # 0..5   : 2*tb_vol/vol - 1 in [-1, 1]
    + [f"sp_avgtrd_{i}" for i in range(6)]   # 6..11  : log(max(quote_vol / max(trades,1), 1.0))
    + [f"sp_lqv_{i}" for i in range(6)]      # 12..17 : log(max(quote_vol, 1.0))
    + [f"sp_close_{i}" for i in range(6)]    # 18..23 : Binance Vision Spot close USD
    + [f"cb_close_{i}" for i in range(5)]    # 24..28 : Coinbase USD Spot close (BTC..AAVE)
    + [f"mk_close_{i}" for i in range(6)]    # 29..34 : Perp Mark close (Binance / OKX US-safe)
    + [f"f8h_{i}" for i in range(6)]         # 35..40 : 8h-equivalent funding rate (B13B aligned)
    + [f"fevt_{i}" for i in range(6)]        # 41..46 : raw funding settlement event (0 otherwise)
    + ["der_f8h_btc", "der_f8h_eth"]         # 47..48 : Deribit perp 8h funding
    + ["dvol_btc", "dvol_eth"]               # 49..50 : Deribit DVOL 1H close
    + ["rr25_btc", "rr25_eth"]               # 51..52 : Deribit 25d risk reversal 30d
    + ["term_btc", "term_eth"]               # 53..54 : Deribit ATM term slope 30d-7d
    + ["stbl_all_usd", "stbl_eth_usd"]       # 55..56 : DefiLlama total & ETH stablecoin supply (D-1 causal)
    + [
        "bfx_btc_l", "bfx_btc_s",
        "bfx_eth_l", "bfx_eth_s",
        "bfx_sol_l", "bfx_sol_s",
    ]                                        # 57..62 : Bitfinex whale margin pos.size
    + ["bfx_fusd_size"]                      # 63     : Bitfinex fUSD margin credits.size
)
assert len(PIT_COLS) == 64
COL_IDX = {c: i for i, c in enumerate(PIT_COLS)}


def _i64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if (x & 0x8000000000000000) else x


def _compute_checksum(magic: int, n_rows: int, n_cols: int, ts_utc: np.ndarray, vals: np.ndarray) -> int:
    chk = _i64(magic)
    chk = _i64(_i64(chk * 31) + int(n_rows))
    chk = _i64(_i64(chk * 31) + int(n_cols))
    chk = _i64(_i64(chk * 31) + int(ts_utc[0]))
    chk = _i64(_i64(chk * 31) + int(ts_utc[-1]))
    for c in range(n_cols):
        chk = _i64(_i64(chk * 31) + int(math.floor(float(vals[0, c]) * 100.0)))
        chk = _i64(_i64(chk * 31) + int(math.floor(float(vals[-1, c]) * 100.0)))
    return chk


def _ffill_pos(arr: np.ndarray, init_fill: float = 0.0) -> np.ndarray:
    out = np.array(arr, dtype=np.float64, copy=True)
    last = np.nan
    for i in range(len(out)):
        v = out[i]
        if np.isfinite(v):
            last = v
        elif np.isfinite(last):
            out[i] = last
        else:
            out[i] = init_fill
    return out


def save_pit_vault_bin(path: Path, ts_utc: np.ndarray, vals: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts_a = np.ascontiguousarray(ts_utc, dtype="<i8")
    va = np.ascontiguousarray(np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0), dtype="<f8")
    n_rows, n_cols = va.shape
    assert ts_a.ndim == 1 and len(ts_a) == n_rows and n_rows >= 2
    assert n_cols == len(PIT_COLS), f"Expected {len(PIT_COLS)} cols, got {n_cols}"
    assert np.all(np.diff(ts_a) > 0), "ts_utc must be strictly increasing"
    chk = _compute_checksum(PIT_MAGIC, n_rows, n_cols, ts_a, va)
    tmp = path.with_suffix(".tmp.bin")
    with tmp.open("wb") as f:
        f.write(struct.pack("<qqii", PIT_MAGIC, PIT_VERSION, n_rows, n_cols))
        f.write(ts_a.tobytes())
        f.write(va.tobytes())
        f.write(struct.pack("<q", chk))
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2)
    os.replace(tmp, path)


def load_pit_vault_bin(path: Path) -> Tuple[np.ndarray, np.ndarray, dict]:
    with path.open("rb") as f:
        mg, ver, n_rows, n_cols = struct.unpack("<qqii", f.read(24))
        ts = np.frombuffer(f.read(n_rows * 8), dtype="<i8").astype(np.int64, copy=True)
        va = np.frombuffer(f.read(n_rows * n_cols * 8), dtype="<f8").reshape((n_rows, n_cols)).astype(np.float64, copy=True)
        fchk = struct.unpack("<q", f.read(8))[0]
    hdr = dict(magic=mg, version=ver, n_rows=n_rows, n_cols=n_cols, file_chk=fchk)
    return ts, va, hdr


def verify_pit_vault_bin(path: Path, now_utc: Optional[int] = None, max_age_sec: Optional[int] = None) -> Dict[str, object]:
    assert path.exists(), f"Missing {path}"
    ts, va, hdr = load_pit_vault_bin(path)
    n_rows, n_cols = va.shape
    exp_chk = _compute_checksum(PIT_MAGIC, n_rows, n_cols, ts, va)

    g1 = (hdr["magic"] == PIT_MAGIC) and (hdr["version"] == PIT_VERSION) and (hdr["file_chk"] == exp_chk)
    g2 = (n_cols == len(PIT_COLS))
    g3 = bool(n_rows >= 2 and np.all(np.diff(ts) > 0) and np.all((ts % 3600) == 0))
    if now_utc is not None:
        g3 = g3 and (int(ts[-1]) <= (int(now_utc) // 3600) * 3600)
    n_bad = int(np.sum(~np.isfinite(va)))
    g4 = (n_bad == 0)

    # Sanity bounds on last row
    last = va[-1]
    g5 = (
        float(last[COL_IDX["sp_close_0"]]) > 1000.0
        and float(last[COL_IDX["cb_close_0"]]) > 1000.0
        and float(last[COL_IDX["mk_close_0"]]) > 1000.0
        and 5.0 < float(last[COL_IDX["dvol_btc"]]) < 300.0
        and float(last[COL_IDX["stbl_all_usd"]]) > 1e10
        and np.all(np.abs(last[0:6]) <= 1.0001)
    )
    if max_age_sec is not None and now_utc is not None:
        g5 = g5 and (0 <= int(now_utc) - int(ts[-1]) < int(max_age_sec))

    ok = bool(g1 and g2 and g3 and g4 and g5)
    return {
        "ok": ok,
        "g1_chk": g1,
        "g2_cols": g2,
        "g3_ts": g3,
        "g4_finite": g4,
        "g5_sanity": g5,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "bytes": int(path.stat().st_size),
        "ts_first": int(ts[0]),
        "ts_last": int(ts[-1]),
        "n_bad": n_bad,
        "btc_sp": float(last[COL_IDX["sp_close_0"]]),
        "btc_cb": float(last[COL_IDX["cb_close_0"]]),
        "btc_mk": float(last[COL_IDX["mk_close_0"]]),
        "dvol_btc": float(last[COL_IDX["dvol_btc"]]),
        "stbl_b": float(last[COL_IDX["stbl_all_usd"]]) / 1e9,
        "bfx_btc_l": float(last[COL_IDX["bfx_btc_l"]]),
    }


def build_historical_pit_vault(out_path: Optional[Path] = None) -> Tuple[Path, Dict[str, object]]:
    import pandas as pd
    out_p = out_path or (NATIVE_DIR / "crypto_ftmo_pit_vault_hist.bin")
    b4 = np.load(CACHE_DIR / "v4_baseline_bundle.npz")
    ts_av = b4["ts_av"].astype(np.int64)
    ts_sec = (ts_av // 1000).astype(np.int64)
    T = len(ts_av)
    vals = np.zeros((T, len(PIT_COLS)), dtype=np.float64)

    # 1. Binance Spot 1H CSVs (exact same Binance Vision API schema)
    for ci, sym in enumerate(COINS_6):
        df = pd.read_csv(DATA_BINANCE_DIR / "klines_1h" / f"{sym}_spot_1h.csv")
        tc = (df["open_time"].to_numpy(np.int64) // 1000) + 3600
        ix = np.searchsorted(ts_sec, tc)
        ok = (ix < T) & (ts_sec[np.minimum(ix, T - 1)] == tc)
        ix = ix[ok]
        cl = df["close"].to_numpy(np.float64, copy=True)[ok]
        vol = df["volume"].to_numpy(np.float64, copy=True)[ok]
        qv = df["quote_vol"].to_numpy(np.float64, copy=True)[ok]
        trd = df["trades"].to_numpy(np.float64, copy=True)[ok]
        tb = df["taker_buy_vol"].to_numpy(np.float64, copy=True)[ok]

        imb = np.full(T, np.nan)
        imb[ix] = np.where(vol > 0, np.clip(2.0 * tb / np.maximum(vol, 1e-12) - 1.0, -1.0, 1.0), 0.0)
        atrd = np.full(T, np.nan)
        atrd[ix] = np.where((qv > 0) & (trd > 0), np.log(np.maximum(qv / np.maximum(trd, 1.0), 1.0)), np.nan)
        lqv = np.full(T, np.nan)
        lqv[ix] = np.where(qv > 0, np.log(np.maximum(qv, 1.0)), np.nan)
        spc = np.full(T, np.nan)
        spc[ix] = np.where(cl > 0, cl, np.nan)

        vals[:, COL_IDX[f"sp_imb_{ci}"]] = _ffill_pos(imb, 0.0)
        vals[:, COL_IDX[f"sp_avgtrd_{ci}"]] = _ffill_pos(atrd, 0.0)
        vals[:, COL_IDX[f"sp_lqv_{ci}"]] = _ffill_pos(lqv, 0.0)
        vals[:, COL_IDX[f"sp_close_{ci}"]] = _ffill_pos(spc, 0.0)

    # 2. Coinbase USD Spot 1H (5C: BTC..AAVE — full 2020-12..2026-11)
    df_cb = pd.read_parquet(DATA_DIR / "coinbase_1h_core5.parquet")
    for ci, sym in enumerate(CB_COINS_5):
        sub = df_cb[df_cb["symbol"] == sym]
        tc = (sub["ts_ms"].to_numpy(np.int64) // 1000) + 3600
        ic = np.searchsorted(ts_sec, tc)
        ok = (ic < T) & (ts_sec[np.minimum(ic, T - 1)] == tc)
        arr = np.full(T, np.nan)
        arr[ic[ok]] = sub["cb_close"].to_numpy(np.float64, copy=True)[ok]
        vals[:, COL_IDX[f"cb_close_{ci}"]] = _ffill_pos(arr, 0.0)

    # 3. Perp Mark Price 1H (prefer mark CSV, backfill pre-2021 from v164 parquet)
    df_mk_pq = pd.read_parquet(DATA_DIR / "v164_binance_mark_price_60c_1h.parquet", columns=["symbol", "ts_av", "mk_close"])
    for ci, sym in enumerate(COINS_6):
        arr = np.full(T, np.nan)
        sub = df_mk_pq[df_mk_pq["symbol"] == sym]
        tm0 = (sub["ts_av"].to_numpy(np.int64) // 1000)
        im0 = np.searchsorted(ts_sec, tm0)
        ok0 = (im0 < T) & (ts_sec[np.minimum(im0, T - 1)] == tm0)
        arr[im0[ok0]] = sub["mk_close"].to_numpy(np.float64, copy=True)[ok0]
        dm = pd.read_csv(DATA_BINANCE_DIR / "klines_1h" / f"{sym}_mark_1h.csv", usecols=[0, 4])
        tm = (dm.iloc[:, 0].to_numpy(np.int64) // 1000) + 3600
        im = np.searchsorted(ts_sec, tm)
        okm = (im < T) & (ts_sec[np.minimum(im, T - 1)] == tm)
        mv = dm.iloc[:, 1].to_numpy(np.float64, copy=True)[okm]
        arr[im[okm]] = np.where(mv > 0, mv, arr[im[okm]])
        vals[:, COL_IDX[f"mk_close_{ci}"]] = _ffill_pos(arr, 0.0)

    # 4. Real Funding API (B13B exact alignment: settled at ft -> bar ts_sec == ft, read via shift(1) or causally!)
    # Note: settlement at 08:00 UTC is known AT 08:00 UTC bar close (ts_sec == ft). Zero lookahead!
    for ci, sym in enumerate(COINS_6):
        fp_f = glob.glob(str(DATA_BINANCE_DIR / "funding" / f"{sym}_funding.csv"))[0]
        dff = pd.read_csv(fp_f)
        tc_col = next(c for c in dff.columns if "time" in c.lower() or "ts" in c.lower())
        rc_col = next(c for c in dff.columns if "rate" in c.lower())
        fts = np.round(dff[tc_col].to_numpy(np.int64) / 3_600_000.0).astype(np.int64) * 3600
        rates = dff[rc_col].to_numpy(np.float64, copy=True)
        # Normalize to 8h-equivalent using causal preceding spacing
        dt_h = np.full(len(fts), 8.0)
        if len(fts) > 1:
            sp = np.diff(fts) / 3600.0
            dt_h[1:] = np.clip(sp, 1.0, 8.0)
        i_f = np.searchsorted(ts_sec, fts)
        okf = (i_f < T) & (ts_sec[np.minimum(i_f, T - 1)] == fts)
        arr = np.full(T, np.nan)
        fevt = np.zeros(T, dtype=np.float64)
        arr[i_f[okf]] = rates[okf] * (8.0 / dt_h[okf])
        fevt[i_f[okf]] = rates[okf]
        vals[:, COL_IDX[f"f8h_{ci}"]] = _ffill_pos(arr, 0.0)
        vals[:, COL_IDX[f"fevt_{ci}"]] = fevt

    # 5. Deribit Perp Funding 1H
    df_der = pd.read_parquet(DATA_DIR / "v56_deribit_funding_1h.parquet").sort_values("ts_ms")
    tsd = (df_der["ts_ms"].to_numpy(np.int64) // 1000) + 3600
    id_ = np.searchsorted(ts_sec, tsd)
    okd = (id_ < T) & (ts_sec[np.minimum(id_, T - 1)] == tsd)
    for col_src, col_dst in (("der_btc_f8h", "der_f8h_btc"), ("der_eth_f8h", "der_f8h_eth")):
        arr = np.full(T, np.nan)
        arr[id_[okd]] = df_der[col_src].to_numpy(np.float64, copy=True)[okd]
        vals[:, COL_IDX[col_dst]] = _ffill_pos(arr, 0.0)

    # 6. Deribit DVOL 1H
    df_dv = pd.read_parquet(DATA_DIR / "v81_deribit_dvol_1h.parquet")
    for cur, col_dst in (("BTC", "dvol_btc"), ("ETH", "dvol_eth")):
        sub = df_dv[df_dv["currency"] == cur]
        tsd2 = (sub["ts_av"].to_numpy(np.int64) // 1000)
        id2 = np.searchsorted(ts_sec, tsd2)
        okd2 = (id2 < T) & (ts_sec[np.minimum(id2, T - 1)] == tsd2)
        arr = np.full(T, np.nan)
        arr[id2[okd2]] = sub["dvol_c"].to_numpy(np.float64, copy=True)[okd2]
        vals[:, COL_IDX[col_dst]] = _ffill_pos(arr, 0.0)

    # 7. Deribit Options Surface Daily (strictly +1D causal!)
    df_opt = pd.read_parquet(DATA_DIR / "v5_deribit_options_surface_daily.parquet")
    for cur, cr, ct in (("BTC", "rr25_btc", "term_btc"), ("ETH", "rr25_eth", "term_eth")):
        sub = df_opt[df_opt["currency"] == cur].sort_values("date_utc")
        dts_o = np.array([
            int(pd.Timestamp(x).tz_localize("UTC").timestamp()) if pd.Timestamp(x).tzinfo is None
            else int(pd.Timestamp(x).timestamp())
            for x in sub["date_utc"]
        ], dtype=np.int64) + 86400
        rr = sub["rr25_30d"].to_numpy(np.float64, copy=True)
        tm = sub["term_30_7"].to_numpy(np.float64, copy=True)
        pos = np.searchsorted(dts_o, ts_sec, side="right") - 1
        vals[:, COL_IDX[cr]] = np.where(pos >= 0, np.nan_to_num(rr[np.clip(pos, 0, len(rr) - 1)], nan=0.0), 0.0)
        vals[:, COL_IDX[ct]] = np.where(pos >= 0, np.nan_to_num(tm[np.clip(pos, 0, len(tm) - 1)], nan=0.0), 0.0)

    # 8. DefiLlama Stablecoin Supply (strictly +1D causal!)
    df_st = pd.read_parquet(DATA_DIR / "v56_sentiment_defi_stbl_daily.parquet").sort_values("date_utc").ffill()
    dts_s = np.array([
        int(pd.Timestamp(x).tz_localize("UTC").timestamp()) if pd.Timestamp(x).tzinfo is None
        else int(pd.Timestamp(x).timestamp())
        for x in df_st["date_utc"]
    ], dtype=np.int64) + 86400
    pos_s = np.searchsorted(dts_s, ts_sec, side="right") - 1
    sa = df_st["stbl_chain_all"].to_numpy(np.float64, copy=True)
    se = df_st["stbl_chain_eth"].to_numpy(np.float64, copy=True)
    vals[:, COL_IDX["stbl_all_usd"]] = np.where(pos_s >= 0, np.nan_to_num(sa[np.clip(pos_s, 0, len(sa) - 1)], nan=0.0), 0.0)
    vals[:, COL_IDX["stbl_eth_usd"]] = np.where(pos_s >= 0, np.nan_to_num(se[np.clip(pos_s, 0, len(se) - 1)], nan=0.0), 0.0)

    # 9. Bitfinex Whale Margin Long/Short + fUSD Supply
    df_bfx = pd.read_parquet(DATA_DIR / "v116_bitfinex_whale_margin_pos_1h.parquet")
    tb_s = (df_bfx["ts_av"].to_numpy(np.int64) // 1000)
    ib = np.searchsorted(ts_sec, tb_s)
    okb = (ib < T) & (ts_sec[np.minimum(ib, T - 1)] == tb_s)
    for src_c, dst_c in (
        ("btc_long", "bfx_btc_l"), ("btc_short", "bfx_btc_s"),
        ("eth_long", "bfx_eth_l"), ("eth_short", "bfx_eth_s"),
        ("sol_long", "bfx_sol_l"), ("sol_short", "bfx_sol_s"),
        ("fusd_supply", "bfx_fusd_size"),
    ):
        arr = np.full(T, np.nan)
        arr[ib[okb]] = pd.to_numeric(df_bfx[src_c], errors="coerce").to_numpy(np.float64)[okb]
        vals[:, COL_IDX[dst_c]] = _ffill_pos(arr, 0.0)

    save_pit_vault_bin(out_p, ts_sec, vals)
    schema_p = NATIVE_DIR / "pit_vault_schema.json"
    schema_p.write_text(json.dumps({
        "magic": PIT_MAGIC,
        "version": PIT_VERSION,
        "n_cols": len(PIT_COLS),
        "cols": PIT_COLS,
        "coins_6": COINS_6,
        "cb_coins_5": CB_COINS_5,
        "ts_first": int(ts_sec[0]),
        "ts_last": int(ts_sec[-1]),
        "n_rows": int(T),
    }, indent=2), encoding="utf-8")

    chk = verify_pit_vault_bin(out_p)
    return out_p, chk


# ==============================================================================
# US-IP-SAFE LIVE FETCHER (ZERO fapi.binance.com when CRYPTO_FORCE_US_FALLBACK=1)
# ==============================================================================
def _http_get_json(url: str, timeout: float = 12.0, retries: int = 1):
    last_err = ""
    for att in range(retries + 1):
        sleep_s = 0.4 * (att + 1)
        try:
            r = requests.get(url, headers=UA_HEADER, timeout=timeout)
            if r.status_code == 200:
                return r.json(), ""
            last_err = f"HTTP {r.status_code}"
            if r.status_code == 429:
                ra_raw = str(r.headers.get("Retry-After", "")).strip()
                try:
                    sleep_s = max(0.8, min(4.0, float(ra_raw)))
                except Exception:
                    sleep_s = min(4.0, 0.8 * (att + 1))
            elif r.status_code >= 500:
                sleep_s = min(4.0, 0.7 * (att + 1))
        except Exception as exc:
            last_err = str(exc)[:100]
        if att < retries:
            time.sleep(sleep_s)
    return None, last_err


def _http_post_json(url: str, payload: dict, timeout: float = 12.0, retries: int = 1):
    last_err = ""
    for att in range(retries + 1):
        try:
            r = requests.post(url, json=payload, headers=UA_HEADER, timeout=timeout)
            if r.status_code == 200:
                return r.json(), ""
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:
            last_err = str(exc)[:100]
        if att < retries:
            time.sleep(0.4 * (att + 1))
    return None, last_err


def _bs_forward_delta(fwd: float, strike: float, sigma: float, t_yr: float, is_call: bool) -> float:
    if fwd <= 0.0 or strike <= 0.0 or sigma <= 0.0 or t_yr <= 0.0:
        return math.nan
    s_rt = sigma * math.sqrt(t_yr)
    d1 = (math.log(fwd / strike) + 0.5 * sigma * sigma * t_yr) / s_rt
    nd1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    return nd1 if is_call else (nd1 - 1.0)


def fetch_live_pit_vault_us_safe(
    out_path: Path,
    lookback_hours: int = 336,
    now_utc: Optional[int] = None,
) -> Tuple[Dict[str, object], Dict[str, str], float]:
    t0 = time.perf_counter()
    now_u = int(now_utc if now_utc is not None else time.time())
    last_closed = (now_u // 3600) * 3600
    T = int(lookback_hours)
    ts_grid = np.arange(last_closed - (T - 1) * 3600, last_closed + 1, 3600, dtype=np.int64)
    t2i = {int(t): i for i, t in enumerate(ts_grid)}
    vals = np.zeros((T, len(PIT_COLS)), dtype=np.float64)
    srcs: Dict[str, str] = {}
    force_us = os.environ.get("CRYPTO_FORCE_US_FALLBACK", "1") == "1"

    def job_bn_spot(ci: int, sym: str):
        imb = np.full(T, np.nan); atrd = np.full(T, np.nan); lqv = np.full(T, np.nan); cl = np.full(T, np.nan)
        end_ms = last_closed * 1000 - 1
        lim = min(1000, T + 4)
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval=1h&limit={lim}&endTime={end_ms}"
        data, err = _http_get_json(url, timeout=10.0)
        n = 0
        if isinstance(data, list):
            for k in data:
                tc = (int(k[0]) // 1000) + 3600
                ri = t2i.get(tc)
                if ri is None:
                    continue
                c_v = float(k[4]); v_v = float(k[5]); q_v = float(k[7]); tr_v = float(k[8]); tb_v = float(k[9])
                if c_v > 0:
                    cl[ri] = c_v
                    imb[ri] = max(-1.0, min(1.0, 2.0 * tb_v / max(v_v, 1e-12) - 1.0)) if v_v > 0 else 0.0
                    if q_v > 0:
                        lqv[ri] = math.log(max(q_v, 1.0))
                        if tr_v > 0:
                            atrd[ri] = math.log(max(q_v / tr_v, 1.0))
                    n += 1
        return ("sp", ci, imb, atrd, lqv, cl, f"bn_vision({n})" if n else f"FAIL({err})")

    def job_cb(ci: int, sym: str):
        pair = CB_MAP[sym]
        arr = np.full(T, np.nan)
        end_ts = last_closed
        rem = T + 4
        n = 0
        while rem > 0:
            batch = min(300, rem)
            st_ts = end_ts - batch * 3600
            s_iso = datetime.fromtimestamp(st_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            e_iso = datetime.fromtimestamp(end_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            url = f"https://api.exchange.coinbase.com/products/{pair}/candles?granularity=3600&start={s_iso}&end={e_iso}"
            data, _ = _http_get_json(url, timeout=10.0)
            if not isinstance(data, list):
                break
            for row in data:
                tc = int(row[0]) + 3600
                ri = t2i.get(tc)
                if ri is not None and float(row[4]) > 0:
                    arr[ri] = float(row[4])
                    n += 1
            end_ts = st_ts
            rem -= batch
        return ("cb", ci, arr, f"coinbase({n})" if n else "FAIL")

    def job_mark(ci: int, sym: str):
        arr = np.full(T, np.nan)
        if not force_us:
            url = f"https://fapi.binance.com/fapi/v1/markPriceKlines?symbol={sym}&interval=1h&limit={min(500, T+4)}&endTime={last_closed*1000-1}"
            data, _ = _http_get_json(url, timeout=6.0, retries=0)
            if isinstance(data, list):
                for k in data:
                    ri = t2i.get((int(k[0]) // 1000) + 3600)
                    if ri is not None and float(k[4]) > 0:
                        arr[ri] = float(k[4])
                if np.sum(np.isfinite(arr)) >= int(T * 0.5):
                    return ("mk", ci, arr, f"bn_fapi({int(np.sum(np.isfinite(arr)))})")
        okx_p = OKX_MAP[sym]
        after_ms = ""
        n = 0
        for _ in range((T + 99) // 100 + 1):
            u = f"https://www.okx.com/api/v5/market/mark-price-candles?instId={okx_p}&bar=1H&limit=100"
            if after_ms:
                u += f"&after={after_ms}"
            js, _ = _http_get_json(u, timeout=8.0)
            rows = js.get("data", []) if isinstance(js, dict) else []
            if not rows:
                break
            min_ms = None
            for r in rows:
                t_ms = int(r[0])
                ri = t2i.get((t_ms // 1000) + 3600)
                if ri is not None and float(r[4]) > 0:
                    arr[ri] = float(r[4]); n += 1
                if min_ms is None or t_ms < min_ms:
                    min_ms = t_ms
            if min_ms is None or len(rows) < 90:
                break
            after_ms = str(min_ms)
        if n > 0:
            return ("mk", ci, arr, f"okx({n})")
        # US-IP-safe fallback: Hyperliquid 1h perp candleSnapshot
        hl_coin = sym.replace("USDT", "")
        st_ms = int(ts_grid[0]) * 1000 - 3600_000
        en_ms = last_closed * 1000
        js_hl, _ = _http_post_json(
            "https://api.hyperliquid.xyz/info",
            {"type": "candleSnapshot", "req": {"coin": hl_coin, "interval": "1h", "startTime": st_ms, "endTime": en_ms}},
            timeout=10.0,
        )
        if isinstance(js_hl, list):
            for r in js_hl:
                t_ms = int(r.get("t", 0))
                ri = t2i.get((t_ms // 1000) + 3600)
                cv = float(r.get("c", 0.0) or 0.0)
                if ri is not None and cv > 0:
                    arr[ri] = cv
                    n += 1
        return ("mk", ci, arr, f"hl({n})" if n else "FAIL")

    def job_fund(ci: int, sym: str):
        arr = np.full(T, np.nan); fevt = np.zeros(T, dtype=np.float64)
        if not force_us:
            d_bn, _ = _http_get_json(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&limit=500", timeout=6.0, retries=0)
            if isinstance(d_bn, list) and len(d_bn) >= 10:
                rows = sorted((int(round(int(r["fundingTime"]) / 3_600_000.0)) * 3600, float(r["fundingRate"])) for r in d_bn)
                dt_h = np.median(np.clip(np.diff([x[0] for x in rows]) / 3600.0, 1.0, 8.0)) if len(rows) > 1 else 8.0
                for ft, fr in rows:
                    ri = t2i.get(ft)
                    if ri is not None:
                        arr[ri] = fr * (8.0 / float(dt_h))
                        fevt[ri] = fr
                return ("fn", ci, arr, fevt, "bn_fapi")
        okx_p = OKX_MAP[sym]
        after_ms = ""; n = 0
        for _ in range(2):
            u = f"https://www.okx.com/api/v5/public/funding-rate-history?instId={okx_p}&limit=100"
            if after_ms:
                u += f"&after={after_ms}"
            js, _ = _http_get_json(u, timeout=8.0)
            rows = js.get("data", []) if isinstance(js, dict) else []
            if not rows:
                break
            min_ms = None
            for r in rows:
                ft_ms = int(r["fundingTime"])
                ri = t2i.get(int(round(ft_ms / 3_600_000.0)) * 3600)
                if ri is not None:
                    fr = float(r["fundingRate"])
                    arr[ri] = fr; fevt[ri] = fr; n += 1
                if min_ms is None or ft_ms < min_ms:
                    min_ms = ft_ms
            if min_ms is None or len(rows) < 90:
                break
            after_ms = str(min_ms)
        if n > 0:
            return ("fn", ci, arr, fevt, f"okx({n})")
        hl_c = HL_MAP[sym]
        st_ms = int(ts_grid[0]) * 1000 - 8 * 3_600_000
        d_hl, _ = _http_post_json("https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": hl_c, "startTime": st_ms}, timeout=10.0)
        if isinstance(d_hl, list):
            for r in d_hl:
                ft_s = (int(r["time"]) // 3_600_000) * 3600 + 3600
                ri = t2i.get(ft_s)
                if ri is not None:
                    fr = float(r["fundingRate"])
                    arr[ri] = fr * 8.0; fevt[ri] = fr; n += 1
        return ("fn", ci, arr, fevt, f"hl({n})" if n else "FAIL")

    der_lock = threading.Lock()

    def _der_get_json(url: str, timeout: float = 12.0, retries: int = 3):
        with der_lock:
            res = _http_get_json(url, timeout=timeout, retries=retries)
            time.sleep(0.18)
            return res

    def job_der_fund(cur: str, inst: str):
        arr = np.full(T, np.nan)
        st_ms = int(ts_grid[0]) * 1000 - 24 * 3_600_000
        en_ms = last_closed * 1000
        js, err = _der_get_json(f"https://www.deribit.com/api/v2/public/get_funding_rate_history?instrument_name={inst}&start_timestamp={st_ms}&end_timestamp={en_ms}", timeout=12.0, retries=3)
        rows = js.get("result", []) if isinstance(js, dict) else []
        n = 0
        for r in rows:
            ri = t2i.get((int(r["timestamp"]) // 3_600_000) * 3600 + 3600)
            if ri is not None:
                arr[ri] = float(r["interest_8h"]); n += 1
        return ("df", cur, arr, f"deribit({n})" if n else f"FAIL({err})")

    def job_der_dvol(cur: str):
        arr = np.full(T, np.nan)
        st_ms = int(ts_grid[0]) * 1000 - 24 * 3_600_000
        cur_end = last_closed * 1000
        chunk_ms = 720 * 3_600_000
        n = 0
        last_err = ""
        for _ in range(8):
            if cur_end <= st_ms:
                break
            cur_st = max(st_ms, cur_end - chunk_ms)
            url = (
                f"https://www.deribit.com/api/v2/public/get_volatility_index_data"
                f"?currency={cur}&resolution=3600&start_timestamp={cur_st}&end_timestamp={cur_end}"
            )
            js, err = _der_get_json(url, timeout=12.0, retries=3)
            if err:
                last_err = err
            res_obj = (js.get("result") or {}) if isinstance(js, dict) else {}
            rows = res_obj.get("data", []) if isinstance(res_obj, dict) else []
            if not rows:
                if err:
                    break
                cur_end = cur_st - 3_600_000
                continue
            min_ts_ms = None
            for r in rows:
                r_ms = int(r[0])
                if min_ts_ms is None or r_ms < min_ts_ms:
                    min_ts_ms = r_ms
                ri = t2i.get((r_ms // 3_600_000) * 3600 + 3600)
                if ri is not None and float(r[4]) > 0:
                    arr[ri] = float(r[4]); n += 1
            cont = res_obj.get("continuation")
            if cont is not None and int(cont) < cur_end:
                cur_end = int(cont)
            elif min_ts_ms is not None and min_ts_ms > st_ms and cur_st > st_ms:
                cur_end = min_ts_ms - 3_600_000
            else:
                break
        return ("dv", cur, arr, f"deribit({n})" if n else f"FAIL({last_err or 'empty'})")

    def job_der_opt(cur: str):
        js, err = _der_get_json(f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={cur}&kind=option", timeout=12.0, retries=3)
        rows = js.get("result", []) if isinstance(js, dict) else []
        by_exp: Dict[float, List[Tuple[float, float, bool]]] = {}
        for item in rows:
            try:
                nm = str(item.get("instrument_name", ""))
                parts = nm.split("-")
                if len(parts) != 4 or parts[0] != cur:
                    continue
                exp_s = parts[1].upper()
                day_i = int(exp_s[:-5]); mon_i = MON_MAP.get(exp_s[-5:-2]); yr_i = 2000 + int(exp_s[-2:])
                if not mon_i:
                    continue
                exp_ts = int(datetime(yr_i, mon_i, day_i, 8, 0, tzinfo=timezone.utc).timestamp())
                dte = (exp_ts - last_closed) / 86400.0
                if dte < 2.0 or dte > 60.0:
                    continue
                fwd = float(item.get("underlying_price") or 0.0)
                m_iv = float(item.get("mark_iv") or 0.0)
                if fwd <= 0.0 or m_iv <= 1.0 or m_iv > 400.0:
                    continue
                dl = _bs_forward_delta(fwd, float(parts[2]), m_iv / 100.0, dte / 365.25, parts[3] == "C")
                if math.isfinite(dl):
                    by_exp.setdefault(dte, []).append((dl, m_iv, parts[3] == "C"))
            except Exception:
                continue
        def _atm(opts):
            c_ = [x for x in opts if x[2] and 0.35 <= x[0] <= 0.65]
            p_ = [x for x in opts if (not x[2]) and -0.65 <= x[0] <= -0.35]
            vs = []
            if c_: vs.append(min(c_, key=lambda x: abs(x[0] - 0.50))[1])
            if p_: vs.append(min(p_, key=lambda x: abs(abs(x[0]) - 0.50))[1])
            return sum(vs) / len(vs) if vs else None
        rr25 = 0.0; term = 0.0; iv30 = None
        e30s = [d for d in by_exp if 18.0 <= d <= 45.0]
        if e30s:
            o30 = by_exp[min(e30s, key=lambda d: abs(d - 30.0))]
            iv30 = _atm(o30)
            c25 = [x for x in o30 if x[2] and 0.10 <= x[0] <= 0.40]
            p25 = [x for x in o30 if (not x[2]) and -0.40 <= x[0] <= -0.10]
            if c25 and p25:
                rr25 = max(-25.0, min(25.0, min(c25, key=lambda x: abs(x[0]-0.25))[1] - min(p25, key=lambda x: abs(abs(x[0])-0.25))[1]))
        e7s = [d for d in by_exp if 3.0 <= d <= 14.0]
        if iv30 is not None and e7s:
            iv7 = _atm(by_exp[min(e7s, key=lambda d: abs(d - 7.0))])
            if iv7 is not None:
                term = max(-30.0, min(30.0, iv30 - iv7))
        return ("op", cur, rr25, term, f"deribit({len(rows)})" if rows else f"FAIL({err})")

    def job_bfx(key: str, endpoint: str):
        arr = np.full(T, np.nan)
        lim = min(1000, T + 24)
        js, err = _http_get_json(f"https://api-pub.bitfinex.com/v2/stats1/{endpoint}/hist?limit={lim}", timeout=10.0)
        n = 0
        if isinstance(js, list):
            for row in js:
                try:
                    ts_c = (int(row[0]) // 3_600_000) * 3600 + 3600
                    ri = t2i.get(ts_c)
                    if ri is not None:
                        arr[ri] = float(row[1]); n += 1
                except Exception:
                    continue
        return ("bfx", key, arr, f"bitfinex({n})" if n else f"FAIL({err})")

    def job_stbl(label: str, url: str):
        day_cut = (last_closed // 86400) * 86400
        js, err = _http_get_json(url, timeout=14.0)
        mp: Dict[int, float] = {}
        if isinstance(js, list):
            for row in js:
                try:
                    dts = int(row["date"])
                    if dts >= day_cut:
                        continue
                    v = float(row.get("totalCirculatingUSD", {}).get("peggedUSD", 0.0) or 0.0)
                    if v > 0:
                        mp[dts] = v
                except Exception:
                    continue
        return ("stbl", label, mp, f"defillama({len(mp)})" if mp else f"FAIL({err})")

    futs = []
    with ThreadPoolExecutor(max_workers=14) as pool:
        for ci, sym in enumerate(COINS_6):
            futs.append(pool.submit(job_bn_spot, ci, sym))
            futs.append(pool.submit(job_mark, ci, sym))
            futs.append(pool.submit(job_fund, ci, sym))
        for ci, sym in enumerate(CB_COINS_5):
            futs.append(pool.submit(job_cb, ci, sym))
        for cur, inst in (("BTC", "BTC-PERPETUAL"), ("ETH", "ETH-PERPETUAL")):
            futs.append(pool.submit(job_der_fund, cur, inst))
            futs.append(pool.submit(job_der_dvol, cur))
            futs.append(pool.submit(job_der_opt, cur))
        for cur, pair in BFX_MAP.items():
            futs.append(pool.submit(job_bfx, f"bfx_{cur.lower()}_l", f"pos.size:1h:{pair}:long"))
            futs.append(pool.submit(job_bfx, f"bfx_{cur.lower()}_s", f"pos.size:1h:{pair}:short"))
        futs.append(pool.submit(job_bfx, "bfx_fusd_size", "credits.size:1h:fUSD"))
        futs.append(pool.submit(job_stbl, "stbl_all_usd", "https://stablecoins.llama.fi/stablecoincharts/all"))
        futs.append(pool.submit(job_stbl, "stbl_eth_usd", "https://stablecoins.llama.fi/stablecoincharts/Ethereum"))

        for fut in as_completed(futs):
            res = fut.result()
            kind = res[0]
            if kind == "sp":
                _, ci, imb, atrd, lqv, cl, st = res
                vals[:, COL_IDX[f"sp_imb_{ci}"]] = _ffill_pos(imb, 0.0)
                vals[:, COL_IDX[f"sp_avgtrd_{ci}"]] = _ffill_pos(atrd, 0.0)
                vals[:, COL_IDX[f"sp_lqv_{ci}"]] = _ffill_pos(lqv, 0.0)
                vals[:, COL_IDX[f"sp_close_{ci}"]] = _ffill_pos(cl, 0.0)
                srcs[f"sp_{COINS_6[ci][:3]}"] = st
            elif kind == "cb":
                _, ci, arr, st = res
                vals[:, COL_IDX[f"cb_close_{ci}"]] = _ffill_pos(arr, 0.0)
                srcs[f"cb_{COINS_6[ci][:3]}"] = st
            elif kind == "mk":
                _, ci, arr, st = res
                vals[:, COL_IDX[f"mk_close_{ci}"]] = _ffill_pos(arr, 0.0)
                srcs[f"mk_{COINS_6[ci][:3]}"] = st
            elif kind == "fn":
                _, ci, arr, fevt, st = res
                vals[:, COL_IDX[f"f8h_{ci}"]] = _ffill_pos(arr, 0.0)
                vals[:, COL_IDX[f"fevt_{ci}"]] = np.nan_to_num(fevt, nan=0.0)
                srcs[f"fn_{COINS_6[ci][:3]}"] = st
            elif kind == "df":
                _, cur, arr, st = res
                vals[:, COL_IDX[f"der_f8h_{cur.lower()}"]] = _ffill_pos(arr, 0.0)
                srcs[f"der_fn_{cur}"] = st
            elif kind == "dv":
                _, cur, arr, st = res
                vals[:, COL_IDX[f"dvol_{cur.lower()}"]] = _ffill_pos(arr, 0.0)
                srcs[f"dvol_{cur}"] = st
            elif kind == "op":
                _, cur, rr, tm, st = res
                vals[:, COL_IDX[f"rr25_{cur.lower()}"]] = rr
                vals[:, COL_IDX[f"term_{cur.lower()}"]] = tm
                srcs[f"opt_{cur}"] = st
            elif kind == "bfx":
                _, key, arr, st = res
                vals[:, COL_IDX[key]] = _ffill_pos(arr, 0.0)
                srcs[key] = st
            elif kind == "stbl":
                _, key, mp, st = res
                if mp:
                    ds = np.array(sorted(mp.keys()), dtype=np.int64)
                    vs = np.array([mp[d] for d in ds], dtype=np.float64)
                    pos = np.searchsorted(ds + 86400, ts_grid, side="right") - 1
                    vals[:, COL_IDX[key]] = np.where(pos >= 0, vs[np.clip(pos, 0, len(vs) - 1)], vs[0])
                srcs[key] = st

    save_pit_vault_bin(out_path, ts_grid, vals)
    chk = verify_pit_vault_bin(out_path, now_utc=now_u, max_age_sec=5400)
    elapsed = time.perf_counter() - t0
    return chk, srcs, elapsed


def update_rolling_pit_vault_us_safe(
    vault_path: Path,
    target_rows: int = 3600,
    fetch_hours: int = 72,
    now_utc: Optional[int] = None,
) -> Tuple[Dict[str, object], Dict[str, str], float]:
    """Incrementally fetches newest fetch_hours (US-IP-safe), merges into rolling target_rows binary vault."""
    t0 = time.perf_counter()
    now_u = int(now_utc if now_utc is not None else time.time())
    last_closed = (now_u // 3600) * 3600
    tmp_fetch = vault_path.with_name(f".{vault_path.stem}_inc_tmp.bin")
    chk_inc, srcs, _ = fetch_live_pit_vault_us_safe(tmp_fetch, lookback_hours=fetch_hours, now_utc=now_u)
    ts_new, va_new, _ = load_pit_vault_bin(tmp_fetch)
    if tmp_fetch.exists():
        tmp_fetch.unlink()

    ts_grid = np.arange(last_closed - (target_rows - 1) * 3600, last_closed + 1, 3600, dtype=np.int64)
    t2i = {int(t): i for i, t in enumerate(ts_grid)}
    va_out = np.zeros((target_rows, len(PIT_COLS)), dtype=np.float64)
    filled = np.zeros(target_rows, dtype=bool)

    if vault_path.exists():
        try:
            ts_old, va_old, _ = load_pit_vault_bin(vault_path)
            for k in range(len(ts_old)):
                ri = t2i.get(int(ts_old[k]))
                if ri is not None:
                    va_out[ri] = va_old[k]
                    filled[ri] = True
        except Exception:
            pass

    pos_cols = [
        j for nm, j in COL_IDX.items()
        if nm.startswith(("sp_close_", "cb_close_", "mk_close_", "dvol_", "stbl_", "bfx_"))
    ]
    for k in range(len(ts_new)):
        ri = t2i.get(int(ts_new[k]))
        if ri is not None:
            if filled[ri]:
                merged_row = va_new[k].copy()
                for jc in pos_cols:
                    if merged_row[jc] <= 0.0 and va_out[ri, jc] > 0.0:
                        merged_row[jc] = va_out[ri, jc]
                va_out[ri] = merged_row
            else:
                va_out[ri] = va_new[k]
            filled[ri] = True

    # Forward-fill any missing interior/trailing gaps causally
    first_valid = np.where(filled)[0]
    if len(first_valid) > 0:
        fv = int(first_valid[0])
        for i in range(fv):
            va_out[i] = va_out[fv]
        for i in range(fv + 1, target_rows):
            if not filled[i]:
                va_out[i] = va_out[i - 1]
            else:
                for jc in pos_cols:
                    if va_out[i, jc] <= 0.0 and va_out[i - 1, jc] > 0.0:
                        va_out[i, jc] = va_out[i - 1, jc]

    save_pit_vault_bin(vault_path, ts_grid, va_out)
    chk = verify_pit_vault_bin(vault_path, now_utc=now_u, max_age_sec=5400)
    elapsed = time.perf_counter() - t0
    return chk, srcs, elapsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-hist", action="store_true")
    ap.add_argument("--test-live-us", action="store_true")
    args = ap.parse_args()

    if args.build_hist:
        p, chk = build_historical_pit_vault()
        print(f"[HIST PITVAULT] {p} | bytes={chk['bytes']:,} | rows={chk['n_rows']} cols={chk['n_cols']} | ok={chk['ok']} | {chk}")
        assert chk["ok"], f"HIST PitVault failed audit: {chk}"
        ts_h, va_h, _ = load_pit_vault_bin(p)
        print("  Historical non-zero % (pre-blind 2021-2025):")
        m = (ts_h >= 1609459200) & (ts_h <= 1761868800)
        for nm in ("sp_imb_0", "sp_avgtrd_0", "sp_close_0", "cb_close_0", "mk_close_0", "f8h_0", "der_f8h_btc", "dvol_btc", "rr25_btc", "term_btc", "stbl_all_usd", "bfx_btc_l", "bfx_sol_l", "bfx_fusd_size"):
            sub = va_h[m, COL_IDX[nm]]
            print(f"    {nm:16s}: nz={(np.abs(sub)>1e-12).mean()*100:5.1f}% | p50={np.median(sub):14.4f} | p05={np.percentile(sub,5):14.4f} | p95={np.percentile(sub,95):14.4f}")

    if args.test_live_us:
        os.environ["CRYPTO_FORCE_US_FALLBACK"] = "1"
        live_p = NATIVE_DIR / "crypto_ftmo_pit_vault_live_probe.bin"
        chk, srcs, elapsed = fetch_live_pit_vault_us_safe(live_p, lookback_hours=336)
        print(f"\n[LIVE US-IP PITVAULT] {live_p} | elapsed={elapsed:.2f}s | bytes={chk['bytes']:,} | ok={chk['ok']}")
        print(f"  Gates: chk={chk['g1_chk']} cols={chk['g2_cols']} ts={chk['g3_ts']} fin={chk['g4_finite']} san={chk['g5_sanity']}")
        fails = {k: v for k, v in srcs.items() if "FAIL" in v}
        print(f"  Sources ({len(srcs)} total, {len(fails)} fails):")
        for k in sorted(srcs.keys()):
            print(f"    {k:16s}: {srcs[k]}")
        # Distribution sanity vs hist tail (last 336h of hist)
        hist_p = NATIVE_DIR / "crypto_ftmo_pit_vault_hist.bin"
        if hist_p.exists():
            _, vh, _ = load_pit_vault_bin(hist_p)
            _, vl, _ = load_pit_vault_bin(live_p)
            print("\n  [UNIT PARITY CHECK — Hist last 336h vs Live US-IP 336h]:")
            for nm in ("sp_imb_0","sp_avgtrd_0","sp_lqv_0","sp_close_0","cb_close_0","mk_close_0","f8h_0","der_f8h_btc","dvol_btc","rr25_btc","term_btc","stbl_all_usd","bfx_btc_l","bfx_btc_s","bfx_eth_l","bfx_sol_l","bfx_fusd_size"):
                j = COL_IDX[nm]
                hm, hs = float(np.median(vh[-336:, j])), float(np.std(vh[-336:, j]))
                lm, ls = float(np.median(vl[:, j])), float(np.std(vl[:, j]))
                print(f"    {nm:16s}: hist_med={hm:14.4f} (sd={hs:12.4f}) | live_med={lm:14.4f} (sd={ls:12.4f})")
        assert chk["ok"] and not fails, f"LIVE PitVault check failed: ok={chk['ok']} fails={fails}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
