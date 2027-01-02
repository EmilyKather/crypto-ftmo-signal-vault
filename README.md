# crypto-ftmo-signal-vault

Automated 1H Cloud Signal & USD Red-News Feeder for `FTMO_Crypto_Engine` (`v32.54+`).

- **Public/Private Data Outputs (Updated Hourly via GitHub Actions):**
  - `crypto_ftmo_signals.csv` — 26-column closed-H1 feed (`ts_utc,w0..w5,exo,vol,ssz,sbf,pmul,crho,a0..a5,t0..t5,blk`), 14-day sliding window (`336` rows, `<100 KB`).
  - `crypto_ftmo_red_news_utc.csv` — Sorted UTC Unix timestamps for USD High-Impact economic events (refreshed 2x/day at `00:00` & `12:00 UTC`).
  - `crypto_ftmo_last_update.txt` — Latest telemetry & 5-Gate Audit status.
- **Security:** Zero MT5 `.mq5`/`.ex5` EA code, zero backtest IP, zero hardcoded secrets in this repository.
- **1-Graham Integrity:** Strictly uses closed H1 bars (`ts_utc <= floor(now_utc / 3600) * 3600`). Defaults `w0..w5` to `0.000000` (`SAFE_HOLD`) until verified live FTMO 6C inference is plugged in via `compute_ftmo_6c_alpha_weights()`.
