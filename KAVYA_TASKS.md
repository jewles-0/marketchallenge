# Kavya — Person 2: data cleaning and exploration

Your job: give Kaitlyn (regression) and Eva + Jewles (XGBoost) one clean, trusted feature table,
plus a short note on what the data shows. They both build on `features.csv`, so their results can be compared.

Branch `kavya` is up to date with `main` (2026-12-11). Pull before you start:

```bash
git checkout kavya
git pull
```

## Already done

| Item | Status | Where |
|---|---|---|
| Feature table, splits, leakage test | Your PR #1, merged into `main` | `build_features.py`, `features.csv`, `test_build_features.py`, `FEATURES.md` |
| Holiday windows (±3 days, 7 holidays), `days_to_nearest_holiday`, `after_holiday` | Added from review | same files |
| Growth features `yoy_ratio_28`, `lag_364_x_yoy` | Added from review | same files |
| Mac + Windows commands, COVID/2022 caveat | Added from review | `FEATURES.md` |
| Missing dates / duplicate dates in the snapshot | Checked: **0 missing, 0 duplicates**, 2019-01-01 → 2026-12-10 | `data/tsa_daily_2026-12-11.csv` |

Please read the new columns in `FEATURES.md` and tell the team if any look wrong to you.

## Still to do

- [ ] **Spikes and dips.** List the 10 biggest single-day jumps or drops since 2023, comparing each day with `lag_7`. For each, write the likely cause: holiday, storm, outage or scrape error. Don't delete any rows. Just record them in a short table in `EDA.md`.
- [ ] **Chart 1: average count by weekday** (Mon–Sun, 2023 onward). This shows how big the weekday pattern is.
- [ ] **Chart 2: `yoy_ratio_28` over time.** This shows whether travel growth is rising, flat or falling going into December 2026.
- [ ] **Chart 3: holiday weeks vs. normal weeks.** Show the daily counts around Thanksgiving and Christmas for 2023, 2024 and 2025, lined up by days from the holiday.
- [ ] **Write `EDA.md`** with the 3 charts (save as PNGs in `figures/`) and 3–5 bullet findings. Example: "Christmas Day is about 45% below a normal Thursday."
- [ ] **Message Kaitlyn, Eva and Jewles** when it's on your branch. Your findings tell them which features to try first.

Suggested script: `explore_data.py`, reading `features.csv` and saving the 3 PNGs. `matplotlib` is not in
`requirements.txt` yet, so add it if you use it.

## Rules (from the team plan)

- Use only the frozen snapshot `data/tsa_daily_2026-12-11.csv` until the team agrees to refresh it.
- Dates are `YYYY-MM-DD`, and weeks are labeled by their Sunday (`week_ending_sunday`).
- Splits: train 2023-01-02 → 2024-12-29, validation → 2025-12-28, test → 2026-12-06, live after that.
  Don't use test rows to decide anything.
- If you change `build_features.py`, rerun the checks before pushing:

```bash
.venv/bin/python build_features.py
.venv/bin/python -m pytest -q
```

## Useful context

- The model-vs-Kalshi backtest (`market_backtest.py`, README "Model vs. Kalshi backtest") shows the market currently
  beats our baseline model. Better features, especially around holidays, are one of the main ways to close that gap,
  so your holiday chart matters.
