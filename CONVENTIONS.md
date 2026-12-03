# NiftyLens conventions

Rules we both follow so our code fits together. Change them only through a pull request the other person approves.

## 1. Folders

- All downloaded data lives under `data/`, which Git ignores. Nothing in `data/` is ever committed.
- Snapshots: `data/snapshots/<source>/<YYYY-MM-DD>/`, dated by download day, e.g. `data/snapshots/angelone/2026-12-03/RELIANCE.parquet`. Snapshots are Parquet and are never edited; a new download goes in a new dated folder.
- RSS is the one exception: the collector appends to one CSV per day. An RSS day file is appended only during that day and is final after midnight IST. The collector updates its manifest row after each append.
- Files computed from snapshots (adjusted prices, daily sentiment) go in `data/processed/`, never in `data/snapshots/`.
- Source ids, used for folder names and the `source` column: `angelone`, `nse_bhavcopy`, `nse_corp_actions`, `niftyindices`, `rbi`, `toi`, `sentfin`, `infinews`, `rss`. Add new ones here first.
- Hand-made files we both need (the Nifty 50 membership list, costs, dates) go in `configs/` and are committed.
- We share `data/snapshots/` through a Google Drive folder shared only with each other, copying files in and out. Each of us rebuilds `data/processed/` from the snapshots. `data/` stays a real folder, never a symlink to Drive (Git would commit the symlink), and the Drive URL never goes in this repo.

## 2. Manifest

Each snapshot folder has a `manifest.csv` with one row per file:

`file, source, url_or_api, download_date, rows, start_date, end_date, sha256, notes`

`start_date` and `end_date` stay blank for undated data. `sha256` is the file's checksum, so we can check that our copies match.

## 3. Data inside files

- Column names are lowercase with underscores: `close`, `ex_date`, `headline`.
- Dates: a `date` column of type `datetime64` at midnight with no timezone, meaning the Indian (IST) calendar date. Convert timestamped sources such as RSS to IST before taking the date. Never store dates as strings.
- Missing values are NA, never empty strings or 0.
- Stocks: a `symbol` column with the company's latest NSE symbol (its last one if it no longer trades). `configs/nifty50_membership.csv` maps older symbols to it.
- Prices: `date, symbol, open, high, low, close, volume`. Snapshots keep prices exactly as downloaded; adjusted prices go in `data/processed/` with the same columns.
- Prices come from nse_bhavcopy (via jugaad-data). Angel One needs a static IP for new API keys, so angelone is added later if a data-only key becomes available.
- News: `date, headline, source, category`, where `source` is a source id. A `publisher` column can name the outlet.
- Required columns come first; extra columns such as `url` may follow.
- Rows are sorted by `date` (then `symbol`, if present), with a plain 0 to n-1 index.

## 4. Interfaces

- Each data source is a class with a `load` method that returns a DataFrame with the columns above: `load(start, end)` for news, and `load(start, end, *, symbols)` for prices, where `symbols` is a required list of NSE symbols passed by name, e.g. `load(start, end, symbols=["RELIANCE", "TCS"])`.
- `start` and `end` are `datetime.date` values, and both days are included.
- Loaders read snapshots only. Downloaders are the only code that calls live websites or APIs, and each one writes a snapshot and its manifest.

## 5. Code and Git

- Settings (dates, costs, stock lists, model choices) live in TOML files in `configs/`, read with Python's built-in `tomllib`. Nothing is hard-coded.
- One branch per task: `p1/<task>`, `p2/<task>`, or `shared/<task>` for work we do together.
- Each pull request is small, adds or updates a test when it changes code, and is merged only after the other person reviews it and CI is green.
- Secrets live only in `.env`, which Git ignores. `.env.example` lists the variable names with empty values and is committed.
- Before every commit, read `git status`. Never use `git add -f`.
