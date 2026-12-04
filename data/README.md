# Data

Nothing in `data/` is committed except this file, the folder markers and `data/manifests/*.json`
(small checksum files that pin the exact raw files we used).

| Folder | Contents |
|---|---|
| `raw/` | Files exactly as downloaded. Never edited in place. |
| `manifests/` | `m5.json`, `electricity.json`: size + SHA-256 of each raw file. **Commit these.** |
| `interim/` | Long-format, typed Parquet before validation (Phase 2). |
| `processed/` | Validated, model-ready Parquet (Phase 2). |

## Datasets

### M5 Forecasting (Walmart), primary

- **What:** daily unit sales of 3,049 products in 10 Walmart stores in CA, TX and WI. That gives 30,490
  bottom-level store-item series, and 42,840 series once aggregated over the competition's 12 levels.
  Source: <https://www.kaggle.com/competitions/m5-forecasting-accuracy>
- **Files we use** (in `raw/m5/`):
  - `sales_train_evaluation.csv`: wide format, one row per series, columns `d_1 ... d_1941`
    plus `id, item_id, dept_id, cat_id, store_id, state_id`.
  - `calendar.csv`: maps `d_#` to dates; events, holidays and SNAP flags per state.
  - `sell_prices.csv`: weekly price per store and item (`wm_yr_wk`); no row before an item is on sale.
- **Exact row counts, date range and zero-share:** read `reports/data_card_m5.md` after `make data-card`.
  Those numbers are computed from your files and are the ones to quote.
- **License: not yet verified.** I could not read the official Kaggle competition rules page. A Zenodo
  mirror of the dataset (<https://doi.org/10.5281/zenodo.12636070>) lists CC BY 4.0, but it is a
  third-party re-upload. Before publishing results, read the rules you accept on the Kaggle page and
  record the terms here. Do not commit the raw data either way.

### UCI ElectricityLoadDiagrams20112014, debug dataset

- **What:** electricity consumption (kW) of 370 clients, sampled every 15 minutes.
  Source: <https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014>
  (DOI 10.24432/C58C86). The zip is about 250 MB; the extracted text file is about 680 MB.
- **File:** `raw/electricity/LD2011_2014.txt` (semicolon-separated, decimal comma).
- **License:** CC BY 4.0, so credit the source if you publish results.
- **Use:** a fast end-to-end check of the pipeline. In Phase 2 we aggregate it to daily so the
  28-day horizon and 7-day season match M5.
- **If the download keeps failing:** the UCI server sometimes drops long downloads and cannot
  resume them. Download the zip in a browser instead, then
  `unzip -j <path-to-zip> LD2011_2014.txt -d data/raw/electricity/` and run `make data`. It
  finds the file, skips the download and records the checksum.

## Setup on Windows with WSL2 (do all of this *inside* the WSL terminal)

`~` inside WSL is the Linux home folder, **not** `C:\Users\...`. Put the Kaggle token there.

1. **Kaggle account.** Sign up or log in at <https://www.kaggle.com>.
2. **Accept the competition rules.** Open
   <https://www.kaggle.com/competitions/m5-forecasting-accuracy> and click *Join Competition* /
   *I Understand and Accept*. The download fails until you do this.
3. **Create an API token.** Open <https://www.kaggle.com/settings>, find the *API* section and create a
   token. Kaggle supports several ways to authenticate; the simplest are:
   - **Token string** (new style): copy it, then in WSL
     ```bash
     mkdir -p ~/.kaggle
     read -rs -p "Paste token: " T && printf '%s' "$T" > ~/.kaggle/access_token && echo
     chmod 600 ~/.kaggle/access_token
     ```
     (or `export KAGGLE_API_TOKEN=...` for one session).
   - **Legacy `kaggle.json`:** use *Create Legacy API Key* on the same page and save the file to
     `~/.kaggle/kaggle.json`, then `chmod 600 ~/.kaggle/kaggle.json`.
4. **Never commit the token.** It is not inside the repo, and `.gitignore` also blocks
   `kaggle.json` and `access_token`.
5. **Download and checksum:**
   ```bash
   make data                      # both datasets (M5 files are ~50 MB zipped, electricity ~250 MB)
   make data DATASET=m5           # or one at a time
   make data-card                 # writes reports/data_card_*.md and .json
   git add data/manifests reports/data_card_*.md reports/data_card_*.json && git commit
   ```
6. **If the Kaggle CLI route fails**, download the files by hand from the competition's *Data* tab,
   unzip them into `data/raw/m5/`, and run `make data DATASET=m5`. It will see the files, skip the
   download and write the manifest.

## Checksums: how they work

The first successful `make data` writes `data/manifests/<dataset>.json` (trust on first use). Every
later run, and `make data-verify`, compares the files against that manifest and stops if anything
differs. Commit the manifests: a fresh clone can then confirm it is using the same raw data.
