# What Explains the 2022→2026 Vote Swing in Taiwan's Local Elections?

A village-level data science project: election results for every village in Taiwan
(about 7,700) merged with income, age, sex, education and population data, to find which
local characteristics are associated with the 2022→2026 swing between the DPP and the KMT
in mayor and magistrate elections.

## How to run

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` rebuilds the clean tables from the raw downloads, then executes the notebook.
You can also open `Taiwan_2026_swing_analysis.ipynb` in Jupyter and run it cell by cell
(the tables in `data/` are already built). A full run takes a few minutes on a laptop.

## Folder layout

| Folder / file | Contents |
|---|---|
| `raw/` | Original downloads (untouched) |
| `scripts/01_build_tables.py` | Election results → tidy tables, party vote shares, turnout |
| `scripts/02_income.py` | Village income, matched to election villages |
| `scripts/03_population.py` | Village age/sex and district education, matched by official village code |
| `scripts/04_master_table.py` | Merge everything; compute the 2022→2026 swing |
| `data/` | Clean tables (`swing_village.csv` is the main analysis table) |
| `geo/` | Village boundaries (taiwan-atlas, 2021) for maps and population density |
| `Taiwan_2026_swing_analysis.ipynb` | Analysis: trends, maps, regression, clustering, prediction, SHAP, Taipei case study |
| `analysis.py` | Same analysis as a plain Python script |
| `figures/` | All charts (PNG) |
| `results/` | All result tables (CSV) |

## Data sources

| Data | Source | Level | Period |
|---|---|---|---|
| Votes, turnout, candidates | Central Election Commission, db.cec.gov.tw | village | 2014, 2018, 2022, 2026 |
| Household income | Ministry of Finance, Fiscal Information Agency (綜稅綜合所得總額各縣市鄉鎮村里統計分析表) | village | 2022, 2023 |
| Population by age and sex | Ministry of the Interior, SEGIS (行政區五歲年齡組性別人口統計_村里) | village | Dec 2022, Jun 2026 |
| Education (age 15+) | Ministry of the Interior, SEGIS (行政區15歲以上人口教育程度統計) | district | 2022, 2025 |
| Village boundaries | taiwan-atlas 2021.9.20 (npm, MIT licence) | village | 2021 |

Collected 10 December 2026. The 2026 results were collected shortly after the election;
the Hualien and Yunlin races were subject to recount requests at that time.

## Main design choices

* **Outcome:** margin swing = (DPP share − KMT share in 2026) − (same in 2022), in percentage points.
* **Clean-comparison sample:** 13 counties where both parties ran in both years and no third
  candidate won more than 15%. Taipei, Miaoli and Penghu (strong independents) are case studies;
  Chiayi City, Chiayi County, Hsinchu City, Hualien, Kinmen and Lienchiang are excluded because
  one of the two parties did not field a candidate.
* **Within-county comparison:** county fixed effects, because each race had different candidates.
* **Limitations:** area-level data cannot show how individuals voted (ecological fallacy);
  results are associations, not causes; education is only available by district.
