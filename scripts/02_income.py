"""Step 2: Clean village income data (Fiscal Information Agency) and match it
to the election villages.

Input : raw/fia_village_income_2021_2023.json.gz
        data/village_party.csv
Output: data/income_village.csv   one row per village x income year
Income year -> election: 2022 income (ROC 111) for the 2022 election,
                         2023 income (ROC 112, latest published) for 2026.
Amounts are in thousand NTD per tax-filing unit (household).
"""
import gzip
import io
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
d = json.loads(gzip.decompress((root / "raw/fia_village_income_2021_2023.json.gz").read_bytes()))

cols = {"縣市別": "area", "村里": "village", "納稅單位(戶)": "tax_units",
        "綜合所得總額": "income_total", "平均數": "income_mean",
        "中位數": "income_median", "第一分位數": "income_q1",
        "第三分位數": "income_q3", "標準差": "income_sd", "變異係數": "income_cv"}

frames = []
for roc, text in d["files"].items():
    df = pd.read_csv(io.StringIO(text.lstrip("﻿")))
    df.columns = [c.lstrip("﻿") for c in df.columns]
    df = df.rename(columns=cols)
    df = df[~df.village.isin(["合計", "其他"])]          # drop subtotals / unassigned
    df["income_year"] = int(roc) + 1911
    frames.append(df)
inc = pd.concat(frames, ignore_index=True)


def norm(s):
    return s.astype(str).str.strip().str.replace("台", "臺", regex=False)


inc["key"] = norm(inc.area) + norm(inc.village)

# election villages: county + district + village
w = pd.read_csv(root / "data/village_party.csv", dtype={"village_code": str})
w = w[w.year.isin([2022, 2026])]
w["key"] = norm(w.county) + norm(w.district) + norm(w.village)

year_map = {2022: 2022, 2026: 2023}
out = []
for ey, iy in year_map.items():
    e = w[w.year == ey][["year", "village_code", "key"]]
    iy_df = inc[inc.income_year == iy]
    m = e.merge(iy_df, on="key", how="left")
    # Fallback: rare characters are written differently by the two agencies
    # (e.g. 塩/鹽, private-use glyphs). Within the same district, accept a
    # village whose name differs by at most one character and is unused.
    used = set(m.key.dropna()[m.tax_units.notna()])
    for i in m.index[m.tax_units.isna()]:
        k = m.at[i, "key"]
        cands = [c for c in iy_df.key if c not in used and len(c) == len(k)
                 and c[:-3] == k[:-3] and sum(a != b for a, b in zip(c, k)) == 1]
        if len(cands) == 1:
            row = iy_df[iy_df.key == cands[0]].iloc[0]
            for col in iy_df.columns:
                if col != "key":
                    m.at[i, col] = row[col]
            used.add(cands[0])
    out.append(m)
    print(f"election {ey} <- income {iy}: matched {m.tax_units.notna().sum()} / {len(e)} villages")
res = pd.concat(out).drop(columns=["area", "village"])
res.to_csv(root / "data/income_village.csv", index=False)

unmatched = res[res.tax_units.isna()]
print("unmatched examples:", unmatched.key.head(12).tolist())
