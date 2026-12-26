"""Step 3: Population (age, sex) by village and education by district,
from the Interior Ministry's SEGIS platform, matched to election villages.

Input : raw/segis_population_2022_2026.json  (4 zipped tables)
        data/village_party.csv
Output: data/population_village.csv   one row per village x election year
Snapshots: Dec 2022 (111Y12M) for the 2022 election, Jun 2026 (115Y06M) for 2026.
Education is only published at district level: 2022 (111Y) and 2025 (114Y, latest).
"""
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
bundle = json.loads((root / "raw/segis_population_2022_2026.json").read_text())


def read_table(name):
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(bundle["files"][name])))
    csv = next(n for n in z.namelist() if n.endswith(".csv"))
    # second line holds Chinese column labels -> skip it
    return pd.read_csv(z.open(csv), skiprows=[1], dtype={"COUNTY_ID": str, "TOWN_ID": str, "V_ID": str})


def norm(s):
    return s.astype(str).str.strip().str.replace("台", "臺", regex=False)


# ---------------------------------------------------------------- age / sex
bands = ["A0A4", "A5A9", "A10A14", "A15A19", "A20A24", "A25A29", "A30A34",
         "A35A39", "A40A44", "A45A49", "A50A54", "A55A59", "A60A64", "A65A69",
         "A70A74", "A75A79", "A80A84", "A85A89", "A90A94", "A95A99", "A100UP_5"]


def age_features(df):
    tot = lambda cols, sfx="_CNT": df[[c + sfx for c in cols]].sum(axis=1)
    f = pd.DataFrame({"county": df.COUNTY, "district": df.TOWN, "village": df.VILLAGE,
                      "segis_vid": df.V_ID})
    f["pop_total"] = tot(bands)
    f["pop_male"] = tot(bands, "_M_CNT")
    adults = bands[4:]                                    # 20+ = voting age
    f["pop_20plus"] = tot(adults)
    f["pct_20_39"] = tot(bands[4:8]) / f.pop_20plus       # share of adult population
    f["pct_40_64"] = tot(bands[8:13]) / f.pop_20plus
    f["pct_65plus"] = tot(bands[13:]) / f.pop_20plus
    f["pct_under20"] = tot(bands[:4]) / f.pop_total       # children/teens: young families
    f["sex_ratio"] = f.pop_male / (f.pop_total - f.pop_male) * 100   # men per 100 women
    # median age of adults, interpolated within 5-year bands
    mids = [20 + 5 * i for i in range(len(adults))]
    cnt = df[[b + "_CNT" for b in adults]].to_numpy()
    med = []
    for row, total in zip(cnt, cnt.sum(axis=1)):
        half, acc = total / 2, 0
        for lo, c in zip(mids, row):
            if acc + c >= half and c > 0:
                med.append(lo + 5 * (half - acc) / c)
                break
            acc += c
        else:
            med.append(float("nan"))
    f["median_age_adults"] = med
    f["key"] = norm(f.county) + norm(f.district) + norm(f.village)
    return f


age = {2022: age_features(read_table("age_village_111Y12M.zip")),
       2026: age_features(read_table("age_village_115Y06M.zip"))}

# ---------------------------------------------------------------- education
def edu_features(df):
    univ = df.E1314_CNT + df.E1112_CNT + df.E2122_CNT          # PhD + master + bachelor
    total = df[["E1314_CNT", "E1112_CNT", "E2122_CNT", "E3_4_5_CNT", "E6_7_CNT",
                "E8_9_CNT", "E1_2_CNT", "E03_CNT", "E04_CNT"]].sum(axis=1)
    low = df.E8_9_CNT + df.E1_2_CNT + df.E03_CNT + df.E04_CNT   # junior high or less
    return pd.DataFrame({"dkey": norm(df.COUNTY) + norm(df.TOWN),
                         "pct_university": univ / total,
                         "pct_postgrad": (df.E1314_CNT + df.E1112_CNT) / total,
                         "pct_junior_or_less": low / total})


edu = {2022: edu_features(read_table("edu_district_111Y.zip")),
       2026: edu_features(read_table("edu_district_114Y.zip"))}

# ---------------------------------------------------------------- match
w = pd.read_csv(root / "data/village_party.csv", dtype={"village_code": str})
w = w[w.year.isin([2022, 2026])]
w["key"] = norm(w.county) + norm(w.district) + norm(w.village)
w["dkey"] = norm(w.county) + norm(w.district)

out = []
for y in (2022, 2026):
    e = w[w.year == y][["year", "village_code", "key", "dkey"]]
    a = age[y].drop(columns=["county", "district", "village", "key"])
    # SEGIS village ID "65000010-001" == CEC code "650000100001"
    # (verified: 100% agreement on all name-matched villages)
    a["village_code"] = a.segis_vid.str[:8] + "0" + a.segis_vid.str[-3:]
    m = e.merge(a, on="village_code", how="left")
    m = m.merge(edu[y], on="dkey", how="left")
    print(f"{y}: age matched {m.pop_total.notna().sum()}/{len(m)} villages, "
          f"education matched {m.pct_university.notna().sum()}/{len(m)}")
    out.append(m)

pop = pd.concat(out, ignore_index=True)

# population growth 2022 -> 2026 for villages present in both snapshots
g = age[2022][["segis_vid", "pop_total"]].merge(age[2026][["segis_vid", "pop_total"]],
                                                on="segis_vid", suffixes=("_22", "_26"))
g["pop_growth"] = g.pop_total_26 / g.pop_total_22 - 1
pop = pop.merge(g[["segis_vid", "pop_growth"]], on="segis_vid", how="left")
pop.loc[pop.year == 2022, "pop_growth"] = float("nan")   # only defined for 2026

pop.drop(columns=["dkey"]).to_csv(root / "data/population_village.csv", index=False)
print(pop[pop.pop_total.isna()].key.head(10).tolist())
