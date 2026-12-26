"""Step 4: Merge election results, income and population into one analysis table.

Output: data/master_village.csv  one row per village x election year (2022, 2026)
        data/swing_village.csv   one row per village: 2022 -> 2026 change
                                 + the 2026 demographic profile (the analysis table)
"""
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
dt = {"village_code": str, "citycode": str, "district_code": str}

elec = pd.read_csv(root / "data/village_party.csv", dtype=dt)
elec = elec[elec.year.isin([2022, 2026])]
inc = pd.read_csv(root / "data/income_village.csv", dtype=dt).drop(columns=["key"])
pop = pd.read_csv(root / "data/population_village.csv", dtype=dt).drop(columns=["key"])

master = (elec.merge(inc, on=["year", "village_code"], how="left")
              .merge(pop, on=["year", "village_code"], how="left"))
master["city_type"] = master.race.map({"C1": "special municipality", "C2": "county/city"})
master.to_csv(root / "data/master_village.csv", index=False)

# ---------------------------------------------------------------- swing table
keep = ["village_code", "KMT_share", "DPP_share", "Other_share", "TPP_share",
        "turnout", "eligible"]
a = master[master.year == 2022][keep]
b = master[master.year == 2026]
sw = b.merge(a, on="village_code", suffixes=("", "_2022"))
sw["dpp_swing"] = sw.DPP_share - sw.DPP_share_2022          # in share points (0-1)
sw["kmt_swing"] = sw.KMT_share - sw.KMT_share_2022
sw["turnout_change"] = sw.turnout - sw.turnout_2022
sw["margin_2026"] = sw.DPP_share - sw.KMT_share              # >0 = DPP ahead
sw["margin_2022"] = sw.DPP_share_2022 - sw.KMT_share_2022
sw["margin_swing"] = sw.margin_2026 - sw.margin_2022
# Races where one of the two parties had no candidate in either year make the
# swing meaningless -> flag them.
sw["both_parties_ran"] = (sw.DPP_share_2022 > 0) & (sw.KMT_share_2022 > 0) & \
                         (sw.DPP_share > 0) & (sw.KMT_share > 0)
sw["chiayi_city_flag"] = sw.county == "嘉義市"   # 2022 vote held separately, low turnout
sw.to_csv(root / "data/swing_village.csv", index=False)

print("master:", master.shape, "| swing:", sw.shape)
print("villages where both KMT and DPP ran in 2022 and 2026:", int(sw.both_parties_ran.sum()))
print("counties with a missing party in at least one year:",
      sorted(sw.loc[~sw.both_parties_ran, "county"].unique()))
feat = ["income_median", "pct_20_39", "pct_65plus", "median_age_adults",
        "pct_university", "pop_growth", "sex_ratio"]
print("missing values in features:\n", sw[feat].isna().sum().to_string())
