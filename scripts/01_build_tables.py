"""Step 1: Unpack the CEC village-level export and build tidy tables.

Input : raw/cec_village_results_2014_2026.json.gz  (collected from db.cec.gov.tw)
        raw/cec_chiayi_city_2022.json            (optional extra exports)
Output: data/candidates.csv      one row per candidate per race
        data/votes_long.csv      one row per village x candidate x year
        data/turnout.csv         one row per village x year
        data/village_party.csv   one row per village x year with party vote shares
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

raw_path = Path(sys.argv[1])
out = Path(sys.argv[2])
extra = [Path(p) for p in sys.argv[3:]]   # e.g. raw/cec_chiayi_city_2022.json
out.mkdir(parents=True, exist_ok=True)

d = json.loads(gzip.decompress(raw_path.read_bytes()))
# Merge supplementary exports (Chiayi City's 2022 election was postponed to
# 2022-12-18 and is published by the CEC as a separate election).
for p in extra:
    e = json.loads(p.read_text(encoding="utf-8"))
    d["T"] += "\n" + e["T"]
    d["P"] += "\n" + e["P"]
    for k in ("C", "V", "D"):
        d[k].update(e[k])

# --- candidates -------------------------------------------------------------
cands = []
for key, (county, name, party, victor, current) in d["C"].items():
    year, subject, citycode, cand_no = key.split("|")
    cands.append(dict(year=int(year), race=subject, citycode=citycode,
                      county=county, cand_no=int(cand_no), cand_name=name,
                      party=party, is_winner=(victor == "*"),
                      is_incumbent=(current == "Y")))
cands = pd.DataFrame(cands)
# The CEC encodes a few rare characters as @<codepoint>@ placeholders.
cands["cand_name"] = cands.cand_name.str.replace("@2F97F@", "聰", regex=False)

# --- village and district names ---------------------------------------------
vnames = pd.DataFrame([(int(k.split("|")[0]), k.split("|")[1], v)
                       for k, v in d["V"].items()],
                      columns=["year", "village_code", "village"])
dnames = pd.DataFrame([(int(k.split("|")[0]), k.split("|")[1], v)
                       for k, v in d["D"].items()],
                      columns=["year", "district_code", "district"])

# --- votes ------------------------------------------------------------------
votes = pd.DataFrame([r.split(",") for r in d["T"].split("\n")],
                     columns=["year", "village_code", "cand_no", "votes"])
votes = votes.astype({"year": int, "cand_no": int, "votes": int})
votes["citycode"] = votes.village_code.str[:5]
votes["district_code"] = votes.village_code.str[:8]
votes = (votes.merge(cands, on=["year", "citycode", "cand_no"], how="left")
              .merge(vnames, on=["year", "village_code"], how="left")
              .merge(dnames, on=["year", "district_code"], how="left"))

# --- turnout ----------------------------------------------------------------
turn = pd.DataFrame([r.split(",") for r in d["P"].split("\n")],
                    columns=["year", "village_code", "eligible", "ballots",
                             "valid", "invalid"]).astype(
    {"year": int, "eligible": int, "ballots": int, "valid": int, "invalid": int})
turn["turnout"] = turn.ballots / turn.eligible.where(turn.eligible > 0)

# --- party grouping ---------------------------------------------------------
def group(p):
    if p == "中國國民黨":
        return "KMT"
    if p == "民主進步黨":
        return "DPP"
    if p == "台灣民眾黨":
        return "TPP"
    return "Other"

votes["party_group"] = votes.party.map(group)

# Taipei 2014/2018: Ko Wen-je ran as an independent (DPP did not field a
# candidate in 2014). Keep him identifiable rather than lumping into "Other".
votes.loc[votes.cand_name == "柯文哲", "party_group"] = "Ko"

wide = (votes.pivot_table(index=["year", "village_code"], columns="party_group",
                          values="votes", aggfunc="sum", fill_value=0)
             .reset_index())
for col in ["KMT", "DPP", "TPP", "Ko", "Other"]:
    if col not in wide:
        wide[col] = 0
wide["total"] = wide[["KMT", "DPP", "TPP", "Ko", "Other"]].sum(axis=1)
for col in ["KMT", "DPP", "TPP", "Ko", "Other"]:
    wide[col + "_share"] = wide[col] / wide.total.where(wide.total > 0)

meta = votes.drop_duplicates(["year", "village_code"])[
    ["year", "village_code", "race", "citycode", "county", "district_code",
     "district", "village"]]
wide = meta.merge(wide, on=["year", "village_code"]).merge(
    turn, on=["year", "village_code"], how="left")

cands.to_csv(out / "candidates.csv", index=False)
votes.to_csv(out / "votes_long.csv", index=False)
turn.to_csv(out / "turnout.csv", index=False)
wide.to_csv(out / "village_party.csv", index=False)

print("candidates", cands.shape, "| votes", votes.shape,
      "| turnout", turn.shape, "| village_party", wide.shape)
print("unmatched candidate rows:", votes.cand_name.isna().sum(),
      "| missing village names:", votes.village.isna().sum(),
      "| missing district names:", votes.district.isna().sum())
