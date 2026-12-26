# %% [markdown]
# # What Explains the 2022→2026 Vote Swing in Taiwan's Local Elections?
# **A village-level data science analysis of mayor and magistrate elections**
#
# Research question: *Where did the DPP gain relative to the KMT between the
# 2022 and 2026 local elections, and which local characteristics are
# associated with the size of that swing?*
#
# Data (all official, collected Dec 2026):
# * Central Election Commission (db.cec.gov.tw): village-level votes and turnout, 2014–2026
# * Ministry of Finance, Fiscal Information Agency: household income by village (2022, 2023)
# * Ministry of the Interior, SEGIS: population by age and sex by village (Dec 2022, Jun 2026),
#   education by district (2022, 2025)
# * taiwan-atlas (MIT licence): village boundaries (2021) for maps and population density
#
# Run `scripts/01`–`04` first (they build the tables in `data/`), then this notebook.

# %%
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")
ROOT = Path(".")
FIG = ROOT / "figures"
OUT = ROOT / "results"
FIG.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
SEED = 42

# Colours: party identity follows Taiwanese convention (KMT blue, DPP green).
KMT, DPP, OTHER = "#1b64be", "#008a17", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SWING_CMAP = LinearSegmentedColormap.from_list(
    "kmt_dpp", ["#0f4a96", "#519ced", "#efefef", "#5fbf6b", "#006c10"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "legend.frameon": False,
})

COUNTY_EN = {
    "臺北市": "Taipei", "新北市": "New Taipei", "桃園市": "Taoyuan", "臺中市": "Taichung",
    "臺南市": "Tainan", "高雄市": "Kaohsiung", "基隆市": "Keelung", "新竹市": "Hsinchu City",
    "嘉義市": "Chiayi City", "新竹縣": "Hsinchu County", "苗栗縣": "Miaoli",
    "彰化縣": "Changhua", "南投縣": "Nantou", "雲林縣": "Yunlin", "嘉義縣": "Chiayi County",
    "屏東縣": "Pingtung", "宜蘭縣": "Yilan", "花蓮縣": "Hualien", "臺東縣": "Taitung",
    "澎湖縣": "Penghu", "金門縣": "Kinmen", "連江縣": "Lienchiang (Matsu)"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## 1. Load data

# %%
dt = {"village_code": str, "citycode": str, "district_code": str}
allyears = pd.read_csv(ROOT / "data/village_party.csv", dtype=dt)
cands = pd.read_csv(ROOT / "data/candidates.csv")
sw = pd.read_csv(ROOT / "data/swing_village.csv", dtype=dt)
sw["county_en"] = sw.county.map(COUNTY_EN)

# Village boundaries -> area -> population density (people per km²)
geo = gpd.read_file(ROOT / "geo/villages-10t.json", layer="villages").set_crs(4326)
geo["village_code"] = geo.VILLCODE.str[:8] + "0" + geo.VILLCODE.str[-3:]
geo["area_km2"] = geo.to_crs(3826).area / 1e6          # TWD97 / TM2 projection
sw = sw.merge(geo[["village_code", "area_km2"]], on="village_code", how="left")
sw["density"] = sw.pop_total / sw.area_km2
sw["log_density"] = np.log10(sw.density)

print(f"Villages in 2026 swing table: {len(sw):,}")
print(f"Villages with KMT and DPP candidates in both years: {sw.both_parties_ran.sum():,}")

# %% [markdown]
# ## 2. The long view: is one party in decline? (county-level totals, 2014–2026)

# %%
nat = allyears.groupby("year")[["KMT", "DPP", "TPP", "Ko", "Other", "total"]].sum()
share = nat[["KMT", "DPP"]].div(nat.total, axis=0) * 100
share["Other / independent"] = 100 - share.KMT - share.DPP
share.round(1).to_csv(OUT / "national_vote_share.csv")
print(share.round(1))

fig, ax = plt.subplots(figsize=(7.5, 4.2))
# end labels: keep at least 3.5 pts apart so close finishes don't overlap
ends = share.iloc[-1].sort_values()
label_y, last = {}, -np.inf
for k, v in ends.items():
    label_y[k] = max(v, last + 3.5)
    last = label_y[k]
for col, c in [("KMT", KMT), ("DPP", DPP), ("Other / independent", OTHER)]:
    ax.plot(share.index, share[col], color=c, lw=2, marker="o", ms=8,
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"{col}  {share[col].iloc[-1]:.1f}%", (share.index[-1], label_y[col]),
                xytext=(10, 0), textcoords="offset points", va="center", color=INK)
ax.set_xticks(share.index)
ax.set_ylim(0, 60)
ax.set_xlim(2013, 2029.5)
ax.set_ylabel("Share of valid votes (%)")
ax.set_title("Mayor & magistrate vote share, all 22 counties")
ax.text(0, -0.16, "Independents include Ko Wen-je (Taipei 2014, 2018). Source: CEC.",
        transform=ax.transAxes, color=INK2, fontsize=8)
save(fig, "01_national_trend")

# %% [markdown]
# **Reading:** the two parties trade the lead every four years; neither shows a
# steady decline. 2026 is a swing back towards the DPP after the KMT's strong
# 2018 and 2022.
#
# ## 3. Defining the swing
# Main outcome: **margin swing** = (DPP share − KMT share in 2026) − (DPP share − KMT share in 2022),
# in percentage points. Positive = the village moved towards the DPP.
#
# **Clean-comparison sample:** counties where (a) both the KMT and DPP fielded candidates in
# 2022 and 2026, and (b) no third candidate or party won more than 15% in either year.
# Where a strong independent came or went (Taipei 2022: Huang Shan-shan 25.8%; Miaoli 2022:
# Chung Tung-chin won as an independent, then ran for the KMT in 2026; Penghu: ~30% both years),
# the DPP−KMT margin changes for reasons that are not voters switching between the two parties,
# so those counties are discussed separately as case studies.

# %%
# Third-candidate check: county-level vote share of everyone except KMT and DPP
oth = (allyears[allyears.year.isin([2022, 2026])].groupby(["county", "year"])[["KMT", "DPP", "total"]].sum()
       .assign(third=lambda x: 1 - (x.KMT + x.DPP) / x.total).third.unstack("year"))
oth.index = oth.index.map(COUNTY_EN)
(oth * 100).round(1).to_csv(OUT / "third_candidate_share.csv")
big_third = oth[(oth > 0.15).any(axis=1)].index
sw["clean_comparison"] = sw.both_parties_ran & ~sw.county_en.isin(big_third)

d = sw[sw.clean_comparison].copy()
d["margin_swing_pts"] = d.margin_swing * 100
print("Excluded - one of the two parties did not run:",
      sorted(sw.loc[~sw.both_parties_ran, "county_en"].unique()))
print("Excluded - a third candidate won >15% in 2022 or 2026 (case studies):",
      sorted(set(big_third) & set(sw.loc[sw.both_parties_ran, "county_en"])))
print(f"Analysis sample: {len(d):,} villages in {d.county.nunique()} counties")
print(d.margin_swing_pts.describe().round(2))
print(f"Villages moving towards the DPP: {(d.margin_swing_pts > 0).mean():.1%}")

# %%
ct = (allyears[allyears.year.isin([2022, 2026]) & allyears.county.isin(d.county.unique())]
      .groupby(["county", "year"])[["DPP", "KMT", "total"]].sum())
ct["margin"] = (ct.DPP - ct.KMT) / ct.total * 100
county = ct.margin.unstack("year").rename(columns={2022: "margin_2022", 2026: "margin_2026"})
county.index = county.index.map(COUNTY_EN)
county = county.assign(swing=lambda x: x.margin_2026 - x.margin_2022).sort_values("swing")
county.round(1).to_csv(OUT / "county_swing.csv")

fig, ax = plt.subplots(figsize=(7.5, 5.2))
colors = [DPP if v > 0 else KMT for v in county.swing]
ax.barh(county.index, county.swing, color=colors, height=0.7)
for y, v in enumerate(county.swing):
    ax.text(v + (0.6 if v > 0 else -0.6), y, f"{v:+.1f}", va="center",
            ha="left" if v > 0 else "right", fontsize=8.5, color=INK)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("Change in DPP − KMT margin, 2022 → 2026 (percentage points)")
ax.set_title("Most counties moved towards the DPP, but not all")
ax.grid(axis="y", visible=False)
xm = county.swing.abs().max() + 8
ax.set_xlim(-xm, xm)
ax.text(0.99, 0.02, "→ towards DPP", transform=ax.transAxes, ha="right", color=DPP, fontsize=9)
ax.text(0.01, 0.98, "← towards KMT", transform=ax.transAxes, ha="left", va="top", color=KMT, fontsize=9)
save(fig, "02_county_swing")

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.8))
bins = np.arange(-40, 62, 2)
ax.hist(d.margin_swing_pts.clip(-40, 60), bins=bins, color="#6aabf1", edgecolor="white", linewidth=1)
ax.axvline(0, color=INK2, lw=0.8)
ax.axvline(d.margin_swing_pts.median(), color=INK, lw=1.5, ls="--")
ax.text(d.margin_swing_pts.median() + 1, ax.get_ylim()[1] * 0.92,
        f"median {d.margin_swing_pts.median():+.1f} pts", color=INK)
ax.set_xlabel("Village margin swing (pts, positive = towards DPP)")
ax.set_ylabel("Number of villages")
ax.set_title(f"Distribution of the swing across {len(d):,} villages")
save(fig, "03_swing_histogram")

# %% [markdown]
# ## 4. Maps

# %%
mapdf = geo.merge(sw[["village_code", "margin_2026", "margin_swing", "clean_comparison",
                       "both_parties_ran"]], on="village_code", how="left")
mapdf["m26"] = np.where(mapdf.both_parties_ran == True, mapdf.margin_2026 * 100, np.nan)
mapdf["msw"] = np.where(mapdf.clean_comparison == True, mapdf.margin_swing * 100, np.nan)
main = mapdf.cx[119.9:122.1, 21.8:25.4]        # Taiwan island (islands drawn separately would be tiny)

for col, title, lim, name in [
        ("m26", "2026 result: DPP − KMT margin by village", 60, "04_map_margin_2026"),
        ("msw", "Swing 2022 → 2026: change in DPP − KMT margin", 30, "05_map_swing")]:
    fig, ax = plt.subplots(figsize=(6.5, 8.5))
    main.plot(ax=ax, color="#d9d9d9", linewidth=0)
    main[main[col].notna()].plot(ax=ax, column=col, cmap=SWING_CMAP,
                                 norm=TwoSlopeNorm(0, -lim, lim), linewidth=0)
    sm = plt.cm.ScalarMappable(cmap=SWING_CMAP, norm=TwoSlopeNorm(0, -lim, lim))
    cb = fig.colorbar(sm, ax=ax, shrink=0.45, pad=0.01)
    cb.set_label("percentage points\n← KMT        DPP →")
    cb.outline.set_visible(False)
    ax.set_axis_off()
    ax.set_title(title)
    ax.text(0, 0.01, "Grey: no comparable race or boundary changed. Island counties not shown.",
            transform=ax.transAxes, fontsize=7.5, color=INK2)
    save(fig, name)

# %% [markdown]
# ## 5. Which village characteristics go with a bigger swing?
#
# Each county had different candidates, so we compare villages **within the same county**
# (county fixed effects). Features are standardised (z-scores) so coefficients are comparable:
# a coefficient of +1 means "one standard deviation more of this feature goes with a swing
# 1 point larger towards the DPP, holding the other features and the county constant".

# %%
FEATS = {
    "income_median": "Median household income",
    "pct_university": "Share with university degree (district)",
    "pct_20_39": "Share of adults aged 20–39",
    "pct_65plus": "Share of adults aged 65+",
    "pct_under20": "Share of residents under 20",
    "sex_ratio": "Men per 100 women",
    "pop_growth": "Population growth 2022–26",
    "log_density": "Population density (log)",
    "turnout_change": "Change in turnout",
}
m = d.dropna(subset=list(FEATS) + ["margin_swing_pts"]).copy()
print(f"Model sample: {len(m):,} villages")

# Multicollinearity check
X = m[list(FEATS)]
vif = pd.Series([variance_inflation_factor(StandardScaler().fit_transform(X), i)
                 for i in range(X.shape[1])], index=[FEATS[c] for c in FEATS], name="VIF")
print(vif.round(2).sort_values(ascending=False))

# %%
corr = m[list(FEATS) + ["margin_swing_pts"]].corr(method="spearman")
labels = [FEATS.get(c, "Margin swing") for c in corr.columns]
fig, ax = plt.subplots(figsize=(8, 6.5))
cm = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f4f4f4", "#1757ac"])
im = ax.imshow(corr, cmap=cm, vmin=-1, vmax=1)
ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else INK)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.7).outline.set_visible(False)
ax.set_title("Spearman correlations between features and the swing")
save(fig, "06_correlation_matrix")

# %%
Z = m.copy()
for c in FEATS:
    Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
rhs = " + ".join(FEATS)
models = {
    "M1: demographics only": smf.ols(f"margin_swing_pts ~ {rhs}", Z),
    "M2: + county fixed effects": smf.ols(f"margin_swing_pts ~ {rhs} + C(county)", Z),
    "M3: + 2022 margin": smf.ols(f"margin_swing_pts ~ {rhs} + margin_2022 + C(county)", Z),
}
fits = {k: v.fit(cov_type="cluster", cov_kwds={"groups": Z.district_code}) for k, v in models.items()}
rows = []
for k, f in fits.items():
    for c in FEATS:
        lo, hi = f.conf_int().loc[c]
        rows.append({"model": k, "feature": FEATS[c], "coef": f.params[c], "lo": lo, "hi": hi,
                     "p": f.pvalues[c]})
    print(f"{k}: R² = {f.rsquared:.3f}, adj. R² = {f.rsquared_adj:.3f}, n = {int(f.nobs):,}")
coefs = pd.DataFrame(rows)
coefs.round(3).to_csv(OUT / "regression_coefficients.csv", index=False)
with open(OUT / "regression_M2_summary.txt", "w") as fh:
    fh.write(fits["M2: + county fixed effects"].summary().as_text())

# %%
c2 = coefs[coefs.model == "M2: + county fixed effects"].sort_values("coef")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
y = np.arange(len(c2))
col = [DPP if v > 0 else KMT for v in c2.coef]
sig = c2.p < 0.05
ax.hlines(y, c2.lo, c2.hi, color=col, lw=2)
ax.scatter(c2.coef, y, color=[c if s else "white" for c, s in zip(col, sig)],
           edgecolor=col, s=60, zorder=3, linewidth=2)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(y, c2.feature)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Effect of +1 SD on margin swing (pts), within county, 95% CI")
ax.set_title("What goes with a bigger swing towards the DPP?")
ax.text(0, -0.2, "Filled dot = significant at 5%. Standard errors clustered by district.",
        transform=ax.transAxes, fontsize=8, color=INK2)
save(fig, "07_regression_coefficients")

# %% [markdown]
# ## 6. Village types (k-means clustering)

# %%
CL = ["income_median", "pct_university", "pct_20_39", "pct_65plus", "pct_under20",
      "log_density", "pop_growth"]
cl = sw.dropna(subset=CL).copy()
Xc = StandardScaler().fit_transform(cl[CL])
sil = {}
for k in range(3, 8):
    km = KMeans(k, n_init=20, random_state=SEED).fit(Xc)
    sil[k] = silhouette_score(Xc, km.labels_, sample_size=4000, random_state=SEED)
print("Silhouette by k:", {k: round(v, 3) for k, v in sil.items()})
K = max(sil, key=sil.get) if max(sil.values()) - sil.get(4, 0) > 0.02 else 4
km = KMeans(K, n_init=20, random_state=SEED).fit(Xc)
cl["cluster"] = km.labels_

prof = cl.groupby("cluster")[CL].mean()
prof["villages"] = cl.groupby("cluster").size()
both = cl[cl.clean_comparison]
prof["mean_swing_pts"] = both.groupby("cluster").margin_swing.mean() * 100
prof["margin_2026_pts"] = (cl.groupby("cluster").apply(
    lambda g: ((g.DPP_share - g.KMT_share) * g.total).sum() / g.total.sum()) * 100)


# Data-driven names: each cluster is described by its two most distinctive traits
# (largest |z| of the cluster mean relative to all villages).
TRAIT = {"income_median": ("high-income", "low-income"),
         "pct_university": ("highly educated", "less educated"),
         "pct_20_39": ("young adults", "few young adults"),
         "pct_65plus": ("elderly", "few elderly"),
         "pct_under20": ("families with children", "few children"),
         "log_density": ("dense urban", "rural"),
         "pop_growth": ("growing", "shrinking")}
centre = pd.DataFrame(km.cluster_centers_, columns=CL)
names = pd.Series({i: ", ".join(TRAIT[t][0 if centre.loc[i, t] > 0 else 1]
                                for t in centre.loc[i].abs().nlargest(2).index).capitalize()
                   for i in centre.index})
prof.insert(0, "type", names)
cl["type"] = cl.cluster.map(names)
prof.round(3).to_csv(OUT / "cluster_profiles.csv")
print(prof.round(2).to_string())

# %%
order = prof.sort_values("mean_swing_pts").type
fig, ax = plt.subplots(figsize=(7.5, 3.6))
vals = prof.set_index("type").loc[order, "mean_swing_pts"]
ax.barh(order, vals, color=[DPP if v > 0 else KMT for v in vals], height=0.6)
for yy, v in enumerate(vals):
    n = int(prof.set_index("type").loc[order.iloc[yy], "villages"])
    ax.text(v + 0.2, yy, f"{v:+.1f} pts  ({n:,} villages)", va="center", fontsize=8.5, color=INK)
ax.set_xlim(0, vals.max() * 1.45)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Average margin swing towards DPP (pts)")
ax.set_title("Swing by village type")
save(fig, "08_cluster_swing")

# %% [markdown]
# ## 7. Prediction: can 2022 results + demographics predict 2026?
#
# Target: 2026 DPP − KMT margin per village. Two validation designs:
# * **Random 5-fold CV** – villages from the same county appear in train and test.
# * **Leave-one-county-out CV** – the model never sees the county it predicts
#   (harder; tests whether demographic patterns generalise across races).
#
# Baseline: "uniform swing" – 2022 margin + the average swing of the training villages.

# %%
from lightgbm import LGBMRegressor

P = ["margin_2022", "turnout_2022"] + list(FEATS)
p = d.dropna(subset=P + ["margin_2026"]).copy()
Xp, yp, groups = p[P].to_numpy(), p.margin_2026.to_numpy() * 100, p.county_en.to_numpy()


def make_models():
    return {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "LightGBM": LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=SEED, verbose=-1),
    }


results, oof_store = [], {}
for design, splitter, grp in [("Random 5-fold", KFold(5, shuffle=True, random_state=SEED), None),
                              ("Leave-one-county-out", GroupKFold(p.county_en.nunique()), groups)]:
    preds = {"Uniform swing (baseline)": np.zeros(len(p))}
    for k in make_models():
        preds[k] = np.zeros(len(p))
    for tr, te in splitter.split(Xp, yp, grp):
        swing_tr = (yp[tr] - p.margin_2022.to_numpy()[tr] * 100).mean()
        preds["Uniform swing (baseline)"][te] = p.margin_2022.to_numpy()[te] * 100 + swing_tr
        for k, mdl in make_models().items():
            preds[k][te] = mdl.fit(Xp[tr], yp[tr]).predict(Xp[te])
    for k, pr in preds.items():
        results.append({"validation": design, "model": k,
                        "RMSE": mean_squared_error(yp, pr) ** 0.5,
                        "MAE": mean_absolute_error(yp, pr), "R2": r2_score(yp, pr)})
    oof_store[design] = preds
res = pd.DataFrame(results)
res.round(3).to_csv(OUT / "prediction_results.csv", index=False)
print(res.round(3).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, design in zip(axes, ["Random 5-fold", "Leave-one-county-out"]):
    r = res[res.validation == design].sort_values("RMSE", ascending=False)
    ax.barh(r.model, r.RMSE, color=["#9dc8f7" if "baseline" in m_ else "#257de0" for m_ in r.model],
            height=0.6)
    for yy, v in enumerate(r.RMSE):
        ax.text(v + 0.2, yy, f"{v:.1f}", va="center", fontsize=9, color=INK)
    ax.set_title(design, fontsize=11)
    ax.set_xlabel("RMSE (pts, lower is better)")
    ax.grid(axis="y", visible=False)
fig.suptitle("Prediction error for the 2026 village margin", x=0.02, ha="left",
             fontweight="bold", fontsize=12)
fig.tight_layout()
save(fig, "09_model_comparison")

# %% [markdown]
# ### Which features drive the prediction? (SHAP, LightGBM)
# To see the role of demographics we model the **swing** itself (2026 margin − 2022 margin),
# trained on all villages in the sample.

# %%
import shap

ys = p.margin_swing.to_numpy() * 100
F2 = P
gbm = LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
gbm.fit(p[F2], ys)
explainer = shap.TreeExplainer(gbm)
sv = explainer.shap_values(p[F2])
imp = pd.Series(np.abs(sv).mean(0), index=[FEATS.get(c, c) for c in F2]).rename(
    {"margin_2022": "DPP − KMT margin in 2022", "turnout_2022": "Turnout in 2022"}).sort_values()
imp.round(3).to_csv(OUT / "shap_importance.csv")

fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.barh(imp.index, imp.values, color="#257de0", height=0.6)
for yy, v in enumerate(imp.values):
    ax.text(v + 0.05, yy, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Mean |SHAP value| (pts of swing)")
ax.set_title("Feature importance for predicting the swing (LightGBM + SHAP)")
save(fig, "10_shap_importance")

plt.figure()
shap.summary_plot(sv, p[F2].rename(columns={**FEATS, "margin_2022": "DPP − KMT margin 2022",
                                            "turnout_2022": "Turnout 2022"}),
                  show=False, plot_size=(8, 5))
plt.title("SHAP values: direction of each feature's effect", loc="left", fontweight="bold")
plt.savefig(FIG / "11_shap_beeswarm.png")
plt.show()
plt.close()

# %% [markdown]
# ### Where did the model miss? (leave-one-county-out residuals)

# %%
best = res[res.validation == "Leave-one-county-out"].sort_values("RMSE").iloc[0].model
p["residual"] = yp - oof_store["Leave-one-county-out"][best]
by_c = p.groupby("county_en").residual.mean().sort_values()
by_c.round(2).to_csv(OUT / "county_residuals.csv")
print(f"Best leave-one-county-out model: {best}")
print("Mean residual by county (positive = DPP did better than predicted):")
print(by_c.round(1).to_string())

emap = geo.merge(p[["village_code", "residual"]], on="village_code", how="left").cx[119.9:122.1, 21.8:25.4]
fig, ax = plt.subplots(figsize=(6.5, 8.5))
emap.plot(ax=ax, color="#d9d9d9", linewidth=0)
emap[emap.residual.notna()].plot(ax=ax, column="residual", cmap=SWING_CMAP,
                                 norm=TwoSlopeNorm(0, -25, 25), linewidth=0)
sm = plt.cm.ScalarMappable(cmap=SWING_CMAP, norm=TwoSlopeNorm(0, -25, 25))
cb = fig.colorbar(sm, ax=ax, shrink=0.45, pad=0.01)
cb.set_label("actual − predicted margin (pts)\n← KMT better    DPP better →")
cb.outline.set_visible(False)
ax.set_axis_off()
ax.set_title(f"Where the model was surprised ({best}, county held out)")
save(fig, "12_map_residuals")

# %% [markdown]
# ## 8. Case study: Taipei — where did the 2022 independent vote go?
# In 2022 independent Huang Shan-shan won 25.8% in Taipei; in 2026 the race was a straight
# KMT–DPP contest. Across Taipei's villages, we regress each party's change in vote share on
# Huang's 2022 share. The slopes estimate how her voters split in 2026 (an ecological estimate,
# not individual-level evidence).

# %%
tp = sw[sw.county == "臺北市"].copy()
tp["d_kmt"] = (tp.KMT_share - tp.KMT_share_2022) * 100
tp["d_dpp"] = (tp.DPP_share - tp.DPP_share_2022) * 100
tp["huang22"] = (1 - tp.KMT_share_2022 - tp.DPP_share_2022) * 100
slopes = {}
for col in ["d_kmt", "d_dpp"]:
    f = smf.ols(f"{col} ~ huang22", tp).fit(cov_type="cluster", cov_kwds={"groups": tp.district_code})
    slopes[col] = (f.params.huang22, f.conf_int().loc["huang22"].tolist(), f.rsquared)
    print(f"{col}: slope {f.params.huang22:.2f} (95% CI {f.conf_int().loc['huang22'][0]:.2f}"
          f"–{f.conf_int().loc['huang22'][1]:.2f}), R² {f.rsquared:.2f}")
pd.DataFrame(slopes, index=["slope", "ci", "r2"]).to_csv(OUT / "taipei_case_study.csv")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, sharex=True)
for ax, col, c, lab in [(axes[0], "d_kmt", KMT, "KMT"), (axes[1], "d_dpp", DPP, "DPP")]:
    ax.scatter(tp.huang22, tp[col], s=10, color=c, alpha=0.45, linewidth=0)
    xs = np.linspace(tp.huang22.min(), tp.huang22.max(), 50)
    b = smf.ols(f"{col} ~ huang22", tp).fit().params
    ax.plot(xs, b.Intercept + b.huang22 * xs, color=INK, lw=1.5)
    ax.set_title(f"Change in {lab} share (slope {slopes[col][0]:.2f})", fontsize=11)
    ax.set_xlabel("Independent (Huang) share in 2022, %")
axes[0].set_ylabel("Change 2022 → 2026 (pts)")
fig.suptitle(f"Taipei, {len(tp)} villages: where the 2022 independent vote went",
             x=0.02, ha="left", fontweight="bold", fontsize=12)
fig.tight_layout()
save(fig, "13_taipei_case_study")

# %% [markdown]
# ## 9. Summary of key numbers (used in the report)

# %%
summary = {
    "villages_total_2026": len(sw),
    "villages_analysis_sample": len(d),
    "counties_in_sample": d.county.nunique(),
    "median_margin_swing_pts": round(d.margin_swing_pts.median(), 2),
    "share_villages_towards_dpp": round((d.margin_swing_pts > 0).mean(), 3),
    "M2_r2": round(fits["M2: + county fixed effects"].rsquared, 3),
    "M1_r2": round(fits["M1: demographics only"].rsquared, 3),
    "best_loco_model": best,
}
pd.Series(summary).to_csv(OUT / "key_numbers.csv")
print(pd.Series(summary).to_string())
