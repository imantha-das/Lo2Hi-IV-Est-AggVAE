import geopandas as gpd 
import pandas as pd 
import os
import matplotlib.pyplot as plt 
import numpy as np
plt.style.use("bmh")

def get_date_from_week(df):
    # %G matches the ISO year, %V matches the ISO Week Number 
    # '-1' sets it to Monday of that week
    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-W" + df["week"].astype(str) + "-1",
        format = "%G-W%V-%u"
    )
    return df

if not os.path.exists("data/processed/v5"):
    os.mkdir("data/processed/v5")

# Read clinical data
df_infz_census = pd.read_csv("data/processed/v4_clin_labs/census9_state46_county3077/census_cln_labs9.csv")
df_infz_state = pd.read_csv("data/processed/v4_clin_labs/census9_state46_county3077/state_cln_labs46.csv")
# Extract a date from Year and Week number
df_infz_census = get_date_from_week(df_infz_census)
df_infz_state = get_date_from_week(df_infz_state)

# Read Geodataframes
gdf_census = gpd.read_file("data/processed/v4_clin_labs/census9_state46_county3077/census9/census9.shp")
gdf_state = gpd.read_file("data/processed/v4_clin_labs/census9_state46_county3077/state46/state46.shp")
gdf_county = gpd.read_file("data/processed/v4_clin_labs/census9_state46_county3077/county3077/county3077.shp")

# Read Climate data
df_clim_county = pd.read_csv("data/raw/gridmet_county_daily_2015_2020.csv")
df_clim_county.county_name.unique()

# Lets try to combine 'gdf_county' with 'df_clim_county' using geoid
common_geoid = set(gdf_county["geoid"].astype(str)) & set(df_clim_county["geoid"].astype(str))
notcommon_gdf = gdf_county

gdf_county.plot()

# There are leading zero's that are removed from df_clim_county
print(gdf_county["geoid"].dtype, df_clim_county["geoid"].dtype)
print(gdf_county["geoid"].astype(str).str.len().value_counts())
print(df_clim_county["geoid"].astype(str).str.len().value_counts())

# Pad a leading zero
df_clim_county["geoid"] = df_clim_county["geoid"].astype(str).str.zfill(5)

# Recheck
print(df_clim_county["geoid"].str.len().value_counts())  # should now be all 5

gdf_county["geoid"] = gdf_county["geoid"].astype(str).str.zfill(5)  # harmless if already string/5-char, but safe to reapply
df_clim_county["geoid"] = df_clim_county["geoid"].astype(str).str.zfill(5) 
common_geoid = set(gdf_county["geoid"]) & set(df_clim_county["geoid"])
print(len(common_geoid))

# There are 3060 counties when you check unique but we have 3077 rows in our gdf
dupe_counts = gdf_county["geoid"].value_counts()
dupes = dupe_counts[dupe_counts > 1]
print(f"Number of duplicated GEOIDs: {len(dupes)}")
print(dupes)
example = dupes.index[0]
gdf_county[gdf_county["geoid"] == example][["geoid", "county", "geometry"]]

len(df_clim_county.geoid.unique())
len(gdf_county.geoid.unique())

df_clim_county2 = df_clim_county[df_clim_county.geoid.isin(gdf_county.geoid.unique())]
df_clim_county2.drop(
    columns = ["system:index",".geo"],
    inplace = True
)
df_clim_county2.rename(
    columns ={
        "county_fips" : "countyfp",
        "state_fips" : "statefp",
        "county_name" : "county"
    }, inplace=True
)

df_clim_county2["date"] = pd.to_datetime(df_clim_county2["date"])
df_clim_county2.info()
np.setdiff1d(df_clim_county2.geoid.unique(), gdf_county.geoid.unique())
np.setdiff1d(gdf_county.geoid.unique(), df_clim_county2.geoid.unique())
np.setdiff1d(df_clim_county2.county.unique(), gdf_county.county.unique())
np.setdiff1d(gdf_county.county.unique(), df_clim_county2.county.unique())

df_clim_county2.to_csv("data/processed/v5/climate_county3060_daily.csv")

if not os.path.exists("data/processed/v5/county3077_uniq3060"):
    os.mkdir("data/processed/v5/county3077_uniq3060")

gdf_county.to_file("data/processed/v5/county3077_uniq3060/county_3077.shp")

# Merge data 
#! Unable to save - too big
merged = gdf_county.merge(df_clim_county, on="geoid", how="left")

merged.drop(columns = [
    "system:index",
    ".geo",
    "statefp_1",
    "countyfp_1",
    "county_name",
    "county_fips",
    "state_fips"
    ], inplace = True)

merged.to_file("data/processed/v5/county3060_clim.shp")

# Align dates weekly to match df_infz time periods
# Check temperature for a single county
df_clim_lexigton = df_clim_county2[df_clim_county["county_name"] == "Lexington"]
fig = plt.figure()
ax = fig.add_subplot(title = "Lexington min temp")
ax.scatter(df_clim_lexigton.date, df_clim_lexigton.tmmn_C)
plt.show()

period_starts = df_infz_census[df_infz_census.date <= pd.to_datetime("2020-12-31")]["date"]
period_starts = pd.DataFrame({"period_start" : sorted(period_starts.unique())})

# Assign each climate period its enclosing weekly period
df_clim_tagged = pd.merge_asof(
    df_clim_county2,
    period_starts,
    left_on = "date",
    right_on = "period_start",
    direction = "backward"
) 

# Aggregate to weekly mean per county
clim_cols = ["sph","tmmn_C","tmmn_K","tmmx_C","tmmx_K"]
df_clim_county_wk = (
    df_clim_tagged
    .groupby(["geoid","county_name","period_start"])[clim_cols]
    .mean()
    .reset_index()
    .rename(columns = {"period_start" :"date"})
)

df_clim_county_wk.to_csv("data/processed/v5/climate_county3060_wkly.csv")
df_clim_lex_wk = df_clim_county_wk[df_clim_county_wk["county_name"] == "Lexington"]
fig = plt.figure()
ax = fig.add_subplot(title = "Lexington min temp")
ax.scatter(df_clim_lex_wk.date, df_clim_lex_wk.tmmn_C)
plt.show()