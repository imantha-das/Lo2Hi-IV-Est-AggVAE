# ==============================================================================
# Data Exploration 
# - Are census and state prevalences add up ?
#   - Data collection errors 
# - Look climate (temperature , humidity) against influenza, is there any correlation ?
# ==============================================================================

import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from utils import get_date_from_week

plt.style.use("bmh")

# ==============================================================================
# Functions
# ==============================================================================
def identify_state_in_census(gdf_census, gdf_state):
    """Find which census region a state is in"""
    state2census = {}
    for _,row_state in gdf_state.iterrows():
        state_centroid_point = row_state.geometry.centroid
        state_region = row_state.region
        for _,row_census in gdf_census.iterrows():
            census_polygon = row_census.geometry
            census_region = row_census.region
            if census_polygon.contains(state_centroid_point):
                state2census[state_region] = census_region
    return state2census

# ==============================================================================
# Load Data
# ==============================================================================
data_root = "data/processed/v5"

gdf_census = gpd.read_file(os.path.join(data_root,"census9","census9.shp"))
gdf_state = gpd.read_file(os.path.join(data_root,"state46","state46.shp"))
gdf_county = gpd.read_file(os.path.join(data_root,"county3077_uniq3060","county_3077.shp"))
census_rgn_idx = {r:i for i,r in enumerate(gdf_census.region)}
gdf_census["r_idx"] = gdf_census["region"].map(census_rgn_idx)
state_rgn_idx = {r:i+9 for i,r in enumerate(gdf_state.region)}
gdf_state["r_idx"] = gdf_state["region"].map(state_rgn_idx)

df_infz_census = pd.read_csv(os.path.join(data_root, "census_cln_labs9.csv"))
df_infz_state = pd.read_csv(os.path.join(data_root,"state_cln_labs46.csv"))
df_infz_census = get_date_from_week(df_infz_census)
df_infz_state = get_date_from_week(df_infz_state)

# ==============================================================================
# Check if state and census sums are similar 
# ==============================================================================

# Identify the corresponding census region a state is in 
state2census = identify_state_in_census(gdf_census, gdf_state)
gdf_state["census"] = gdf_state["region"].map(state2census)

df_infz_census_ = df_infz_census.filter(["date","region","total_specimens","total_cases"])
df_infz_census_.rename(
    columns = {"total_specimens" : "total_specimens_census", "total_cases" : "total_cases_census"},
    inplace = True
)
df_infz_state_ = df_infz_state.filter(["date","region","census","total_specimens", "total_cases"])
df_infz_state_.rename(
    columns = {"total_specimens" : "total_specimens_state", "total_cases" : "total_cases_state"},
    inplace = True
)
df_infz_state_["census"] = df_infz_state_["region"].map(state2census)

#! Not of all of them allign - Just done for a single date
df_state_agg = df_infz_state_[df_infz_state_["date"] == "2015-09-28"].groupby("census")[["total_specimens_state","total_cases_state"]].sum().reset_index()
df_state_agg.rename(columns = {"census" : "region"}, inplace = True)
df_census_agg = df_infz_census_[df_infz_census_["date"] == "2015-09-28"]
df_agg = pd.merge(df_state_agg,df_census_agg, on = ["region"], how = "left")

# Do the same for all dates
unique_dates = df_infz_state_["date"].unique()
state_agg_dfs = []
for dt in unique_dates:
    df_state_agg = df_infz_state_[df_infz_state_["date"] == dt].groupby("census")[["total_specimens_state","total_cases_state"]].sum().reset_index()
    df_state_agg.rename(columns = {"census" : "region"}, inplace = True)
    df_state_agg["date"] = dt
    state_agg_dfs.append(df_state_agg)

df_state_agg = pd.concat(state_agg_dfs)

# Join census and state (agg)
df_infz_joined = pd.merge(df_infz_census_, df_state_agg, on = ["date","region"], how = "left")
df_infz_joined.groupby("region")[["total_specimens_census","total_specimens_state","total_cases_census","total_cases_state"]].sum()

#* Apart from minior discrepency data looks more or less good