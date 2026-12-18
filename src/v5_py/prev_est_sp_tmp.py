import os 
import numpy as np
import pandas as pd 
import geopandas as gpd

import jax 
import jax.numpy as jnp 
import jax.random as random 
import numpyro 
import numpyro.distributions as dist 
from numpyro.infer import Predictive, MCMC, NUTS 

from gp_vae import Decoder
from utils import get_date_from_week, compute_pts_in_polys, M_g
import json

import plotly.express as px 
import plotly.io as pio
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt

import pickle
from termcolor import colored
#from prev_est_sp import plot_region, plot_grid, plot_true_est_prev

#if __name__ == "__main__":
data_root = "data/processed/v5"
gdf_census = gpd.read_file(os.path.join(data_root,"census9","census9.shp")) #(9,6)
gdf_state = gpd.read_file(os.path.join(data_root,"state46","state46.shp")) #(46,6)
gdf_county = gpd.read_file(os.path.join(data_root,"county3077_uniq3060","county_3077.shp")) #(3077,17)

df_infz_census = pd.read_csv(os.path.join(data_root, "census_cln_labs9.csv")) #(4626,8)
df_infz_state = pd.read_csv(os.path.join(data_root,"state_cln_labs46.csv")) #(21025,8)
df_infz_census = get_date_from_week(df_infz_census)#(4626,9)
df_infz_state = get_date_from_week(df_infz_state) #(21025,9)

df_clim = pd.read_csv(os.path.join(data_root,"climate_county3060_wkly.csv"), dtype = {"geoid" : str})
df_clim["date"] = pd.to_datetime(df_clim["date"]) #(838440,9)

# Give a spatial (only for census and state) 
census_rgn_idx = {r:i for i,r in enumerate(gdf_census.region)}
state_rgn_idx = {r:i+9 for i,r in enumerate(gdf_state.region)}
gdf_census["r_idx"] = gdf_census["region"].map(census_rgn_idx)
df_infz_census["r_idx"] = df_infz_census["region"].map(census_rgn_idx)
gdf_state["r_idx"] = gdf_state["region"].map(state_rgn_idx)
df_infz_state["r_idx"] = df_infz_state["region"].map(state_rgn_idx)
# Rearrage dataframe accorging to date and r_idx
df_infz_census.sort_values(by = ["date","r_idx"],inplace = True)
df_infz_state.sort_values(by = ["date","r_idx"], inplace = True)

# Remove Covid period and beyond
cut_off_date = pd.to_datetime("2020-12-31")
df_infz_census = df_infz_census[df_infz_census.date <= cut_off_date]
df_infz_state = df_infz_state[df_infz_state.date <= cut_off_date]
df_clim = df_clim[df_clim.date <= cut_off_date] # Note we have only collected data till 2020/12/28 for climate data
print(f"df shapes, census : {df_infz_census.shape} , state : {df_infz_state.shape}")

# Are all the counties the same for df_clim and df_county
np.setdiff1d(gdf_county.county.unique(),df_clim.county_name.unique())
np.setdiff1d(df_clim.county_name.unique(), gdf_county.county.unique())
df_clim["county_name"] = df_clim["county_name"].replace('Doña Ana','Dona Ana')
df_clim.rename(columns = {"county_name" : "county"}, inplace = True)
print(f"num rows : {gdf_county.shape[0]}, num unique counties : {len(gdf_county.county.unique())}")
print(f"num counties in df climate : {len(df_clim.county.unique())}")
#* Number of rows and number of unique counties arnt the same for gdf_county
# Are all the GEOID's the same across df_clim and gdf_county
np.setdiff1d(gdf_county.geoid.unique(), df_clim.geoid.unique())
np.setdiff1d(df_clim.geoid.unique(), gdf_county.geoid.unique())
#* Yes they are
print(f"number of geoid's : {len(gdf_county.geoid.unique())}")
# There are 3060 unqiue geoid's - meaning 17 (3077) have multiple geoms 
def to_wide(df,col):
    "Pivot to dataframe to assist "
    wide = df.pivot(index = "date", columns = "geoid", values = col)
    return wide.reindex(columns = gdf_county.geoid)

sph_w = to_wide(df_clim, "sph") #(t:274, c:3077)
tmmn_w = to_wide(df_clim, "tmmn_C") #(t:274, c:3077)
tmmx_w = to_wide(df_clim, "tmmx_C") #(t:274, c:3077)
#* Note since we are using geoid to arrange to connect df_clim and gdf_county. The
#* geoid should have the same sorting for both dataframes. 

# Just check 
for name, w in [("sph", sph_w), ("tmmn", tmmn_w), ("tmmx", tmmx_w)]:
    print(name, w.shape, w.isna().sum().sum())    


# Temporal Index 
# Ensure all 3 datasets have the same time stamps
np.setdiff1d(df_infz_census.date.unique(), df_infz_state.date.unique())
np.setdiff1d(df_infz_census.date.unique(), sph_w.index)
time_idx = {t:i for i,t in enumerate(sph_w.index)}
df_clim["t_idx"] = df_clim["date"].map(time_idx) #(838440,10) : (t_idx * county, 10)
df_infz_census["t_idx"] = df_infz_census["date"].map(time_idx) #(2466,10)
df_infz_state["t_idx"] = df_infz_state["date"].map(time_idx) #(11558,10)

assert(len(df_clim.geoid.unique()) * len(time_idx) == df_clim.shape[0]) # 274 * 3060
assert(len(df_infz_census.region.unique()) * len(time_idx) == df_infz_census.shape[0]) # 274 * 9 
#! This is not true for df_infz_state as there are regions without infz unfortunately
#! But this shouldnt affect modelling !

# County level grid 
coords = gdf_county.filter(items = ["centroid_x", "centroid_y"]) #(3077,2)
pol_pts_lo, pt_which_pol_lo = compute_pts_in_polys(coords, gdf_census) #(9,3077),(3077,)
pol_pts_hi, pt_which_pol_hi = compute_pts_in_polys(coords, gdf_state) #(46,3077),(3077,)
# Census and State Indices for county
gdf_county["census_idx"]  = pt_which_pol_lo
gdf_county["state_idx"] = pt_which_pol_hi + 9

# Model Weights
model_path = "model_outputs/v5/gp_vae_2lyr_h1538_h769_z384_ep20_bta0.8/dec_wts"
with open(model_path, "rb") as f:
    dec_params = pickle.load(f)

def standardize(x):
    return (x - x.mean()) / x.std()   

# Covariates
x_sph = jnp.array(sph_w) #(274,3077)
x_sph = standardize(x_sph)
x_tmmn = jnp.array(tmmn_w) # (274,3077)
x_tmmn = standardize(x_tmmn)
lo_rgn_idx = jnp.array(df_infz_census.r_idx.values) #(2466,) values 0:8
hi_rgn_idx = jnp.array(df_infz_state.r_idx.values) #(11588,) values 9:54
t_lo = jnp.array(df_infz_census.t_idx.values) #(2466,) values 0:273
t_hi = jnp.array(df_infz_state.t_idx.values) #(11588,) values 0:274
n_tst_lo = jnp.array(df_infz_census.total_specimens.values) #(2466,)
n_tst_hi = jnp.array(df_infz_state.total_specimens.values) #(11588,)
n_pos_lo = jnp.array(df_infz_census.total_cases.values) #(2466,)
x_pop = jnp.array(gdf_county.pop2020.values) #(3077,)

input_params = {
    "dec_params" : dec_params, 
    "x_sph" : x_sph, #(274,3077)
    "x_tmmn" : x_tmmn, #(274,3077)
    "M_lo" : pol_pts_lo, #(9,3077)
    "M_hi" : pol_pts_hi, #(46,3077)
    "lo_rgn_idx" : lo_rgn_idx, # (2466,) values 0:8
    "hi_rgn_idx" : hi_rgn_idx, # (11588,) values 9:54
    "t_lo" : t_lo, #(2466,) values 0:273
    "t_hi" : t_hi, #(11588,) values 0:273
    "n_tst_lo" : n_tst_lo, #(2466,)
    "n_tst_hi" : n_tst_hi, #(11588,)
    "n_pos_lo" : n_pos_lo, #(2466,)
    "x_pop" : x_pop #(3077,)
}

# Old M_g function that now accounts for the time axis
def make_W(M, pop=None):
    """
    Row-normalised aggregation weights: (n_regions, n_counties), rows sum to 1.
    """
    W = jnp.asarray(M, dtype=jnp.float32)
    if pop is not None:
        W = W * jnp.asarray(pop, dtype=jnp.float32)[None, :]   # local population weighting
    return W / W.sum(axis=1, keepdims=True)

make_W(pol_pts_lo).shape

def prev_vaegp_spatiotemporal_lp_before_agg(
    dec_params,
    x_sph,
    x_tmmn,
    M_lo,
    M_hi,
    lo_rgn_idx, # low region index
    hi_rgn_idx, # High region index
    t_lo, # week index for each census row
    t_hi, # week index for each state row
    n_tst_lo, # number of tests for low regions
    n_tst_hi, # number of tests for high regions
    n_pos_lo, # number of positive cases for low regions
    x_pop = None, # population as vector
):
    # Instantiate decoder
    z_dim, h2_dim = dec_params["Dense_0"]["kernel"].shape # (384, 769)
    h1_dim, out_dim = dec_params["Dense_2"]["kernel"].shape #(1558,3077)
    params = {
        "input_dims" : out_dim,
        "h1_dims" : h1_dim,
        "h2_dims" : h2_dim
    }
    decoder = Decoder(params = params)
    # Generate MVN(0,1) distirbution
    z = numpyro.sample(
        "z",
        dist.Normal(jnp.zeros(z_dim), jnp.ones(z_dim))
    ) #(*,384)
    # Generate spatial field from trained decoder 
    vae_gp = numpyro.deterministic(
        "vae_gp",
        decoder.apply({"params" : dec_params}, z)
    ) #(*,3077)

    # Covariate coefficient priors
    mu_infz = numpyro.sample("mu_infz", dist.Normal(0,1)) # (,)
    #mu_infz = numpyro.sample("mu_infz", dist.Normal(-3.0, 1.0))    
    beta_sph = numpyro.sample("beta_sph", dist.Normal(0,1))
    beta_tmmn = numpyro.sample("beta_tmmn", dist.Normal(0,1))

    # Linear predictor at county leve : Static GP, weekly climate 
    logit_prev = mu_infz + beta_sph * x_sph + beta_tmmn * x_tmmn + vae_gp[None,:] #(274,3077) where vae_gp is of shape (1,3077) and gets broadcasted
    prev_county = jax.nn.sigmoid(logit_prev) #(274,3077)
    
    # Population weighting at county level
    W_lo = make_W(M_lo, x_pop) # (9,3077)
    W_hi = make_W(M_hi, x_pop) # (46,3077)
    prev_lo = prev_county @ W_lo.T # (274:n_weeks,9:n_regions)
    prev_hi = prev_county @ W_hi.T # (274:n_weeks,46:n_regions)
    prev = numpyro.deterministic("theta",jnp.concatenate([prev_lo,prev_hi], axis = 1)) #(274:n_weeks,55:n_regions)
    
    # Pick the (week, region) cell for every observation row
    t_all = jnp.concatenate([t_lo,t_hi]) #(14024,) <- 2466 + 11588
    r_all = jnp.concatenate([lo_rgn_idx, hi_rgn_idx]) #(14024,)
    # Numerical stability
    eps = 1e-6
    prev_expd = jnp.clip(prev[t_all,r_all],eps, 1 - eps) #(14024,)

    # Beta Binomial Parameters
    concentration = numpyro.sample("concentration", dist.Gamma(2,1))
    alpha = prev_expd * concentration
    beta = (1 - prev_expd) * concentration

    n_tst = jnp.concatenate([n_tst_lo, n_tst_hi]) #(14024,)
    # State positives not shown to the model : zero dummy plus mask
    n_pos = jnp.concatenate([n_pos_lo, jnp.zeros(len(t_hi))]).astype(jnp.float32) #(14024,)
    obs_mask = jnp.concatenate([jnp.ones(len(t_lo), dtype=bool), jnp.zeros(len(t_hi), dtype = bool)])
    
    with numpyro.handlers.mask(mask = obs_mask):
        n_pos_obs = numpyro.sample(
            "n_pos_obs",
            dist.BetaBinomial(total_count = n_tst, concentration1=alpha, concentration0=beta),
            obs = n_pos
        )
    return n_pos_obs


prior_predictive = Predictive(prev_vaegp_spatiotemporal_lp_before_agg, num_samples=100)
priors = prior_predictive(random.PRNGKey(0), **input_params)
priors.keys()

from numpyro.infer import init_to_value
init = init_to_value(values={"mu_infz": -3.0, "beta_sph": 0.0, "beta_tmmn": 0.0})
kernel = NUTS(prev_vaegp_spatiotemporal_lp_before_agg)
#kernel = NUTS(prev_vaegp_spatiotemporal_lp_before_agg, target_accept_prob=0.9, init_strategy=init)


# Train Model 
pred_key, sample_key, split_key = random.split(random.PRNGKey(0), 3)
mcmc = MCMC(
    kernel,
    num_warmup=5000,
    num_samples=10000
)
mcmc.run(
    sample_key, 
    **input_params
)

# Posterior samples 
pos_samples = mcmc.get_samples() 

theta = np.asarray(pos_samples["theta"]) # (draws, 274, 55)
theta_hi = theta[:, :, 9:] # (draws, 274, 46): predicted prevalence, every week and state
pred = theta_hi.mean(0)  # (274, 46)

# Observed state positivity on the same grid; weeks a state didn't report stay NaN
d = df_infz_state.assign(rate=lambda x: x.total_cases / x.total_specimens)
obs = d.pivot(index="t_idx", columns="r_idx", values="rate").reindex(index=range(274), columns=range(9, 55)).values
tst = d.pivot(index="t_idx", columns="r_idx", values="total_specimens").reindex(index=range(274), columns=range(9, 55)).fillna(0).values

ok = ~np.isnan(obs)
for_week = []
for t in range(274):
    m = ok[t]
    if m.sum() < 5: 
        for_week.append((t, np.nan, np.nan)); continue
    err = np.average(np.abs(pred[t, m] - obs[t, m]), weights=tst[t, m])
    corr = np.corrcoef(pred[t, m], obs[t, m])[0, 1]
    for_week.append((t, err, corr))
per_week = pd.DataFrame(for_week, columns=["t_idx", "wmae", "corr"])

per_state = [np.corrcoef(pred[ok[:, j], j], obs[ok[:, j], j])[0, 1] for j in range(46)]

pooled_obs = np.nansum(obs * tst, axis=0) / tst.sum(axis=0)         # (46,) test-weighted observed rate
pooled_pred = np.nansum(np.where(ok, pred, 0) * tst, axis=0) / tst.sum(axis=0)

def eval_grid(df, theta_slice, col_range, min_regions):
    """df: flu dataframe with t_idx, r_idx, total_cases, total_specimens
       theta_slice: (draws, n_weeks, n_regions) posterior prevalence
       col_range: r_idx values for the columns, e.g. range(9) or range(9, 55)"""
    n_weeks = theta_slice.shape[1] # 274
    pred = theta_slice.mean(0) # (274, n_regions)

    # Actual prevalence 
    d = df.assign(rate=lambda x: x.total_cases / x.total_specimens)
    grid = lambda col: d.pivot(index="t_idx", columns="r_idx", values=col).reindex(
        index=range(n_weeks), columns=col_range).values
    # Actual weekly prevalence in each row for all regions
    obs = grid("rate") #(274,n_regions)
    # Number of weekly specimens in each row for all regions 
    tst = np.nan_to_num(grid("total_specimens")) #(274,n_regions)
    # Binary matrix
    ok = ~np.isnan(obs) # (274,n_regions)

    rows = []
    # Loop through each week
    for t in range(n_weeks):
        m = ok[t]
        if m.sum() < min_regions:
            rows.append((t, np.nan, np.nan)); continue
        err = np.average(np.abs(pred[t, m] - obs[t, m]), weights=tst[t, m])
        corr = np.corrcoef(pred[t, m], obs[t, m])[0, 1]
        rows.append((t, err, corr))
    per_week = pd.DataFrame(rows, columns=["t_idx", "wmae", "corr"])

    per_region = [np.corrcoef(pred[ok[:, j], j], obs[ok[:, j], j])[0, 1]
                  for j in range(pred.shape[1])]                         # correlation over time

    pooled_obs = np.nansum(obs * tst, axis=0) / tst.sum(axis=0)
    pooled_pred = np.nansum(np.where(ok, pred, 0) * tst, axis=0) / tst.sum(axis=0)
    return pred, obs, tst, per_week, per_region, pooled_obs, pooled_pred

theta = np.asarray(pos_samples["theta"])                                     # (draws, 274, 55)

# Census: 9 regions, used in fitting
res_lo = eval_grid(df_infz_census, theta[:, :, :9], range(9), min_regions=5)
# State: 46 regions, held out
res_hi = eval_grid(df_infz_state, theta[:, :, 9:], range(9, 55), min_regions=5)

act_lo, act_hi = res_lo[0], res_hi[0]
pred_lo, pred_hi = res_lo[1], res_hi[1]

act = jnp.concatenate([act_lo, act_hi],axis = 1) #(274,55)
pred = jnp.concatenate([pred_lo, pred_hi], axis = 1) #(274,55)

import plotly.graph_objects as go 
from plotly.subplots import make_subplots

def plot_true_preds_prev(act,pred,t_idx):
    act = act[t_idx, :] ; pred = pred[t_idx,:]
    fig = make_subplots()
    fig.add_trace(go.Bar(
        x = np.arange(len(act)), y = act,
        name = "actual", marker_color  = "blue", 
        opacity = 0.6, offsetgroup=1
    ))
    fig.add_trace(go.Bar(
        x = np.arange(len(pred)), y = pred, 
        name = "preds", marker_color = "orange", 
        opacity = 0.6, offsetgroup=2
    ))
    fig.update_layout(title_text = "Comparison between actual and predicted prevalence", barmode = "group")
    fig.show()

plot_true_preds_prev(act,pred,t_idx = 90)
