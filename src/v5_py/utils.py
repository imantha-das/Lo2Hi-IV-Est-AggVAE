import jax 
import jax.numpy as jnp 
import jax.random as random 
from jaxtyping import Float, Array 
import pandas as pd
from shapely import Point 

def euclid_dist(x1:Float[Array, "* 2"], x2:Float[Array,"* 2"]):
  """
  Compute Eucledian Distance
  d = sqrt(
    (x2 - x1)^2 + (y2 - y1)^2
  )
  Inputs :
    - x1 : (*,2)
    - x2 : (*,2)
  """

  x = x1[:,0] - jnp.expand_dims(x2[:,0],axis = 1)
  y = x1[:,1] - jnp.expand_dims(x2[:,1],axis = 1)
  d = jnp.sqrt(x**2 + y **2)
  return d 

def exp_sq_kernel(x,z,var,length,noise,jitter =1.0e-4):
    """
    Exponential Square Kernel
    - x : Lat lon as 2D vector [n_pts, 2]
    - z : lat lon as 2D vector [n_pts, 2] (this is the same x here)
    """
    dist:Float[Array, "n_grid_pts n_grid_pts"] = euclid_dist(x,z) #e.g (2618,2618)
    deltaXsq:Float[Array, "n_grid_pts n_grid_pts"] = jnp.power(dist / length, 2.0) # e.g (2618,2618)
    k:Float[Array, "n_grid_pts n_grid_pts"] = var * jnp.exp(-0.5 * deltaXsq) # e.g (2618,2618)
    k += (noise + jitter) * jnp.eye(x.shape[0]) # e.g (2618,2618)
    return k

def compute_pts_in_polys(coords,df_reg):
    """
    Computes if a point (county level grid) fall on census/state level polygon.
    Params
        - coords : county centroid as lat/lon values 
        - df_reg : geopandas census or state level regions dataframe
    Out
        - pol_pts : (n_regs, n_pts) jax array containing 1/0 of point falls
        on census / state polygon
        - pt_which_pol : (n_pts,) jax array containing a regions id (0:n_regions)
        States what region each point belongs to
    """
    uniq_regs = df_reg.region.unique()
    df_reg["reg_id"] = range(0, len(uniq_regs)) 

    n_pts,_ = coords.shape
    n_pols = len(uniq_regs)
    pol_pts = jnp.zeros(shape = (n_pols,n_pts))
    pt_which_pol = jnp.zeros(shape = (n_pts,))
    for reg in uniq_regs:
        df_flt = df_reg[df_reg.region == reg]
        reg_id = int(df_flt["reg_id"].values[0])
        geoms = df_flt.geometry 
        for i_pt in range(n_pts):
            pt = Point(coords.iloc[i_pt])
            for pol in geoms:
                if pol.contains(pt):
                    pol_pts = pol_pts.at[reg_id, i_pt].set(1) #(n_regs, n_pts)
                    pt_which_pol = pt_which_pol.at[i_pt].set(reg_id) #(n_pts,)
    return pol_pts, pt_which_pol

def get_date_from_week(df):
    # %G matches the ISO year, %V matches the ISO Week Number 
    # '-1' sets it to Monday of that week
    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-W" + df["week"].astype(str) + "-1",
        format = "%G-W%V-%u"
    )
    return df

def M_g(
  M:Float[Array, "n_regions n_grid_pts"],
  g:Float[Array, "n_grid_pts"],
  pop = None,
  glb = True
  ):
    """ 
    Used to aggregated values per resion
    - M : Matrix with binary entries $m_{ij}, $ showing whether point $j$ is in polygon $i$
    - g : Is a vector of GP draws over the grid
    - matmul(M,g) gives a vector sum over each polygon
    - Including pop global normalization
    """
    M = jnp.array(M) #e.g (9, 2618) for lo
    g = jnp.array(g).T #e.g (2618,) 
    if pop is not None:
      pop = jnp.array(pop)
      if glb: # weight gp by the national population
        w = pop / jnp.sum(pop) 
        if g.ndim == 1: # if g doesnt have sample dimension (just a single sample)
          g = g * w 
        else: # if g has a batch dimension
          g = g * w[:, None]
      else: # weight gp by within each region pop (within each region normalisation)
        # regional population total
        regional_pop = M @ pop
        # normalise weights within each region, w_ij = pop_j / sum_k(pop_k * M_ik)
        w = pop[None,:] / regional_pop[:, None] # (n_regions, n_pts)
        # Weighted average per region
        return jnp.sum(M * w * g[None, :], axis = 1) # (n_regions,)
    Mg:Float[Array, "n_regions n_samples"] = jnp.matmul(M,g) #e.g (9,) for lo
    return Mg


def prev_vaegp_spatiotemporal_lp_before_agg(
    dec_params,
    x_sph,          # (n_weeks, 3077) standardised specific humidity
    x_tmmn,         # (n_weeks, 3077) standardised minimum temperature
    M_lo,           # (9, 3077) census membership
    M_hi,           # (46, 3077) state membership
    lo_rgn_idx,     # (n_lo_obs,) census index, 0..8
    hi_rgn_idx,     # (n_hi_obs,) state index, 9..54
    t_lo,           # (n_lo_obs,) week index of each census row
    t_hi,           # (n_hi_obs,) week index of each state row
    n_tst_lo,       # (n_lo_obs,) tests, census
    n_tst_hi,       # (n_hi_obs,) tests, state
    n_pos_lo,       # (n_lo_obs,) positives, census
    x_pop=None,     # (3077,) county population; None gives a plain county mean
    gp_scale=1.0,   # multiply the decoder output back to the GP scale
):
    # Decoder
    z_dim, h2_dim = dec_params["Dense_0"]["kernel"].shape     # (384, 769)
    h1_dim, out_dim = dec_params["Dense_2"]["kernel"].shape   # (1538, 3077)
    decoder = Decoder(params={"input_dims": out_dim, "h1_dims": h1_dim, "h2_dims": h2_dim})

    z = numpyro.sample("z", dist.Normal(jnp.zeros(z_dim), jnp.ones(z_dim)))   # (384,)
    vae_gp = numpyro.deterministic(
        "vae_gp", gp_scale * decoder.apply({"params": dec_params}, z)
    )                                                                          # (3077,) static

    # Coefficients
    mu_infz = numpyro.sample("mu_infz", dist.Normal(0, 1))
    beta_sph = numpyro.sample("beta_sph", dist.Normal(0, 1))
    beta_tmmn = numpyro.sample("beta_tmmn", dist.Normal(0, 1))

    # Linear predictor at county level: static GP, weekly climate
    logit_prev = (
        mu_infz
        + beta_sph * x_sph             # (n_weeks, 3077)
        + beta_tmmn * x_tmmn           # (n_weeks, 3077)
        + vae_gp[None, :]              # (1, 3077), broadcast over weeks
    )                                  # (n_weeks, 3077)

    # Sigmoid per county, then aggregate each week with the same weights
    prev_county = jax.nn.sigmoid(logit_prev)
    W_lo, W_hi = make_W(M_lo, x_pop), make_W(M_hi, x_pop)
    prev_lo = prev_county @ W_lo.T                            # (n_weeks, 9)
    prev_hi = prev_county @ W_hi.T                            # (n_weeks, 46)
    prev = numpyro.deterministic("theta", jnp.concatenate([prev_lo, prev_hi], axis=1))  # (n_weeks, 55)

    # Pick the (week, region) cell for every observation row
    t_all = jnp.concatenate([t_lo, t_hi])
    r_all = jnp.concatenate([lo_rgn_idx, hi_rgn_idx])
    prev_expd = jnp.clip(prev[t_all, r_all], 1e-6, 1 - 1e-6)

    # Beta-Binomial
    concentration = numpyro.sample("concentration", dist.Gamma(2, 1))
    alpha = prev_expd * concentration
    beta = (1 - prev_expd) * concentration

    # State positives are never shown to the model: zero dummy plus a mask (no NaN in obs)
    n_tst = jnp.concatenate([n_tst_lo, n_tst_hi])
    n_pos = jnp.concatenate([n_pos_lo, jnp.zeros(len(t_hi))]).astype(jnp.float32)
    obs_mask = jnp.concatenate([jnp.ones(len(t_lo), dtype=bool), jnp.zeros(len(t_hi), dtype=bool)])

    with numpyro.handlers.mask(mask=obs_mask):
        n_pos_obs = numpyro.sample(
            "n_pos_obs",
            dist.BetaBinomial(total_count=n_tst, concentration1=alpha, concentration0=beta),
            obs=n_pos,
        )
    return n_pos_obs
