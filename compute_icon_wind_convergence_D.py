#!/usr/bin/env python3
"""
compute_icon_surface_convergence_daily_D.py

Daily fractal-dimension analysis for ICON model surface convergence only.

What it does:
- Reads all NetCDF files in a folder
- Uses uas/vas to compute horizontal surface convergence only:
      convergence = max(-(du/dx + dv/dy), 0)
- Groups hourly timeslices by day
- For each day:
    * Pass 1: pooled histogram + bounding box across all timeslices
    * Find pooled percentile threshold (default 99.7th percentile)
    * Pass 2: build pooled binary mask on a common reference grid
    * Compute organization indices
    * Fit log10(L_obs) vs log10(L_theor) over x-range [4.3, 5.25]
    * Save:
        - binary mask plot
        - fit plot
- For the month:
    * Save D vs time plot with error bars, mean line, ±1 std shading
    * Save R^2 vs time plot with error bars, mean line, ±1 std shading
    * Print mean and std to terminal

Requirements:
- xarray
- netCDF4 or h5netcdf
- numpy
- matplotlib
- tqdm
- organization_indices.py in same folder
- scikit-image if organization_indices.py requires it
"""

import os
import glob
import math
import argparse
import warnings
import datetime
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm

import organization_indices as orgidx


# ---------- defaults ----------
DEFAULT_INPUT_DIR = "/Users/adityakulkarni/Documents/MPhys /MphysAditya/historic/ITCZ/selected"
TARGET_RES_M = 10000.0
DEFAULT_HIST_BINS = 2000
HIST_RANGE_MAX = 1e-2
DEFAULT_PERCENTILE = 99.7
DEFAULT_NWORKERS = max(1, min(12, (os.cpu_count() or 4) - 1))
DEFAULT_FIT_XMIN = 4.3
DEFAULT_FIT_XMAX = 5.25
DEFAULT_BOOTSTRAP = 300


# ---------- helpers ----------
def project_plate_carree_meters(lon2d, lat2d):
    mean_lat = np.nanmean(lat2d)
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(mean_lat))
    meters_per_deg_lat = 110574.0
    x = (lon2d - np.nanmean(lon2d)) * meters_per_deg_lon
    y = (lat2d - np.nanmean(lat2d)) * meters_per_deg_lat
    return x, y


def open_icon_dataset(fname):
    try:
        return xr.open_dataset(fname, decode_times=True, engine="netcdf4")
    except Exception:
        return xr.open_dataset(fname, decode_times=True, engine="h5netcdf")


def get_time_indices_for_file(fname):
    with open_icon_dataset(fname) as ds:
        if "time" in ds.dims:
            return list(range(ds.sizes["time"]))
        return [None]


def get_daily_groups(input_dir):
    files = sorted(glob.glob(os.path.join(input_dir, "*.nc")))
    if not files:
        raise SystemExit(f"No .nc files found in {input_dir}")

    items_by_day = defaultdict(list)

    for fname in files:
        try:
            with open_icon_dataset(fname) as ds:
                if "time" not in ds.coords:
                    warnings.warn(f"No time coordinate in {fname}; skipping")
                    continue

                nt = ds.sizes.get("time", 1)
                for tidx in range(nt):
                    try:
                        tval = ds["time"].isel(time=tidx).values
                        dt = np.datetime64(tval).astype("datetime64[s]")
                        day = str(dt)[:10].replace("-", "")
                        items_by_day[day].append((fname, tidx))
                    except Exception as e:
                        warnings.warn(f"Could not parse time in {fname} index {tidx}: {e}")
        except Exception as e:
            warnings.warn(f"Skipping file {fname}: {e}")

    if not items_by_day:
        raise SystemExit("No day groups could be created from the ICON files.")

    return dict(sorted(items_by_day.items()))


def load_icon_surface_wind_slice(item):
    """
    item = (fname, tidx)
    returns: uas2d, vas2d, Lat2, Lon2, day_string
    """
    fname, tidx = item
    with open_icon_dataset(fname) as ds:
        if "uas" not in ds.variables or "vas" not in ds.variables:
            raise ValueError(f"uas/vas not found in {fname}")

        uas = ds["uas"]
        vas = ds["vas"]

        if "time" in uas.dims:
            u = uas.isel(time=tidx)
            v = vas.isel(time=tidx)
        else:
            u = uas
            v = vas

        if "height" in u.dims:
            u = u.isel(height=0)
        if "height" in v.dims:
            v = v.isel(height=0)

        lat = ds["lat"].values if "lat" in ds.coords else None
        lon = ds["lon"].values if "lon" in ds.coords else None
        if lat is None or lon is None:
            raise ValueError(f"lat/lon not found in {fname}")

        if lat.ndim == 1 and lon.ndim == 1:
            Lon2, Lat2 = np.meshgrid(lon, lat)
        else:
            Lon2, Lat2 = lon, lat

        day = None
        if "time" in ds.coords:
            try:
                tval = ds["time"].isel(time=tidx).values
                day = str(np.datetime64(tval).astype("datetime64[s]"))[:10].replace("-", "")
            except Exception:
                day = None

        u2 = np.asarray(u.values, dtype=float)
        v2 = np.asarray(v.values, dtype=float)

        fv_u = u.attrs.get("_FillValue", None)
        fv_v = v.attrs.get("_FillValue", None)
        if fv_u is not None:
            u2 = np.where(u2 == fv_u, np.nan, u2)
        if fv_v is not None:
            v2 = np.where(v2 == fv_v, np.nan, v2)

        return u2, v2, Lat2, Lon2, day


def compute_surface_convergence(u2d, v2d, lon2d, lat2d):
    """
    convergence only:
        conv = max(-(du/dx + dv/dy), 0)
    """
    Xg, Yg = project_plate_carree_meters(lon2d, lat2d)
    x_coords = Xg[0, :]
    y_coords = Yg[:, 0]

    dudx = np.gradient(u2d, x_coords, axis=1)
    dvdy = np.gradient(v2d, y_coords, axis=0)
    div = dudx + dvdy
    conv = -div
    conv = np.where(np.isfinite(conv), conv, np.nan)
    conv = np.maximum(conv, 0.0)
    return conv


# ---------- pass 1 workers ----------
def timeslice_stats_for_pass1(item, target_res_m, hist_min, hist_max, hist_bins):
    try:
        u2, v2, Lat2, Lon2, _ = load_icon_surface_wind_slice(item)
    except Exception as e:
        warnings.warn(f"Pass1 read failed for {item}: {e}")
        return None

    try:
        conv = compute_surface_convergence(u2, v2, Lon2, Lat2)
    except Exception as e:
        warnings.warn(f"Convergence calc failed for {item}: {e}")
        return None

    Xg, Yg = project_plate_carree_meters(Lon2, Lat2)
    Xf = Xg.ravel()
    Yf = Yg.ravel()
    Pf = conv.ravel()

    valid = np.isfinite(Pf)
    if not np.any(valid):
        return None

    Xf = Xf[valid]
    Yf = Yf[valid]
    Pf = Pf[valid]

    positive = Pf > 0
    if not np.any(positive):
        return None

    Xf = Xf[positive]
    Yf = Yf[positive]
    Pf = Pf[positive]

    xmin = Xf.min()
    xmax = Xf.max()
    ymin = Yf.min()
    ymax = Yf.max()

    x0 = math.floor(xmin / target_res_m) * target_res_m
    y0 = math.floor(ymin / target_res_m) * target_res_m
    ix = np.floor((Xf - x0) / target_res_m).astype(int)
    iy = np.floor((Yf - y0) / target_res_m).astype(int)
    nx = int(ix.max() - ix.min() + 1)
    ny = int(iy.max() - iy.min() + 1)

    this_xmin = x0
    this_xmax = x0 + nx * target_res_m
    this_ymin = y0
    this_ymax = y0 + ny * target_res_m

    vmax = np.nanmax(Pf)
    hist_max_local = max(hist_max, vmax * 1.1) if np.isfinite(vmax) else hist_max
    if hist_max_local > hist_max:
        bins_local = np.linspace(hist_min, hist_max_local, len(hist_bins))
    else:
        bins_local = hist_bins

    v_clip = np.clip(Pf, hist_min, bins_local[-1] - 1e-15)
    counts, _ = np.histogram(v_clip, bins=bins_local)

    return (this_xmin, this_xmax, this_ymin, this_ymax, counts, int(Pf.size))


# ---------- pass 2 workers ----------
def timeslice_chunk_pool_to_local_binary(items, target_res_m, ref_x0, ref_y0, ref_nx, ref_ny, threshold):
    local = np.zeros((ref_ny, ref_nx), dtype=np.uint8)

    for item in items:
        try:
            u2, v2, Lat2, Lon2, _ = load_icon_surface_wind_slice(item)
            conv = compute_surface_convergence(u2, v2, Lon2, Lat2)
        except Exception:
            continue

        Xg, Yg = project_plate_carree_meters(Lon2, Lat2)
        Xf = Xg.ravel()
        Yf = Yg.ravel()
        Pf = conv.ravel()

        valid = np.isfinite(Pf)
        if not np.any(valid):
            continue

        Xf = Xf[valid]
        Yf = Yf[valid]
        Pf = Pf[valid]

        ix = np.floor((Xf - ref_x0) / target_res_m).astype(int)
        iy = np.floor((Yf - ref_y0) / target_res_m).astype(int)

        inside = (ix >= 0) & (ix < ref_nx) & (iy >= 0) & (iy < ref_ny)
        if not np.any(inside):
            continue

        ix = ix[inside]
        iy = iy[inside]
        vals = Pf[inside]

        pos = np.isfinite(vals) & (vals > threshold)
        if not np.any(pos):
            continue

        ixp = ix[pos]
        iyp = iy[pos]
        lin = iyp * ref_nx + ixp
        uniq = np.unique(lin)

        local_flat = local.ravel()
        local_flat[uniq] = 1

    return local


# ---------- fitting helpers ----------
def compute_fit_and_stats(L_theor, L_obs, fit_xmin, fit_xmax, n_bootstrap=300, rng_seed=1234):
    logL_theor = np.log10(L_theor)
    logL_obs = np.log10(L_obs)

    mask = (
        np.isfinite(logL_theor) &
        np.isfinite(logL_obs) &
        (L_obs > 0) &
        (logL_theor >= fit_xmin) &
        (logL_theor <= fit_xmax)
    )

    x = logL_theor[mask]
    y = logL_obs[mask]

    fit_method = "range"
    if x.size < 3:
        n = len(L_theor)
        i0 = max(1, int(0.05 * n))
        i1 = min(n - 2, int(0.75 * n))
        ix = np.arange(i0, i1 + 1)
        x = np.log10(L_theor[ix])
        y = np.log10(L_obs[ix])
        valid = np.isfinite(x) & np.isfinite(y) & (y > 0)
        x = x[valid]
        y = y[valid]
        fit_method = "fallback_indices"

    if x.size < 3:
        return None

    slope, intercept = np.polyfit(x, y, 1)
    ypred = slope * x + intercept

    ss_res = np.sum((y - ypred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    D = 2.0 * slope

    # classical slope stderr -> D stderr
    if x.size > 2:
        sigma2 = ss_res / (x.size - 2)
        Sxx = np.sum((x - np.mean(x)) ** 2)
        se_slope = math.sqrt(sigma2 / Sxx) if (Sxx > 0 and sigma2 >= 0) else np.nan
        D_std = 2.0 * se_slope
    else:
        D_std = np.nan

    # bootstrap for both D and R2 uncertainty
    rng = np.random.default_rng(rng_seed)
    D_boot = []
    R2_boot = []
    if x.size >= 3 and n_bootstrap > 0:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, x.size, x.size)
            xb = x[idx]
            yb = y[idx]
            if np.unique(xb).size < 2:
                continue
            try:
                sb, ib = np.polyfit(xb, yb, 1)
                ypb = sb * xb + ib
                ssr = np.sum((yb - ypb) ** 2)
                sst = np.sum((yb - np.mean(yb)) ** 2)
                r2b = 1 - ssr / sst if sst != 0 else np.nan
                D_boot.append(2.0 * sb)
                R2_boot.append(r2b)
            except Exception:
                continue

    D_boot_std = float(np.nanstd(D_boot, ddof=1)) if len(D_boot) >= 2 else np.nan
    R2_std = float(np.nanstd(R2_boot, ddof=1)) if len(R2_boot) >= 2 else np.nan

    return {
        "x": x,
        "y": y,
        "slope": float(slope),
        "intercept": float(intercept),
        "D": float(D),
        "D_std": float(D_std),
        "D_boot_std": float(D_boot_std),
        "R2": float(r2),
        "R2_std": float(R2_std),
        "fit_method": fit_method,
        "n_fit_points": int(x.size),
    }


# ---------- plotting ----------
def save_daily_mask_plot(mask, day, outdir, threshold):
    plt.figure(figsize=(7, 6))
    plt.imshow(mask, origin="lower", aspect="auto")
    plt.colorbar(label="Binary mask")
    plt.title(f"ICON surface convergence binary mask — {day}\nthreshold={threshold:.4e}")
    plt.xlabel("Grid x")
    plt.ylabel("Grid y")
    plt.tight_layout()
    outpath = os.path.join(outdir, f"binary_mask_{day}.png")
    plt.savefig(outpath, dpi=180)
    plt.close()


def save_daily_fit_plot(L_theor, L_obs, fitres, day, outdir, fit_xmin, fit_xmax):
    x_all = np.log10(L_theor)
    y_all = np.log10(L_obs)

    plt.figure(figsize=(7, 6))
    plt.scatter(x_all, y_all, s=28, alpha=0.65)
    plt.scatter(
        fitres["x"], fitres["y"],
        s=38, facecolors="none", edgecolors="red"
    )

    xf = np.linspace(fit_xmin, fit_xmax, 200)
    yf = fitres["slope"] * xf + fitres["intercept"]
    plt.plot(
        xf, yf, lw=2.5,
        label=f"Fit: D={fitres['D']:.3f}, R²={fitres['R2']:.3f}"
    )

    plt.xlabel("log10(L_theor)")
    plt.ylabel("log10(L_obs)")
    plt.title(f"ICON surface convergence — {day}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    outpath = os.path.join(outdir, f"logL_fit_{day}.png")
    plt.savefig(outpath, dpi=180)
    plt.close()


def save_monthly_timeseries(
    dates, values, errors, ylabel, title, outpath, mean_label, series_label
):
    valid = np.isfinite(values)
    if not np.any(valid):
        return

    d_valid = np.array(dates)[valid]
    v_valid = np.array(values, dtype=float)[valid]
    e_valid = np.array(errors, dtype=float)[valid]

    meanv = float(np.nanmean(v_valid))
    stdv = float(np.nanstd(v_valid, ddof=0))

    plt.figure(figsize=(12, 5))
    ax = plt.gca()

    finite_err = np.isfinite(e_valid)
    if np.any(finite_err):
        ax.errorbar(
            d_valid, v_valid, yerr=e_valid,
            fmt="o-", ms=5, capsize=3, label=series_label
        )
    else:
        ax.plot(d_valid, v_valid, "o-", ms=5, label=series_label)

    ax.axhline(meanv, linestyle="--", linewidth=1.6, label=f"{mean_label} = {meanv:.4f}")
    ax.fill_between(d_valid, meanv - stdv, meanv + stdv, alpha=0.18, label=f"±1 std = {stdv:.4f}")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=30)
    ax.set_xlabel("Day")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()


# ---------- per-day driver ----------
def process_one_day(day, items_day, args):
    hist_min = 0.0
    hist_max = HIST_RANGE_MAX
    hist_bins = np.linspace(hist_min, hist_max, args.hist_bins + 1)

    aggregate_counts = np.zeros(len(hist_bins) - 1, dtype=np.int64)
    xmin_all = np.inf
    ymin_all = np.inf
    xmax_all = -np.inf
    ymax_all = -np.inf
    tot_cells = 0

    with ProcessPoolExecutor(max_workers=args.nworkers) as exe:
        futures = {
            exe.submit(
                timeslice_stats_for_pass1,
                item,
                TARGET_RES_M,
                hist_min,
                hist_max,
                hist_bins,
            ): item
            for item in items_day
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Pass1 {day}"):
            try:
                res = fut.result()
            except Exception:
                continue

            if res is None:
                continue

            this_xmin, this_xmax, this_ymin, this_ymax, counts, nvals = res
            xmin_all = min(xmin_all, this_xmin)
            xmax_all = max(xmax_all, this_xmax)
            ymin_all = min(ymin_all, this_ymin)
            ymax_all = max(ymax_all, this_ymax)

            if counts.shape[0] != aggregate_counts.shape[0]:
                if counts.shape[0] > aggregate_counts.shape[0]:
                    counts = counts[:aggregate_counts.shape[0]]
                else:
                    counts = np.pad(
                        counts,
                        (0, aggregate_counts.shape[0] - counts.shape[0]),
                        mode="constant",
                    )

            aggregate_counts += counts
            tot_cells += nvals

    if tot_cells == 0:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "R2": np.nan,
            "R2_std": np.nan,
            "threshold": np.nan,
            "n_positive_cells": 0,
            "reason": "no_valid_convergence"
        }

    cum = np.cumsum(aggregate_counts)
    total = int(cum[-1])
    pct_cut_idx = np.searchsorted(cum, (args.percentile / 100.0) * total)
    if pct_cut_idx >= len(hist_bins) - 1:
        threshold = hist_bins[-1]
    else:
        threshold = 0.5 * (hist_bins[pct_cut_idx] + hist_bins[min(pct_cut_idx + 1, len(hist_bins) - 1)])

    ref_x0 = math.floor(xmin_all / TARGET_RES_M) * TARGET_RES_M
    ref_y0 = math.floor(ymin_all / TARGET_RES_M) * TARGET_RES_M
    ref_xmax = math.ceil(xmax_all / TARGET_RES_M) * TARGET_RES_M
    ref_ymax = math.ceil(ymax_all / TARGET_RES_M) * TARGET_RES_M
    ref_nx = int(round((ref_xmax - ref_x0) / TARGET_RES_M))
    ref_ny = int(round((ref_ymax - ref_y0) / TARGET_RES_M))

    if ref_nx <= 0 or ref_ny <= 0 or ref_nx * ref_ny > 200_000_000:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "R2": np.nan,
            "R2_std": np.nan,
            "threshold": threshold,
            "n_positive_cells": 0,
            "reason": f"invalid_ref_grid nx={ref_nx} ny={ref_ny}"
        }

    pooled_binary = np.zeros((ref_ny, ref_nx), dtype=np.uint8)
    chunks = [items_day[i::args.nworkers] for i in range(args.nworkers)]

    with ProcessPoolExecutor(max_workers=args.nworkers) as exe:
        futures = []
        for chunk in chunks:
            if chunk:
                futures.append(
                    exe.submit(
                        timeslice_chunk_pool_to_local_binary,
                        chunk,
                        TARGET_RES_M,
                        ref_x0,
                        ref_y0,
                        ref_nx,
                        ref_ny,
                        threshold,
                    )
                )

        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Pass2 {day}"):
            try:
                local = fut.result()
            except Exception:
                continue
            pooled_binary |= local

    npos = int(pooled_binary.sum())
    if npos < 3:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "R2": np.nan,
            "R2_std": np.nan,
            "threshold": threshold,
            "n_positive_cells": npos,
            "reason": "too_few_positive_cells"
        }

    dxy = TARGET_RES_M
    rmax = min((ref_nx - 1) * dxy, (ref_ny - 1) * dxy) / 2.0
    if rmax <= dxy:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "R2": np.nan,
            "R2_std": np.nan,
            "threshold": threshold,
            "n_positive_cells": npos,
            "reason": "rmax_too_small"
        }

    bins = np.arange(dxy, rmax + dxy, 2*dxy)
    params = {
        "dxy": float(dxy),
        "cnv_idx": pooled_binary,
        "rmax": float(rmax),
        "bins": bins,
        "periodic_BCs": False,
        "periodic_zonal": False,
        "clustering_algo": False,
        "binomial_continuous": False,
        "binomial_discrete": True,
        "edge_mode": "besag",
    }

    try:
        res = orgidx._compute_organization_indices(params)
    except Exception as e:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "R2": np.nan,
            "R2_std": np.nan,
            "threshold": threshold,
            "n_positive_cells": npos,
            "reason": f"organization_indices_failed: {e}"
        }

    L_theor = res["Besag_theor"] * rmax
    L_obs = res["Besag_obs"] * rmax

    fitres = compute_fit_and_stats(
        L_theor=L_theor,
        L_obs=L_obs,
        fit_xmin=args.fit_xmin,
        fit_xmax=args.fit_xmax,
        n_bootstrap=args.bootstrap,
        rng_seed=1234 + int(day[-2:]) if day.isdigit() else 1234,
    )

    if fitres is None:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "R2": np.nan,
            "R2_std": np.nan,
            "threshold": threshold,
            "n_positive_cells": npos,
            "reason": "too_few_fit_points"
        }

    save_daily_mask_plot(pooled_binary, day, args.output_dir, threshold)
    save_daily_fit_plot(L_theor, L_obs, fitres, day, args.output_dir, args.fit_xmin, args.fit_xmax)

    return {
        "day": day,
        "D_estimate": fitres["D"],
        "D_std": fitres["D_boot_std"] if np.isfinite(fitres["D_boot_std"]) else fitres["D_std"],
        "R2": fitres["R2"],
        "R2_std": fitres["R2_std"],
        "threshold": float(threshold),
        "n_positive_cells": int(npos),
        "fit_method": fitres["fit_method"],
        "n_fit_points": fitres["n_fit_points"],
        "slope": fitres["slope"],
    }


# ---------- main ----------
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    items_by_day = get_daily_groups(args.input_dir)
    days = sorted(items_by_day.keys())

    print(f"Found {len(days)} days in {args.input_dir}")
    print(f"Output directory: {args.output_dir}")

    day_results = []
    for day in tqdm(days, desc="Days"):
        res = process_one_day(day, items_by_day[day], args)
        day_results.append(res)
        print(
            f"{day}: "
            f"D={res.get('D_estimate')}, "
            f"D_std={res.get('D_std')}, "
            f"R2={res.get('R2')}, "
            f"R2_std={res.get('R2_std')}, "
            f"threshold={res.get('threshold')}, "
            f"npos={res.get('n_positive_cells')}"
        )

    # monthly summaries
    dates = []
    Dvals = []
    Derrs = []
    R2vals = []
    R2errs = []

    for r in day_results:
        try:
            dates.append(datetime.datetime.strptime(r["day"], "%Y%m%d"))
        except Exception:
            continue
        Dvals.append(r.get("D_estimate", np.nan))
        Derrs.append(r.get("D_std", np.nan))
        R2vals.append(r.get("R2", np.nan))
        R2errs.append(r.get("R2_std", np.nan))

    dates = np.array(dates)
    Dvals = np.array(Dvals, dtype=float)
    Derrs = np.array(Derrs, dtype=float)
    R2vals = np.array(R2vals, dtype=float)
    R2errs = np.array(R2errs, dtype=float)

    if len(dates) > 0:
        save_monthly_timeseries(
            dates=dates,
            values=Dvals,
            errors=Derrs,
            ylabel="Fractal dimension D",
            title="ICON surface convergence: daily D",
            outpath=os.path.join(args.output_dir, "daily_D_timeseries.png"),
            mean_label="Mean D",
            series_label="Daily D",
        )

        save_monthly_timeseries(
            dates=dates,
            values=R2vals,
            errors=R2errs,
            ylabel="R²",
            title="ICON surface convergence: daily R²",
            outpath=os.path.join(args.output_dir, "daily_R2_timeseries.png"),
            mean_label="Mean R²",
            series_label="Daily R²",
        )

    valid_D = np.isfinite(Dvals)
    valid_R2 = np.isfinite(R2vals)

    mean_D = float(np.nanmean(Dvals)) if np.any(valid_D) else float("nan")
    std_D = float(np.nanstd(Dvals, ddof=0)) if np.any(valid_D) else float("nan")
    mean_R2 = float(np.nanmean(R2vals)) if np.any(valid_R2) else float("nan")
    std_R2 = float(np.nanstd(R2vals, ddof=0)) if np.any(valid_R2) else float("nan")

    print("\nSUMMARY")
    print(f"Days processed: {len(day_results)}")
    print(f"Valid D days: {int(np.sum(valid_D))}")
    print(f"Mean D: {mean_D}")
    print(f"Std D:  {std_D}")
    print(f"Valid R² days: {int(np.sum(valid_R2))}")
    print(f"Mean R²: {mean_R2}")
    print(f"Std R²:  {std_R2}")

    print("\nPer-day detail:")
    for r in day_results:
        print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ICON surface convergence-only daily fractal-dimension analysis"
    )
    parser.add_argument("--input_dir", type=str, default=DEFAULT_INPUT_DIR,
                        help="Folder containing ICON .nc files")
    parser.add_argument("--output_dir", type=str, default="icon_surface_convergence_outputs",
                        help="Folder where plots will be written")
    parser.add_argument("--hist_bins", type=int, default=DEFAULT_HIST_BINS)
    parser.add_argument("--percentile", type=float, default=DEFAULT_PERCENTILE,
                        help="Pooled percentile threshold, default 99.7")
    parser.add_argument("--nworkers", type=int, default=DEFAULT_NWORKERS)
    parser.add_argument("--fit_xmin", type=float, default=DEFAULT_FIT_XMIN,
                        help="Minimum x = log10(L_theor) for fit")
    parser.add_argument("--fit_xmax", type=float, default=DEFAULT_FIT_XMAX,
                        help="Maximum x = log10(L_theor) for fit")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP,
                        help="Bootstrap resamples for D and R² error bars")
    args = parser.parse_args()
    main(args)