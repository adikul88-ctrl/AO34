#!/usr/bin/env python3
"""
compare_three_sources_daily_D.py

Compare fractal dimension D for two model-region folders (NetCDF) and one IMERG folder (HDF5).

Labels:
 - input_dir1: Current
 - input_dir2: Cleaner
 - input_dir3: IMERG

All output plots are saved in:
 - IMERGvsCurrentvsClearer_final

Usage example:
python3 compare_three_sources_daily_D.py \
  --input_dir1 "/path/to/current" \
  --input_dir2 "/path/to/cleaner" \
  --input_dir3 "/path/to/IMERG" \
  --nworkers 8
"""

import os
import glob
import math
import argparse
import warnings
import re
import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict

import numpy as np
import xarray as xr
import h5py
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm

import organization_indices as orgidx

# ---------- defaults ----------
DEFAULT_INPUT_DIR1 = "/Users/adityakulkarni/Documents/MPhys /MphysAditya/control/ITCZ/trial"
DEFAULT_INPUT_DIR2 = "/Users/adityakulkarni/Documents/MPhys /MphysAditya/historic/ITCZ/trial"
DEFAULT_INPUT_DIR3 = "/Users/adityakulkarni/Documents/MPhys /Input_files_trial"

DEFAULT_HIST_BINS = 2000
HIST_RANGE_MAX = 100.0
TARGET_RES_M_MODEL = 10000.0
TARGET_RES_M_IMERG = 10000.0
DEFAULT_PERCENTILE = 99.7
DEFAULT_NWORKERS = max(1, min(12, (os.cpu_count() or 4) - 1))
DEFAULT_FIT_XMIN = 4.4
DEFAULT_FIT_XMAX = 5.25

DEFAULT_IMERG_LAT_MIN = -15.0
DEFAULT_IMERG_LAT_MAX = 10.0
DEFAULT_IMERG_LON_MIN = -80.0
DEFAULT_IMERG_LON_MAX = -50.0

OUTPUT_DIR = "IMERGvsCurrentvsClearer_final"

LABEL_CURRENT = "Current"
LABEL_CLEANER = "Cleaner"
LABEL_IMERG = "IMERG"

COLOR_CURRENT = "tab:blue"
COLOR_CLEANER = "tab:orange"
COLOR_IMERG = "tab:green"

PLOT_LABEL_FONTSIZE = 13
PLOT_TICK_FONTSIZE = 12
PLOT_LEGEND_FONTSIZE = 11
PLOT_TITLE_FONTSIZE = 15

FIT_SHADE_COLOR = "lightcoral"
FIT_SHADE_ALPHA = 0.18

VAR_CANDIDATES = ["pr", "precip", "precipitation", "tp", "precip_rate", "precipitation_rate"]


# ---------- output helpers ----------
def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def output_path(filename):
    ensure_output_dir()
    return os.path.join(OUTPUT_DIR, os.path.basename(filename))


# ---------- utilities ----------
def detect_varname(ds):
    for vn in VAR_CANDIDATES:
        if vn in ds.variables:
            return vn
    for v in ds.data_vars:
        return v
    raise ValueError("No data variable found in dataset")


def _make_lonlat_mesh(lon, lat):
    if lon is None or lat is None:
        return None, None
    if getattr(lon, "ndim", 1) == 1 and getattr(lat, "ndim", 1) == 1:
        Lon2, Lat2 = np.meshgrid(lon, lat)
    else:
        Lon2, Lat2 = lon, lat
    return Lon2, Lat2


def project_plate_carree_meters(lon2d, lat2d):
    mean_lat = np.nanmean(lat2d)
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(mean_lat))
    meters_per_deg_lat = 110574.0
    x = (lon2d - np.mean(lon2d)) * meters_per_deg_lon
    y = (lat2d - np.mean(lat2d)) * meters_per_deg_lat
    return x, y


def monthday_from_daystr(daystr):
    if not daystr:
        return None
    try:
        dt = datetime.datetime.strptime(daystr, "%Y%m%d")
        return dt.strftime("%m%d")
    except Exception:
        try:
            dt = datetime.datetime.strptime(daystr[:10], "%Y-%m-%d")
            return dt.strftime("%m%d")
        except Exception:
            return None


def day_of_month_from_daystr(daystr):
    if not daystr:
        return None
    try:
        dt = datetime.datetime.strptime(daystr, "%Y%m%d")
        return dt.day
    except Exception:
        try:
            dt = datetime.datetime.strptime(daystr[:10], "%Y-%m-%d")
            return dt.day
        except Exception:
            return None


def mean_r2_from_results(results):
    r2_vals = np.array([r.get("R2", np.nan) for r in results], dtype=float)
    return float(np.nanmean(r2_vals)) if np.any(np.isfinite(r2_vals)) else float("nan")


def print_region_stats(label, region_res):
    results = region_res.get("results", [])
    Ds = np.array([r.get("D_estimate", np.nan) for r in results], dtype=float)
    R2s = np.array([r.get("R2", np.nan) for r in results], dtype=float)

    meanD = float(np.nanmean(Ds)) if np.any(np.isfinite(Ds)) else float("nan")
    stdD = float(np.nanstd(Ds, ddof=0)) if np.any(np.isfinite(Ds)) else float("nan")
    meanR2 = float(np.nanmean(R2s)) if np.any(np.isfinite(R2s)) else float("nan")

    print("\n" + "=" * 70)
    print(f"{label} summary statistics")
    print("=" * 70)
    print(f"Mean D              = {meanD:.6f}")
    print(f"Standard deviation  = {stdD:.6f}")
    print(f"Mean R^2            = {meanR2:.6f}")
    print("=" * 70)


# ----------------- Model NetCDF folder processing -----------------
def read_model_timeslice(item):
    fname, tidx = item
    try:
        with xr.open_dataset(fname, decode_times=True) as ds:
            varname = detect_varname(ds)
            var = ds[varname]
            time_val = None

            if "time" in var.dims:
                tsel = 0 if tidx is None else int(tidx)
                da = var.isel(time=tsel)
                if "time" in ds.coords:
                    try:
                        time_val = ds["time"].isel(time=tsel).values
                    except Exception:
                        time_val = None
            else:
                da = var
                if "time" in ds.coords:
                    try:
                        time_val = ds["time"].values
                    except Exception:
                        time_val = None

            latname = None
            lonname = None

            for c in ds.coords:
                if "lat" in c.lower():
                    latname = c
                    break

            for c in ds.coords:
                if "lon" in c.lower():
                    lonname = c
                    break

            lat = ds[latname].values if latname else None
            lon = ds[lonname].values if lonname else None

            Lon2, Lat2 = _make_lonlat_mesh(lon, lat)

            p = da.values.astype(float)

            fv = da.attrs.get("_FillValue", None)
            if fv is not None:
                p = np.where(p == fv, np.nan, p)

            mv = da.attrs.get("missing_value", None)
            if mv is not None:
                p = np.where(p == mv, np.nan, p)

            units = da.attrs.get("units", "")
            if "kg" in units and "m-2" in units and "s-1" in units:
                p = p * 3600.0

            return p, Lat2, Lon2, time_val

    except Exception as e:
        warnings.warn(f"read_model_timeslice: failed for {fname} (tidx={tidx}): {e}")

    return None


def file_stats_for_pass1_item(item, target_res_m, hist_min, hist_max, hist_bins):
    res = read_model_timeslice(item)
    if not res:
        return None

    precip, Lat2, Lon2, _ = res

    if Lat2 is None or Lon2 is None:
        return None

    try:
        P = np.squeeze(precip)
        if P.ndim == 3:
            P = P[0, ...]
    except Exception:
        return None

    Xg, Yg = project_plate_carree_meters(Lon2, Lat2)

    Xf = Xg.ravel()
    Yf = Yg.ravel()
    Pf = P.ravel()

    valid = np.isfinite(Pf)
    if not np.any(valid):
        return None

    Xf = Xf[valid]
    Yf = Yf[valid]
    Pf = Pf[valid]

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

    v = Pf[np.isfinite(Pf)]
    if v.size == 0:
        return None

    v_clip = np.clip(v, hist_min, hist_max - 1e-9)
    counts, _ = np.histogram(v_clip, bins=hist_bins)

    return this_xmin, this_xmax, this_ymin, this_ymax, counts, int(v.size)


def file_chunk_pool_to_local_binary_items(file_list, target_res_m, ref_x0, ref_y0, ref_nx, ref_ny, threshold):
    local = np.zeros((ref_ny, ref_nx), dtype=np.uint8)

    for item in file_list:
        res = read_model_timeslice(item)
        if not res:
            continue

        precip, Lat2, Lon2, _ = res

        if Lat2 is None or Lon2 is None:
            continue

        try:
            P = np.squeeze(precip)
            if P.ndim == 3:
                P = P[0, ...]
        except Exception:
            continue

        Xg, Yg = project_plate_carree_meters(Lon2, Lat2)

        Xf = Xg.ravel()
        Yf = Yg.ravel()
        Pf = P.ravel()

        valid = np.isfinite(Pf)
        if not np.any(valid):
            continue

        Xf = Xf[valid]
        Yf = Yf[valid]
        Pf = Pf[valid]

        ix = np.floor((Xf - ref_x0) / target_res_m).astype(int)
        iy = np.floor((Yf - ref_y0) / target_res_m).astype(int)

        mask_idx = (ix >= 0) & (ix < ref_nx) & (iy >= 0) & (iy < ref_ny)
        if not np.any(mask_idx):
            continue

        ix = ix[mask_idx]
        iy = iy[mask_idx]
        vals = Pf[mask_idx]

        pos_mask = np.isfinite(vals) & (vals > threshold)
        if not np.any(pos_mask):
            continue

        ixp = ix[pos_mask]
        iyp = iy[pos_mask]

        lin = iyp * ref_nx + ixp
        uniq = np.unique(lin)

        local_flat = local.ravel()
        local_flat[uniq] = 1

    return local


def process_one_day_items(day, items_day, args, target_res_m=TARGET_RES_M_MODEL):
    print(f"\nProcessing model day {day}: {len(items_day)} timeslices")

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
                file_stats_for_pass1_item,
                it,
                target_res_m,
                hist_min,
                hist_max,
                hist_bins,
            ): it
            for it in items_day
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Pass1 ({day})"):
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

            aggregate_counts += counts
            tot_cells += nvals

    if tot_cells == 0:
        warnings.warn(f"No valid cells found for day {day}.")
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "slope": np.nan,
            "R2": np.nan,
            "n_positive_cells": 0,
        }

    cum = np.cumsum(aggregate_counts)
    total = cum[-1]

    pct_cut_idx = np.searchsorted(cum, (args.percentile / 100.0) * total)

    if pct_cut_idx >= len(hist_bins) - 1:
        p_thresh = hist_bins[-1]
    else:
        p_thresh = 0.5 * (
            hist_bins[pct_cut_idx]
            + hist_bins[min(pct_cut_idx + 1, len(hist_bins) - 1)]
        )

    ref_x0 = math.floor(xmin_all / target_res_m) * target_res_m
    ref_y0 = math.floor(ymin_all / target_res_m) * target_res_m
    ref_xmax = math.ceil(xmax_all / target_res_m) * target_res_m
    ref_ymax = math.ceil(ymax_all / target_res_m) * target_res_m

    ref_nx = int(round((ref_xmax - ref_x0) / target_res_m))
    ref_ny = int(round((ref_ymax - ref_y0) / target_res_m))

    if ref_nx * ref_ny > 200_000_000:
        raise SystemExit("Reference grid too large.")

    pooled_binary = np.zeros((ref_ny, ref_nx), dtype=np.uint8)

    nworkers = args.nworkers
    chunks = [items_day[i::nworkers] for i in range(nworkers)]

    with ProcessPoolExecutor(max_workers=nworkers) as exe:
        futures = []

        for chunk in chunks:
            if not chunk:
                continue

            futures.append(
                exe.submit(
                    file_chunk_pool_to_local_binary_items,
                    chunk,
                    target_res_m,
                    ref_x0,
                    ref_y0,
                    ref_nx,
                    ref_ny,
                    p_thresh,
                )
            )

        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Pass2 ({day})"):
            try:
                local = fut.result()
            except Exception:
                continue

            pooled_binary |= local

    npos = int(pooled_binary.sum())

    dxy = target_res_m
    rmax = min((ref_nx - 1) * dxy, (ref_ny - 1) * dxy) / 2.0

    if rmax <= dxy:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "slope": np.nan,
            "R2": np.nan,
            "n_positive_cells": npos,
        }

    bins = np.arange(dxy, rmax + dxy, 2 * dxy)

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

    res = orgidx._compute_organization_indices(params)

    Besag_theor_norm = res["Besag_theor"]
    Besag_obs_norm = res["Besag_obs"]

    L_theor = Besag_theor_norm * rmax
    L_obs = Besag_obs_norm * rmax

    logL_theor = np.log10(L_theor)
    logL_obs = np.log10(L_obs)

    valid_all = np.isfinite(logL_theor) & np.isfinite(logL_obs) & (L_obs > 0)

    fit_mask = (
        valid_all
        & (logL_theor >= args.fit_xmin)
        & (logL_theor <= args.fit_xmax)
    )

    if np.sum(fit_mask) >= 3:
        x = logL_theor[fit_mask]
        y = logL_obs[fit_mask]
    else:
        n = len(bins)
        i0 = max(1, int(0.05 * n))
        i1 = min(n - 2, int(0.75 * n))
        ix = np.arange(i0, i1 + 1)

        x = np.log10(L_theor[ix])
        y = np.log10(L_obs[ix])

        valid = np.isfinite(x) & np.isfinite(y) & (y > 0)

        x = x[valid]
        y = y[valid]

    if x.size < 3:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "slope": np.nan,
            "R2": np.nan,
            "n_positive_cells": npos,
            "logL_theor": logL_theor.tolist(),
            "logL_obs": logL_obs.tolist(),
        }

    slope, intercept = np.polyfit(x, y, 1)
    D = 2.0 * slope

    n_points = x.size
    ss_res = np.sum((y - (slope * x + intercept)) ** 2)

    if n_points > 2:
        sigma2 = ss_res / (n_points - 2)
        Sxx = np.sum((x - np.mean(x)) ** 2)
        se_slope = math.sqrt(sigma2 / Sxx) if Sxx > 0 and sigma2 >= 0 else np.nan
        D_std = 2.0 * se_slope
    else:
        D_std = np.nan

    ypred = slope * x + intercept

    ss_res2 = np.sum((y - ypred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r2 = 1 - ss_res2 / ss_tot if ss_tot != 0 else np.nan

    return {
        "day": day,
        "D_estimate": float(D),
        "D_std": float(D_std),
        "slope": float(slope),
        "R2": float(r2),
        "n_positive_cells": npos,
        "p95": float(p_thresh),
        "logL_theor": logL_theor.tolist(),
        "logL_obs": logL_obs.tolist(),
    }


def build_items_from_folder(folder):
    pattern = os.path.join(folder, "*.nc")
    files = sorted(glob.glob(pattern))

    items = []
    item_to_datetime = {}

    for fn in files:
        try:
            ds = xr.open_dataset(fn, decode_times=True)
            varname = detect_varname(ds)

            if "time" in ds.coords and "time" in ds[varname].dims:
                ntime = ds.dims["time"]

                for ti in range(ntime):
                    try:
                        time_val = np.datetime64(ds["time"].isel(time=ti).values)
                    except Exception:
                        time_val = None

                    items.append((fn, ti))
                    item_to_datetime[(fn, ti)] = time_val

            else:
                items.append((fn, None))
                item_to_datetime[(fn, None)] = None

            ds.close()

        except Exception as e:
            warnings.warn(f"Skipping file {fn}: {e}")
            continue

    return items, item_to_datetime


def process_region_folder(region_path, args, display_label):
    region_name = os.path.basename(region_path.rstrip("/"))

    items, item_to_datetime = build_items_from_folder(region_path)

    if not items:
        return {
            "region_name": region_name,
            "display_label": display_label,
            "region_path": region_path,
            "results": [],
            "meanD": float("nan"),
            "stdD": float("nan"),
        }

    items_by_day = {}

    for it in items:
        tval = item_to_datetime.get(it)
        daystr = None

        if tval is not None:
            try:
                dt = np.datetime_as_string(tval, unit="s")
                daystr = datetime.datetime.strptime(dt[:10], "%Y-%m-%d").strftime("%Y%m%d")
            except Exception:
                try:
                    py_dt = np.datetime64(tval).astype("M8[s]").astype(datetime.datetime)
                    daystr = py_dt.strftime("%Y%m%d")
                except Exception:
                    daystr = None

        if daystr is None:
            base = os.path.basename(it[0])
            m = re.search(r"(\d{8})", base)
            daystr = m.group(1) if m else "unknown"

        items_by_day.setdefault(daystr, []).append(it)

    days = sorted(items_by_day.keys())

    region_results = []

    for day in tqdm(days, desc=f"Days ({display_label})"):
        items_day = sorted(items_by_day[day])
        res = process_one_day_items(day, items_day, args, target_res_m=TARGET_RES_M_MODEL)
        region_results.append(res)

    Ds = np.array([r["D_estimate"] for r in region_results], dtype=float)
    valid_mask = np.isfinite(Ds)

    meanD = float(np.nanmean(Ds)) if np.any(valid_mask) else float("nan")
    stdD = float(np.nanstd(Ds, ddof=0)) if np.any(valid_mask) else float("nan")

    return {
        "region_name": region_name,
        "display_label": display_label,
        "region_path": region_path,
        "results": region_results,
        "meanD": meanD,
        "stdD": stdD,
    }


# ----------------- IMERG processing -----------------
def find_dataset_names(h5):
    precip_names = []
    lat_names = []
    lon_names = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            lname = name.lower()

            if "precip" in lname or "rain" in lname:
                precip_names.append(name)

            if "lat" in lname and ("itude" in lname or "grid" in lname or lname.endswith("lat")):
                lat_names.append(name)

            if "lon" in lname and ("itude" in lname or "grid" in lname or lname.endswith("lon")):
                lon_names.append(name)

    h5.visititems(visitor)

    return precip_names, lat_names, lon_names


def _try_align_precip_to_grid(precip, Lon2, Lat2):
    p = np.squeeze(precip)

    if p.ndim == 3:
        p = p[0, ...]

    if p.ndim != 2:
        raise ValueError(f"Unrecognized precip array shape after processing: {precip.shape} -> {p.shape}")

    target = Lat2.shape

    if p.shape == target:
        return p

    if p.T.shape == target:
        return p.T

    if p.size == np.prod(target):
        try:
            return p.reshape(target)
        except Exception:
            pass

    raise ValueError(f"Could not align precip shape {p.shape} to grid shape {target}")


def read_imerg_precip_latlon(fname):
    with h5py.File(fname, "r") as f:
        pnames, lnames, gnames = find_dataset_names(f)

        if not pnames:
            raise ValueError(f"No precipitation dataset found in {fname}; keys: {list(f.keys())}")

        precip_name = None

        for pn in pnames:
            if "precipitation" in pn.lower() or "precip" in pn.lower():
                precip_name = pn
                break

        if precip_name is None:
            precip_name = pnames[0]

        precip = f[precip_name][()]

        lat = None
        lon = None

        if lnames:
            lat = f[lnames[0]][()]

        if gnames:
            lon = f[gnames[0]][()]

        if lat is not None and lon is not None and lat.ndim == 1 and lon.ndim == 1:
            Lon2, Lat2 = np.meshgrid(lon, lat)
        else:
            Lon2, Lat2 = lon, lat

        precip2d = _try_align_precip_to_grid(precip, Lon2, Lat2)

        return precip2d, Lat2, Lon2


def file_stats_for_pass1_imerg(
    fname,
    domain_lat_min,
    domain_lat_max,
    domain_lon_min,
    domain_lon_max,
    target_res_m,
    hist_min,
    hist_max,
    hist_bins,
):
    try:
        precip, lat2, lon2 = read_imerg_precip_latlon(fname)
    except Exception as e:
        warnings.warn(f"IMERG: skipping {os.path.basename(fname)} due to read error: {e}")
        return None

    if lat2 is None or lon2 is None:
        warnings.warn(f"IMERG: skipping {os.path.basename(fname)} missing coords")
        return None

    if lat2.ndim == 1 and lon2.ndim == 1:
        Lon2, Lat2 = np.meshgrid(lon2, lat2)
    else:
        Lon2, Lat2 = lon2, lat2

    mask_box = (
        (Lat2 >= domain_lat_min)
        & (Lat2 <= domain_lat_max)
        & (Lon2 >= domain_lon_min)
        & (Lon2 <= domain_lon_max)
    )

    if not np.any(mask_box):
        return None

    Xg, Yg = project_plate_carree_meters(Lon2, Lat2)

    Psub = np.where(mask_box, precip, np.nan)
    Xsub = np.where(mask_box, Xg, np.nan)
    Ysub = np.where(mask_box, Yg, np.nan)

    Xf = Xsub.ravel()
    Yf = Ysub.ravel()
    Pf = Psub.ravel()

    valid = np.isfinite(Pf)
    if not np.any(valid):
        return None

    Xf = Xf[valid]
    Yf = Yf[valid]
    Pf = Pf[valid]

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

    v = Pf[np.isfinite(Pf)]

    if v.size == 0:
        return None

    v_clip = np.clip(v, hist_min, hist_max - 1e-9)
    counts, _ = np.histogram(v_clip, bins=hist_bins)

    return this_xmin, this_xmax, this_ymin, this_ymax, counts, int(v.size)


def file_chunk_pool_to_local_binary_imerg(
    file_list,
    domain_lat_min,
    domain_lat_max,
    domain_lon_min,
    domain_lon_max,
    target_res_m,
    ref_x0,
    ref_y0,
    ref_nx,
    ref_ny,
    threshold,
):
    local = np.zeros((ref_ny, ref_nx), dtype=np.uint8)

    for fname in file_list:
        try:
            precip, lat2, lon2 = read_imerg_precip_latlon(fname)
        except Exception:
            continue

        if lat2 is None or lon2 is None:
            continue

        if lat2.ndim == 1 and lon2.ndim == 1:
            Lon2, Lat2 = np.meshgrid(lon2, lat2)
        else:
            Lon2, Lat2 = lon2, lat2

        mask = (
            (Lat2 >= domain_lat_min)
            & (Lat2 <= domain_lat_max)
            & (Lon2 >= domain_lon_min)
            & (Lon2 <= domain_lon_max)
        )

        if not np.any(mask):
            continue

        Xg, Yg = project_plate_carree_meters(Lon2, Lat2)

        Psub = np.where(mask, precip, np.nan)
        Xsub = np.where(mask, Xg, np.nan)
        Ysub = np.where(mask, Yg, np.nan)

        Xf = Xsub.ravel()
        Yf = Ysub.ravel()
        Pf = Psub.ravel()

        valid = np.isfinite(Pf)
        if not np.any(valid):
            continue

        Xf = Xf[valid]
        Yf = Yf[valid]
        Pf = Pf[valid]

        ix = np.floor((Xf - ref_x0) / target_res_m).astype(int)
        iy = np.floor((Yf - ref_y0) / target_res_m).astype(int)

        mask_idx = (ix >= 0) & (ix < ref_nx) & (iy >= 0) & (iy < ref_ny)
        if not np.any(mask_idx):
            continue

        ix = ix[mask_idx]
        iy = iy[mask_idx]
        vals = Pf[mask_idx]

        pos_mask = np.isfinite(vals) & (vals > threshold)
        if not np.any(pos_mask):
            continue

        ixp = ix[pos_mask]
        iyp = iy[pos_mask]

        lin = iyp * ref_nx + ixp
        uniq = np.unique(lin)

        local_flat = local.ravel()
        local_flat[uniq] = 1

    return local


def extract_date_from_filename(fname):
    base = os.path.basename(fname)

    m = re.search(r"(\d{8})-S", base)
    if m:
        return m.group(1)

    m2 = re.search(r"(\d{8})", base)
    return m2.group(1) if m2 else None


def process_one_day_imerg(day, files_day, args, domain_lat_min, domain_lat_max, domain_lon_min, domain_lon_max):
    print(f"\nProcessing IMERG day {day}: {len(files_day)} files")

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
                file_stats_for_pass1_imerg,
                f,
                domain_lat_min,
                domain_lat_max,
                domain_lon_min,
                domain_lon_max,
                TARGET_RES_M_IMERG,
                hist_min,
                hist_max,
                hist_bins,
            ): f
            for f in files_day
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"IMERG Pass1 ({day})"):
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

            aggregate_counts += counts
            tot_cells += nvals

    if tot_cells == 0:
        warnings.warn(f"No valid IMERG cells found for day {day}.")
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "slope": np.nan,
            "R2": np.nan,
            "n_positive_cells": 0,
        }

    cum = np.cumsum(aggregate_counts)
    total = cum[-1]

    pct_cut_idx = np.searchsorted(cum, (args.percentile / 100.0) * total)

    if pct_cut_idx >= len(hist_bins) - 1:
        p_thresh = hist_bins[-1]
    else:
        p_thresh = 0.5 * (
            hist_bins[pct_cut_idx]
            + hist_bins[min(pct_cut_idx + 1, len(hist_bins) - 1)]
        )

    ref_x0 = math.floor(xmin_all / TARGET_RES_M_IMERG) * TARGET_RES_M_IMERG
    ref_y0 = math.floor(ymin_all / TARGET_RES_M_IMERG) * TARGET_RES_M_IMERG
    ref_xmax = math.ceil(xmax_all / TARGET_RES_M_IMERG) * TARGET_RES_M_IMERG
    ref_ymax = math.ceil(ymax_all / TARGET_RES_M_IMERG) * TARGET_RES_M_IMERG

    ref_nx = int(round((ref_xmax - ref_x0) / TARGET_RES_M_IMERG))
    ref_ny = int(round((ref_ymax - ref_y0) / TARGET_RES_M_IMERG))

    if ref_nx * ref_ny > 200_000_000:
        raise SystemExit("IMERG reference grid too large.")

    pooled_binary = np.zeros((ref_ny, ref_nx), dtype=np.uint8)

    nworkers = args.nworkers
    chunks = [files_day[i::nworkers] for i in range(nworkers)]

    with ProcessPoolExecutor(max_workers=nworkers) as exe:
        futures = []

        for chunk in chunks:
            if len(chunk) == 0:
                continue

            futures.append(
                exe.submit(
                    file_chunk_pool_to_local_binary_imerg,
                    chunk,
                    domain_lat_min,
                    domain_lat_max,
                    domain_lon_min,
                    domain_lon_max,
                    TARGET_RES_M_IMERG,
                    ref_x0,
                    ref_y0,
                    ref_nx,
                    ref_ny,
                    p_thresh,
                )
            )

        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"IMERG Pass2 ({day})"):
            try:
                local = fut.result()
            except Exception:
                continue

            pooled_binary |= local

    npos = int(pooled_binary.sum())

    dxy = TARGET_RES_M_IMERG
    rmax = min((ref_nx - 1) * dxy, (ref_ny - 1) * dxy) / 2.0

    if rmax <= dxy:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "slope": np.nan,
            "R2": np.nan,
            "n_positive_cells": npos,
        }

    bins = np.arange(dxy, rmax + dxy, 2 * dxy)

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

    res = orgidx._compute_organization_indices(params)

    Besag_theor_norm = res["Besag_theor"]
    Besag_obs_norm = res["Besag_obs"]

    L_theor = Besag_theor_norm * rmax
    L_obs = Besag_obs_norm * rmax

    logL_theor = np.log10(L_theor)
    logL_obs = np.log10(L_obs)

    valid_all = np.isfinite(logL_theor) & np.isfinite(logL_obs) & (L_obs > 0)

    fit_mask = (
        valid_all
        & (logL_theor >= args.fit_xmin)
        & (logL_theor <= args.fit_xmax)
    )

    if np.sum(fit_mask) >= 3:
        x = logL_theor[fit_mask]
        y = logL_obs[fit_mask]
    else:
        n = len(bins)
        i0 = max(1, int(0.05 * n))
        i1 = min(n - 2, int(0.75 * n))
        ix = np.arange(i0, i1 + 1)

        x = np.log10(L_theor[ix])
        y = np.log10(L_obs[ix])

        valid = np.isfinite(x) & np.isfinite(y) & (y > 0)

        x = x[valid]
        y = y[valid]

    if x.size < 3:
        return {
            "day": day,
            "D_estimate": np.nan,
            "D_std": np.nan,
            "slope": np.nan,
            "R2": np.nan,
            "n_positive_cells": npos,
            "logL_theor": logL_theor.tolist(),
            "logL_obs": logL_obs.tolist(),
        }

    slope, intercept = np.polyfit(x, y, 1)
    D = 2.0 * slope

    n_points = x.size
    ss_res = np.sum((y - (slope * x + intercept)) ** 2)

    if n_points > 2:
        sigma2 = ss_res / (n_points - 2)
        Sxx = np.sum((x - np.mean(x)) ** 2)
        se_slope = math.sqrt(sigma2 / Sxx) if Sxx > 0 and sigma2 >= 0 else np.nan
        D_std = 2.0 * se_slope
    else:
        D_std = np.nan

    ypred = slope * x + intercept

    ss_res2 = np.sum((y - ypred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r2 = 1 - ss_res2 / ss_tot if ss_tot != 0 else np.nan

    return {
        "day": day,
        "D_estimate": float(D),
        "D_std": float(D_std),
        "slope": float(slope),
        "R2": float(r2),
        "n_positive_cells": npos,
        "p95": float(p_thresh),
        "logL_theor": logL_theor.tolist(),
        "logL_obs": logL_obs.tolist(),
    }


def process_imerg_folder(
    imerg_folder,
    args,
    domain_lat_min=DEFAULT_IMERG_LAT_MIN,
    domain_lat_max=DEFAULT_IMERG_LAT_MAX,
    domain_lon_min=DEFAULT_IMERG_LON_MIN,
    domain_lon_max=DEFAULT_IMERG_LON_MAX,
):
    pattern = os.path.join(imerg_folder, "3B-HHR.MS.MRG.3IMERG.*.HDF5")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"No IMERG files found with pattern {pattern}")
        return {
            "region_name": os.path.basename(imerg_folder.rstrip("/")),
            "display_label": LABEL_IMERG,
            "region_path": imerg_folder,
            "results": [],
            "meanD": float("nan"),
            "stdD": float("nan"),
        }

    files_by_day = {}

    for f in files:
        d = extract_date_from_filename(f)
        if d is None:
            continue
        files_by_day.setdefault(d, []).append(f)

    days = sorted(files_by_day.keys())

    results = []

    for day in tqdm(days, desc=f"IMERG Days ({os.path.basename(imerg_folder)})"):
        files_day = sorted(files_by_day[day])
        res = process_one_day_imerg(
            day,
            files_day,
            args,
            domain_lat_min,
            domain_lat_max,
            domain_lon_min,
            domain_lon_max,
        )
        results.append(res)

    Ds = np.array([r["D_estimate"] for r in results], dtype=float)
    valid_mask = np.isfinite(Ds)

    meanD = float(np.nanmean(Ds)) if np.any(valid_mask) else float("nan")
    stdD = float(np.nanstd(Ds, ddof=0)) if np.any(valid_mask) else float("nan")

    return {
        "region_name": os.path.basename(imerg_folder.rstrip("/")),
        "display_label": LABEL_IMERG,
        "region_path": imerg_folder,
        "results": results,
        "meanD": meanD,
        "stdD": stdD,
    }


# ----------------- plotting helpers -----------------
def extract_series(region_res):
    idx = []
    vals = []
    errs = []

    for r in region_res["results"]:
        try:
            dt = datetime.datetime.strptime(r["day"], "%Y%m%d")
            idx.append(dt)
        except Exception:
            continue

        vals.append(r.get("D_estimate", np.nan))
        errs.append(r.get("D_std", np.nan))

    if not idx:
        return None

    order = np.argsort(idx)

    idx = list(np.array(idx)[order])
    vals = list(np.array(vals, dtype=float)[order])
    errs = list(np.array(errs, dtype=float)[order])

    return idx, vals, errs


def extract_series_R2(region_res):
    idx = []
    vals = []

    for r in region_res["results"]:
        try:
            dt = datetime.datetime.strptime(r["day"], "%Y%m%d")
            idx.append(dt)
        except Exception:
            continue

        vals.append(r.get("R2", np.nan))

    if not idx:
        return None

    order = np.argsort(idx)

    idx = list(np.array(idx)[order])
    vals = list(np.array(vals, dtype=float)[order])

    return idx, vals


def build_mm_map(region_res):
    mm_map = defaultdict(list)

    for r in region_res.get("results", []):
        md = monthday_from_daystr(r.get("day"))
        if md:
            mm_map[md].append(r)

    return mm_map


def has_logs(r):
    return bool(r.get("logL_theor") and r.get("logL_obs"))


def plot_combined_D_timeseries(res1, res2, res3):
    s1 = extract_series(res1)
    s2 = extract_series(res2)
    s3 = extract_series(res3)

    if s1 is None and s2 is None and s3 is None:
        print("No parseable dates for any region. Combined timeseries plot will not be produced.")
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    if s1 is not None:
        idx1, vals1, errs1 = s1

        ax.errorbar(
            idx1,
            vals1,
            yerr=errs1,
            fmt="o-",
            ms=5,
            capsize=3,
            color=COLOR_CURRENT,
        )

        if np.isfinite(res1["meanD"]):
            ax.axhline(
                res1["meanD"],
                color=COLOR_CURRENT,
                linestyle="--",
                linewidth=1.5,
            )

            ax.fill_between(
                idx1,
                res1["meanD"] - res1["stdD"],
                res1["meanD"] + res1["stdD"],
                color=COLOR_CURRENT,
                alpha=0.12,
            )

    if s2 is not None:
        idx2, vals2, errs2 = s2

        ax.errorbar(
            idx2,
            vals2,
            yerr=errs2,
            fmt="o-",
            ms=5,
            capsize=3,
            color=COLOR_CLEANER,
        )

        if np.isfinite(res2["meanD"]):
            ax.axhline(
                res2["meanD"],
                color=COLOR_CLEANER,
                linestyle="--",
                linewidth=1.5,
            )

            ax.fill_between(
                idx2,
                res2["meanD"] - res2["stdD"],
                res2["meanD"] + res2["stdD"],
                color=COLOR_CLEANER,
                alpha=0.12,
            )

    if s3 is not None:
        idx3, vals3, errs3 = s3

        ax.errorbar(
            idx3,
            vals3,
            yerr=errs3,
            fmt="o-",
            ms=5,
            capsize=3,
            color=COLOR_IMERG,
        )

        if np.isfinite(res3["meanD"]):
            ax.axhline(
                res3["meanD"],
                color=COLOR_IMERG,
                linestyle="--",
                linewidth=1.5,
            )

            ax.fill_between(
                idx3,
                res3["meanD"] - res3["stdD"],
                res3["meanD"] + res3["stdD"],
                color=COLOR_IMERG,
                alpha=0.12,
            )

    ax.set_xlabel("Day", fontsize=PLOT_LABEL_FONTSIZE)
    ax.set_ylabel("D", fontsize=PLOT_LABEL_FONTSIZE)

    ax.set_title(
        f"Comparison: {LABEL_CURRENT} vs {LABEL_CLEANER} vs {LABEL_IMERG}",
        fontsize=PLOT_TITLE_FONTSIZE,
    )

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=25)

    ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
    ax.grid(True)

    # Force the D vs t legend to match the R² vs t legend exactly.
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            color=COLOR_CURRENT,
            marker="o",
            linestyle="-",
            markersize=5,
            label=LABEL_CURRENT,
        ),
        plt.Line2D(
            [0],
            [0],
            color=COLOR_CLEANER,
            marker="o",
            linestyle="-",
            markersize=5,
            label=LABEL_CLEANER,
        ),
        plt.Line2D(
            [0],
            [0],
            color=COLOR_IMERG,
            marker="o",
            linestyle="-",
            markersize=5,
            label=LABEL_IMERG,
        ),
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=PLOT_LEGEND_FONTSIZE,
    )

    outplot = output_path("combined_Current_vs_Cleaner_vs_IMERG_timeseries.png")

    plt.tight_layout()
    plt.savefig(outplot, dpi=200)
    plt.close()

    print(f"Saved combined comparison timeseries plot to {outplot}")
        
def plot_combined_R2_timeseries(res1, res2, res3):
    try:
        r1 = extract_series_R2(res1)
        r2 = extract_series_R2(res2)
        r3 = extract_series_R2(res3)

        mm_r2_map = {}
        counts = {}

        for r in res3.get("results", []):
            r2val = r.get("R2", None)

            if r2val is None or not np.isfinite(r2val):
                continue

            mm = monthday_from_daystr(r.get("day"))

            if mm is None:
                continue

            mm_r2_map.setdefault(mm, 0.0)
            counts.setdefault(mm, 0)

            mm_r2_map[mm] += float(r2val)
            counts[mm] += 1

        for mm in list(mm_r2_map.keys()):
            mm_r2_map[mm] = mm_r2_map[mm] / counts.get(mm, 1)

        date_set = set()

        if r1 is not None:
            date_set.update(r1[0])

        if r2 is not None:
            date_set.update(r2[0])

        if not date_set and r3 is not None:
            date_set.update(r3[0])

        xdates = sorted(list(date_set))

        imerg_vals_aligned = []

        for dt in xdates:
            mm = dt.strftime("%m%d")
            imerg_vals_aligned.append(mm_r2_map.get(mm, np.nan))

        fig, ax = plt.subplots(figsize=(12, 5))

        if r1 is not None:
            idxr1, valsr1 = r1
            ax.plot(idxr1, valsr1, "o-", ms=5, label=LABEL_CURRENT, color=COLOR_CURRENT)

        if r2 is not None:
            idxr2, valsr2 = r2
            ax.plot(idxr2, valsr2, "o-", ms=5, label=LABEL_CLEANER, color=COLOR_CLEANER)

        if xdates:
            ax.plot(xdates, imerg_vals_aligned, "o-", ms=5, label=LABEL_IMERG, color=COLOR_IMERG)

        ax.set_xlabel("Day", fontsize=PLOT_LABEL_FONTSIZE)
        ax.set_ylabel("R²", fontsize=PLOT_LABEL_FONTSIZE)
        ax.set_title(f"Comparison: R² time series ({LABEL_CURRENT} vs {LABEL_CLEANER} vs {LABEL_IMERG})", fontsize=PLOT_TITLE_FONTSIZE)

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.autofmt_xdate(rotation=25)

        ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=PLOT_LEGEND_FONTSIZE)

        outplot_r2 = output_path("combined_R2_Current_vs_Cleaner_vs_IMERG_timeseries.png")

        plt.tight_layout()
        plt.savefig(outplot_r2, dpi=200)
        plt.close()

        print(f"Saved combined R^2 timeseries plot to {outplot_r2}")

    except Exception as e:
        warnings.warn(f"Failed to create combined R^2 timeseries plot: {e}")


def plot_daily_mmdd_combined(res1, res2, res3, args):
    try:
        mm1 = build_mm_map(res1)
        mm2 = build_mm_map(res2)
        mm3 = build_mm_map(res3)

        all_mm = sorted(set(list(mm1.keys()) + list(mm2.keys()) + list(mm3.keys())))

        for mm in all_mm:
            rlist1 = mm1.get(mm, [])
            rlist2 = mm2.get(mm, [])
            rlist3 = mm3.get(mm, [])

            if not any(has_logs(r) for r in (rlist1 + rlist2 + rlist3)):
                continue

            fig, ax = plt.subplots(figsize=(8, 7))

            ax.axvspan(
                args.fit_xmin,
                args.fit_xmax,
                color=FIT_SHADE_COLOR,
                alpha=FIT_SHADE_ALPHA,
                zorder=0,
            )

            label_map = [
                (LABEL_CURRENT, rlist1, COLOR_CURRENT),
                (LABEL_CLEANER, rlist2, COLOR_CLEANER),
                (LABEL_IMERG, rlist3, COLOR_IMERG),
            ]

            plotted_any = False

            for label, rlist, color in label_map:
                if not rlist:
                    continue

                log_theor = []
                log_obs = []

                for r in rlist:
                    lt = r.get("logL_theor", [])
                    lo = r.get("logL_obs", [])

                    if lt and lo and len(lt) == len(lo):
                        try:
                            log_theor.append(np.array(lt, dtype=float))
                            log_obs.append(np.array(lo, dtype=float))
                        except Exception:
                            continue

                if not log_theor:
                    continue

                logL_theor = np.concatenate([a.flatten() for a in log_theor])
                logL_obs = np.concatenate([a.flatten() for a in log_obs])

                ok = np.isfinite(logL_theor) & np.isfinite(logL_obs) & (10 ** logL_obs > 0)

                logL_theor = logL_theor[ok]
                logL_obs = logL_obs[ok]

                if logL_theor.size == 0:
                    continue

                plotted_any = True

                ax.scatter(
                    logL_theor,
                    logL_obs,
                    s=25,
                    alpha=0.6,
                    label=f"{label} points",
                    color=color,
                )

                fit_mask = (
                    np.isfinite(logL_theor)
                    & np.isfinite(logL_obs)
                    & (10 ** logL_obs > 0)
                    & (logL_theor >= args.fit_xmin)
                    & (logL_theor <= args.fit_xmax)
                )

                if np.sum(fit_mask) >= 3:
                    xf = logL_theor[fit_mask]
                    yf = logL_obs[fit_mask]
                else:
                    npts = logL_theor.size

                    if npts < 3:
                        xf = np.array([])
                        yf = np.array([])
                    else:
                        i0 = max(1, int(0.05 * npts))
                        i1 = min(npts - 2, int(0.75 * npts))
                        idx = np.arange(i0, i1 + 1)

                        xf = logL_theor[idx]
                        yf = logL_obs[idx]

                        good = np.isfinite(xf) & np.isfinite(yf) & (10 ** yf > 0)

                        xf = xf[good]
                        yf = yf[good]

                if xf.size >= 3:
                    slope, intercept = np.polyfit(xf, yf, 1)
                    D = 2.0 * slope

                    ypred = slope * xf + intercept
                    ss_res = np.sum((yf - ypred) ** 2)
                    ss_tot = np.sum((yf - np.mean(yf)) ** 2)
                    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

                    xplot = np.linspace(np.nanmin(logL_theor), np.nanmax(logL_theor), 200)

                    ax.plot(
                        xplot,
                        slope * xplot + intercept,
                        "-",
                        color=color,
                        lw=2,
                        label=f"{label} fit: D={D:.3f}, R²={r2:.3f}",
                    )

                else:
                    ax.text(
                        0.02,
                        0.95,
                        f"{label}: insufficient fit points",
                        transform=ax.transAxes,
                        va="top",
                        ha="left",
                        fontsize=10,
                        color=color,
                    )

            if not plotted_any:
                plt.close()
                continue

            try:
                display_dt = datetime.datetime.strptime(mm, "%m%d")
                display_label = display_dt.strftime("%b %d")
            except Exception:
                display_label = mm

            ax.set_xlabel("log(r)", fontsize=PLOT_LABEL_FONTSIZE)
            ax.set_ylabel("log(L)", fontsize=PLOT_LABEL_FONTSIZE)
            ax.set_title(
                f"Per-day comparison — {mm} ({display_label})",
                fontsize=PLOT_TITLE_FONTSIZE,
            )

            ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
            ax.grid(True)
            ax.legend(loc="lower right", fontsize=PLOT_LEGEND_FONTSIZE)

            outname = output_path(f"combined_MMDD_{mm}_Current_vs_Cleaner_vs_IMERG.png")

            plt.tight_layout()
            plt.savefig(outname, dpi=200)
            plt.close()

            print(f"Saved combined per-monthday plot for {mm} -> {outname}")

    except Exception as e:
        warnings.warn(f"Failed creating per-monthday combined plots: {e}")


def collect_D_by_day_of_month(region_res):
    dom_map = defaultdict(list)
    dom_err_map = defaultdict(list)

    for r in region_res.get("results", []):
        Dval = r.get("D_estimate", np.nan)

        if not np.isfinite(Dval):
            continue

        dom = day_of_month_from_daystr(r.get("day"))

        if dom is None:
            continue

        dom_map[dom].append(float(Dval))

        derr = r.get("D_std", None)

        if derr is not None and np.isfinite(derr):
            dom_err_map[dom].append(float(derr))

    return dom_map, dom_err_map


def plot_region_D_by_dom(region_res, label, color):
    dom_map, dom_err_map = collect_D_by_day_of_month(region_res)

    if not dom_map:
        print(f"No D-by-day-of-month data for {label}; skipping.")
        return

    days = np.arange(1, 32)

    means = []
    stds = []
    scatter_x = []
    scatter_y = []

    for d in days:
        vals = dom_map.get(d, [])

        if vals:
            arr = np.array(vals, dtype=float)
            means.append(np.nanmean(arr))
            stds.append(np.nanstd(arr, ddof=0))
        else:
            means.append(np.nan)
            stds.append(np.nan)

        for v in vals:
            scatter_x.append(d)
            scatter_y.append(v)

    fig, ax = plt.subplots(figsize=(10, 4.5))

    jitter = np.random.RandomState(0).randn(len(scatter_x)) * 0.12

    ax.scatter(
        np.array(scatter_x) + jitter,
        scatter_y,
        s=30,
        alpha=0.6,
        color=color,
        label=f"{label} daily D",
    )

    days_arr = days
    means_arr = np.array(means)
    stds_arr = np.array(stds)

    valid = np.isfinite(means_arr)

    if np.any(valid):
        ax.plot(
            days_arr[valid],
            means_arr[valid],
            "-o",
            lw=2,
            ms=5,
            color=color,
            label=f"{label} mean D",
        )

        ax.fill_between(
            days_arr[valid],
            means_arr[valid] - stds_arr[valid],
            means_arr[valid] + stds_arr[valid],
            color=color,
            alpha=0.18,
            label=f"{label} ±1σ",
        )

    ax.set_xlabel("Day", fontsize=PLOT_LABEL_FONTSIZE)
    ax.set_ylabel("D", fontsize=PLOT_LABEL_FONTSIZE)
    ax.set_title(f"{label}: D vs Day", fontsize=PLOT_TITLE_FONTSIZE)

    ax.set_xlim(0.5, 31.5)
    ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=PLOT_LEGEND_FONTSIZE)

    outplot = output_path(f"{label}_D_by_dayofmonth.png")

    plt.tight_layout()
    plt.savefig(outplot, dpi=200)
    plt.close()

    print(f"Saved D-by-day-of-month plot -> {outplot}")


def mean_and_std_from_dom_map(dom_map):
    days = np.arange(1, 32)

    means = []
    stds = []

    for d in days:
        vals = dom_map.get(d, [])

        if vals:
            arr = np.array(vals, dtype=float)
            means.append(np.nanmean(arr))
            stds.append(np.nanstd(arr, ddof=0))
        else:
            means.append(np.nan)
            stds.append(np.nan)

    return days, np.array(means), np.array(stds)


def plot_combined_meanD_by_dayofmonth(res1, res2, res3):
    try:
        dom1, _ = collect_D_by_day_of_month(res1)
        dom2, _ = collect_D_by_day_of_month(res2)
        dom3, _ = collect_D_by_day_of_month(res3)

        d1, m1, s1 = mean_and_std_from_dom_map(dom1)
        d2, m2, s2 = mean_and_std_from_dom_map(dom2)
        d3, m3, s3 = mean_and_std_from_dom_map(dom3)

        any_valid = np.isfinite(m1) | np.isfinite(m2) | np.isfinite(m3)

        if np.any(any_valid):
            fig, ax = plt.subplots(figsize=(11, 5))

            if np.any(np.isfinite(m1)):
                valid1 = np.isfinite(m1)
                ax.plot(d1[valid1], m1[valid1], "-o", color=COLOR_CURRENT, label=f"{LABEL_CURRENT} mean D")
                ax.fill_between(
                    d1[valid1],
                    m1[valid1] - s1[valid1],
                    m1[valid1] + s1[valid1],
                    alpha=0.12,
                    color=COLOR_CURRENT,
                    label=f"{LABEL_CURRENT} ±1σ",
                )

            if np.any(np.isfinite(m2)):
                valid2 = np.isfinite(m2)
                ax.plot(d2[valid2], m2[valid2], "-o", color=COLOR_CLEANER, label=f"{LABEL_CLEANER} mean D")
                ax.fill_between(
                    d2[valid2],
                    m2[valid2] - s2[valid2],
                    m2[valid2] + s2[valid2],
                    alpha=0.12,
                    color=COLOR_CLEANER,
                    label=f"{LABEL_CLEANER} ±1σ",
                )

            if np.any(np.isfinite(m3)):
                valid3 = np.isfinite(m3)
                ax.plot(d3[valid3], m3[valid3], "-o", color=COLOR_IMERG, label=f"{LABEL_IMERG} mean D")
                ax.fill_between(
                    d3[valid3],
                    m3[valid3] - s3[valid3],
                    m3[valid3] + s3[valid3],
                    alpha=0.12,
                    color=COLOR_IMERG,
                    label=f"{LABEL_IMERG} ±1σ",
                )

            ax.set_xlabel("Day", fontsize=PLOT_LABEL_FONTSIZE)
            ax.set_ylabel("D", fontsize=PLOT_LABEL_FONTSIZE)
            ax.set_title(
                f"Comparison of mean D by Day: {LABEL_CURRENT} vs {LABEL_CLEANER} vs {LABEL_IMERG}",
                fontsize=PLOT_TITLE_FONTSIZE,
            )

            ax.set_xlim(0.5, 31.5)
            ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
            ax.grid(True)
            ax.legend(loc="upper right", fontsize=PLOT_LEGEND_FONTSIZE)

            outplot = output_path("combined_meanD_by_dayofmonth_Current_vs_Cleaner_vs_IMERG.png")

            plt.tight_layout()
            plt.savefig(outplot, dpi=200)
            plt.close()

            print(f"Saved combined mean D-by-day-of-month plot -> {outplot}")

        else:
            print("No mean D values across regions to produce combined day-of-month plot.")

    except Exception as e:
        warnings.warn(f"Failed creating D-by-day-of-month plots: {e}")


# ----------------- top-level main -----------------
def main(args):
    ensure_output_dir()

    dir1 = args.input_dir1
    dir2 = args.input_dir2
    dir3 = args.input_dir3

    if not os.path.isdir(dir1):
        raise SystemExit(f"input_dir1 not found: {dir1}")

    if not os.path.isdir(dir2):
        raise SystemExit(f"input_dir2 not found: {dir2}")

    if not os.path.isdir(dir3):
        raise SystemExit(f"input_dir3 not found: {dir3}")

    res1 = process_region_folder(dir1, args, display_label=LABEL_CURRENT)
    res2 = process_region_folder(dir2, args, display_label=LABEL_CLEANER)

    res3 = process_imerg_folder(
        dir3,
        args,
        domain_lat_min=args.imerg_lat_min,
        domain_lat_max=args.imerg_lat_max,
        domain_lon_min=args.imerg_lon_min,
        domain_lon_max=args.imerg_lon_max,
    )

    print_region_stats(LABEL_CURRENT, res1)
    print_region_stats(LABEL_CLEANER, res2)
    print_region_stats(LABEL_IMERG, res3)

    try:
        plot_combined_D_timeseries(res1, res2, res3)
        plot_combined_R2_timeseries(res1, res2, res3)
    except Exception as e:
        warnings.warn(f"Failed to create combined timeseries plot: {e}")

    plot_daily_mmdd_combined(res1, res2, res3, args)

    try:
        plot_region_D_by_dom(res1, LABEL_CURRENT, COLOR_CURRENT)
        plot_region_D_by_dom(res2, LABEL_CLEANER, COLOR_CLEANER)
        plot_region_D_by_dom(res3, LABEL_IMERG, COLOR_IMERG)
        plot_combined_meanD_by_dayofmonth(res1, res2, res3)
    except Exception as e:
        warnings.warn(f"Failed creating D-by-day-of-month plots: {e}")

    return {
        "region1": res1,
        "region2": res2,
        "region3": res3,
        "output_folder": OUTPUT_DIR,
    }


# ---------- CLI ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare daily D for two model folders and one IMERG folder. "
            "Labels are Current, Cleaner and IMERG."
        )
    )

    parser.add_argument(
        "--input_dir1",
        type=str,
        default=DEFAULT_INPUT_DIR1,
        help="Folder for source 1, labelled Current, containing NetCDF files",
    )

    parser.add_argument(
        "--input_dir2",
        type=str,
        default=DEFAULT_INPUT_DIR2,
        help="Folder for source 2, labelled Cleaner, containing NetCDF files",
    )

    parser.add_argument(
        "--input_dir3",
        type=str,
        default=DEFAULT_INPUT_DIR3,
        help="Folder for IMERG HDF5 files",
    )

    parser.add_argument(
        "--hist_bins",
        type=int,
        default=DEFAULT_HIST_BINS,
    )

    parser.add_argument(
        "--percentile",
        type=float,
        default=DEFAULT_PERCENTILE,
    )

    parser.add_argument(
        "--nworkers",
        type=int,
        default=DEFAULT_NWORKERS,
    )

    parser.add_argument(
        "--fit_xmin",
        type=float,
        default=DEFAULT_FIT_XMIN,
    )

    parser.add_argument(
        "--fit_xmax",
        type=float,
        default=DEFAULT_FIT_XMAX,
    )

    parser.add_argument(
        "--imerg_lat_min",
        type=float,
        default=DEFAULT_IMERG_LAT_MIN,
        help="IMERG domain latitude minimum",
    )

    parser.add_argument(
        "--imerg_lat_max",
        type=float,
        default=DEFAULT_IMERG_LAT_MAX,
        help="IMERG domain latitude maximum",
    )

    parser.add_argument(
        "--imerg_lon_min",
        type=float,
        default=DEFAULT_IMERG_LON_MIN,
        help="IMERG domain longitude minimum",
    )

    parser.add_argument(
        "--imerg_lon_max",
        type=float,
        default=DEFAULT_IMERG_LON_MAX,
        help="IMERG domain longitude maximum",
    )

    args = parser.parse_args()

    out = main(args)

    import json

    print(
        json.dumps(
            {
                "summary": {
                    "Current_meanD": out["region1"]["meanD"],
                    "Current_stdD": out["region1"]["stdD"],
                    "Current_meanR2": mean_r2_from_results(out["region1"]["results"]),
                    "Cleaner_meanD": out["region2"]["meanD"],
                    "Cleaner_stdD": out["region2"]["stdD"],
                    "Cleaner_meanR2": mean_r2_from_results(out["region2"]["results"]),
                    "IMERG_meanD": out["region3"]["meanD"],
                    "IMERG_stdD": out["region3"]["stdD"],
                    "IMERG_meanR2": mean_r2_from_results(out["region3"]["results"]),
                    "output_folder": OUTPUT_DIR,
                }
            },
            indent=2,
        )
    )