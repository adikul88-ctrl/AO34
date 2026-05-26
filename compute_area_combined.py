#!/usr/bin/env python3
"""
compute_areas_independent.py

Independent script: re-runs heavy fractal computations (copied from compare_three_sources_daily_D.py),
computes linear fits on logL_theor/logL_obs for each day, analytically integrates the fitted line
over the fitted x-interval, and plots:

- per-MMDD scatter + fitted-lines with shaded area under the fitted line (one PNG per MMDD)
- Area vs time (union of model dates) with Control (blue), Historic (orange), IMERG (green, MMDD-mean)
- Area vs day-of-month (mean and ±1σ) similar to the D-by-day-of-month plot

Usage:
python3 compute_areas_independent.py --input_dir1 /path/to/control --input_dir2 /path/to/historic --input_dir3 /path/to/IMERG --nworkers 6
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

# ---------- defaults (kept same as your original) ----------
DEFAULT_INPUT_DIR1 = "/Users/adityakulkarni/Documents/MPhys /MphysAditya/control/Amazon/selected"
DEFAULT_INPUT_DIR2 = "/Users/adityakulkarni/Documents/MPhys /MphysAditya/historic/Amazon/selected"
DEFAULT_INPUT_DIR3 = "/Users/adityakulkarni/Documents/MPhys /Input_files"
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

VAR_CANDIDATES = ["pr", "precip", "precipitation", "tp", "precip_rate", "precipitation_rate"]

# ---------- utilities (copied) ----------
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
    if getattr(lon, 'ndim', 1) == 1 and getattr(lat, 'ndim', 1) == 1:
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

# ----------------- Model NetCDF folder processing (copied) -----------------
def read_model_timeslice(item):
    fname, tidx = item
    try:
        with xr.open_dataset(fname, decode_times=True) as ds:
            varname = detect_varname(ds)
            var = ds[varname]
            time_val = None
            if 'time' in var.dims:
                tsel = 0 if tidx is None else int(tidx)
                da = var.isel(time=tsel)
                if 'time' in ds.coords:
                    try:
                        time_val = ds['time'].isel(time=tsel).values
                    except Exception:
                        time_val = None
            else:
                da = var
                if 'time' in ds.coords:
                    try:
                        time_val = ds['time'].values
                    except Exception:
                        time_val = None
            latname = None; lonname = None
            for c in ds.coords:
                if 'lat' in c.lower():
                    latname = c; break
            for c in ds.coords:
                if 'lon' in c.lower():
                    lonname = c; break
            lat = ds[latname].values if latname else None
            lon = ds[lonname].values if lonname else None
            Lon2, Lat2 = _make_lonlat_mesh(lon, lat)
            p = da.values.astype(float)
            fv = da.attrs.get('_FillValue', None)
            if fv is not None:
                p = np.where(p == fv, np.nan, p)
            mv = da.attrs.get('missing_value', None)
            if mv is not None:
                p = np.where(p == mv, np.nan, p)
            units = da.attrs.get('units', '')
            if 'kg' in units and 'm-2' in units and 's-1' in units:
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
    Xf = Xg.ravel(); Yf = Yg.ravel(); Pf = P.ravel()
    valid = np.isfinite(Pf)
    if not np.any(valid):
        return None
    Xf = Xf[valid]; Yf = Yf[valid]; Pf = Pf[valid]
    xmin = Xf.min(); xmax = Xf.max(); ymin = Yf.min(); ymax = Yf.max()
    x0 = math.floor(xmin / target_res_m) * target_res_m
    y0 = math.floor(ymin / target_res_m) * target_res_m
    ix = np.floor((Xf - x0) / target_res_m).astype(int)
    iy = np.floor((Yf - y0) / target_res_m).astype(int)
    nx = int(ix.max() - ix.min() + 1); ny = int(iy.max() - iy.min() + 1)
    this_xmin = x0; this_xmax = x0 + nx * target_res_m
    this_ymin = y0; this_ymax = y0 + ny * target_res_m
    v = Pf[np.isfinite(Pf)]
    if v.size == 0:
        return None
    v_clip = np.clip(v, hist_min, hist_max - 1e-9)
    counts, _ = np.histogram(v_clip, bins=hist_bins)
    return (this_xmin, this_xmax, this_ymin, this_ymax, counts, int(v.size))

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
        Xf = Xg.ravel(); Yf = Yg.ravel(); Pf = P.ravel()
        valid = np.isfinite(Pf)
        if not np.any(valid):
            continue
        Xf = Xf[valid]; Yf = Yf[valid]; Pf = Pf[valid]
        ix = np.floor((Xf - ref_x0) / target_res_m).astype(int)
        iy = np.floor((Yf - ref_y0) / target_res_m).astype(int)
        mask_idx = (ix >= 0) & (ix < ref_nx) & (iy >= 0) & (iy < ref_ny)
        if not np.any(mask_idx):
            continue
        ix = ix[mask_idx]; iy = iy[mask_idx]; vals = Pf[mask_idx]
        pos_mask = np.isfinite(vals) & (vals > threshold)
        if not np.any(pos_mask):
            continue
        ixp = ix[pos_mask]; iyp = iy[pos_mask]
        lin = iyp * ref_nx + ixp
        uniq = np.unique(lin)
        local_flat = local.ravel()
        local_flat[uniq] = 1
    return local

def process_one_day_items(day, items_day, args, target_res_m=TARGET_RES_M_MODEL):
    """Return dict with D_estimate, D_std, slope, R2, n_positive_cells, logL_theor, logL_obs"""
    print(f"\nProcessing model day {day}: {len(items_day)} timeslices")
    hist_min = 0.0; hist_max = HIST_RANGE_MAX
    hist_bins = np.linspace(hist_min, hist_max, args.hist_bins + 1)
    aggregate_counts = np.zeros(len(hist_bins) - 1, dtype=np.int64)
    xmin_all = np.inf; ymin_all = np.inf; xmax_all = -np.inf; ymax_all = -np.inf
    tot_cells = 0

    with ProcessPoolExecutor(max_workers=args.nworkers) as exe:
        futures = {exe.submit(file_stats_for_pass1_item, it, target_res_m, hist_min, hist_max, hist_bins): it for it in items_day}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Pass1 ({day})"):
            try:
                res = fut.result()
            except Exception:
                continue
            if res is None:
                continue
            this_xmin, this_xmax, this_ymin, this_ymax, counts, nvals = res
            xmin_all = min(xmin_all, this_xmin); xmax_all = max(xmax_all, this_xmax)
            ymin_all = min(ymin_all, this_ymin); ymax_all = max(ymax_all, this_ymax)
            aggregate_counts += counts
            tot_cells += nvals

    if tot_cells == 0:
        warnings.warn(f"No valid cells found for day {day}.")
        return {"day": day, "D_estimate": np.nan, "D_std": np.nan, "slope": np.nan, "R2": np.nan, "n_positive_cells": 0}

    cum = np.cumsum(aggregate_counts); total = cum[-1]
    pct_cut_idx = np.searchsorted(cum, (args.percentile / 100.0) * total)
    p_thresh = hist_bins[-1] if pct_cut_idx >= len(hist_bins)-1 else 0.5*(hist_bins[pct_cut_idx]+hist_bins[min(pct_cut_idx+1,len(hist_bins)-1)])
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
            if not chunk: continue
            futures.append(exe.submit(file_chunk_pool_to_local_binary_items, chunk, target_res_m, ref_x0, ref_y0, ref_nx, ref_ny, p_thresh))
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
        return {"day": day, "D_estimate": np.nan, "D_std": np.nan, "slope": np.nan, "R2": np.nan, "n_positive_cells": npos}
    bins = np.arange(dxy, rmax + dxy, 2*dxy)
    params = {"dxy": float(dxy), "cnv_idx": pooled_binary, "rmax": float(rmax), "bins": bins,
              "periodic_BCs": False, "periodic_zonal": False, "clustering_algo": False,
              "binomial_continuous": False, "binomial_discrete": True, "edge_mode": 'besag'}
    # Organization indices calculation - rely on your organization_indices._compute_organization_indices
    try:
        import organization_indices as orgidx
    except Exception:
        raise SystemExit("organization_indices module not found. Place it in PYTHONPATH.")
    res = orgidx._compute_organization_indices(params)
    Besag_theor_norm = res["Besag_theor"]; Besag_obs_norm = res["Besag_obs"]
    L_theor = Besag_theor_norm * rmax; L_obs = Besag_obs_norm * rmax
    logL_theor = np.log10(L_theor); logL_obs = np.log10(L_obs)
    valid_all = np.isfinite(logL_theor) & np.isfinite(logL_obs) & (L_obs > 0)
    fit_mask = valid_all & (logL_theor >= args.fit_xmin) & (logL_theor <= args.fit_xmax)
    if np.sum(fit_mask) >= 3:
        x = logL_theor[fit_mask]; y = logL_obs[fit_mask]
    else:
        n = len(bins); i0 = max(1, int(0.05 * n)); i1 = min(n - 2, int(0.75 * n))
        ix = np.arange(i0, i1 + 1)
        x = np.log10(L_theor[ix]); y = np.log10(L_obs[ix])
        valid = np.isfinite(x) & np.isfinite(y) & (y > 0)
        x = x[valid]; y = y[valid]
    if x.size < 3:
        return {"day": day, "D_estimate": np.nan, "D_std": np.nan, "slope": np.nan, "R2": np.nan, "n_positive_cells": npos,
                "logL_theor": logL_theor.tolist(), "logL_obs": logL_obs.tolist()}
    slope, intercept = np.polyfit(x, y, 1); D = 2.0 * slope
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

    return {"day": day, "D_estimate": float(D), "D_std": float(D_std), "slope": float(slope), "R2": float(r2),
            "n_positive_cells": npos, "p95": float(p_thresh), "logL_theor": logL_theor.tolist(), "logL_obs": logL_obs.tolist()}

def build_items_from_folder(folder):
    pattern = os.path.join(folder, "*.nc")
    files = sorted(glob.glob(pattern))
    items = []
    item_to_datetime = {}
    for fn in files:
        try:
            ds = xr.open_dataset(fn, decode_times=True)
            varname = detect_varname(ds)
            if 'time' in ds.coords and 'time' in ds[varname].dims:
                ntime = ds.dims['time']
                for ti in range(ntime):
                    try:
                        time_val = np.datetime64(ds['time'].isel(time=ti).values)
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

def process_region_folder(region_path, args):
    region_name = os.path.basename(region_path.rstrip("/"))
    items, item_to_datetime = build_items_from_folder(region_path)
    if not items:
        return {"region_name": region_name, "region_path": region_path, "results": [], "meanD": float('nan'), "stdD": float('nan')}
    items_by_day = {}
    for it in items:
        tval = item_to_datetime.get(it)
        daystr = None
        if tval is not None:
            try:
                dt = np.datetime_as_string(tval, unit='s')
                daystr = datetime.datetime.strptime(dt[:10], "%Y-%m-%d").strftime("%Y%m%d")
            except Exception:
                try:
                    py_dt = np.datetime64(tval).astype('M8[s]').astype(datetime.datetime)
                    daystr = py_dt.strftime("%Y%m%d")
                except Exception:
                    daystr = None
        if daystr is None:
            base = os.path.basename(it[0])
            m = re.search(r'(\d{8})', base)
            daystr = m.group(1) if m else "unknown"
        items_by_day.setdefault(daystr, []).append(it)

    days = sorted(items_by_day.keys())
    region_results = []
    for day in tqdm(days, desc=f"Days ({region_name})"):
        items_day = sorted(items_by_day[day])
        res = process_one_day_items(day, items_day, args, target_res_m=TARGET_RES_M_MODEL)
        region_results.append(res)

    Ds = np.array([r["D_estimate"] for r in region_results], dtype=float)
    valid_mask = np.isfinite(Ds)
    meanD = float(np.nanmean(Ds)) if np.any(valid_mask) else float('nan')
    stdD = float(np.nanstd(Ds, ddof=0)) if np.any(valid_mask) else float('nan')

    # optionally save per-region timeseries plots (kept minimal)
    return {"region_name": region_name, "region_path": region_path, "results": region_results, "meanD": meanD, "stdD": stdD}

# ----------------- IMERG processing (copied) -----------------
def find_dataset_names(h5):
    precip_names = []; lat_names = []; lon_names = []
    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            lname = name.lower()
            if 'precip' in lname or 'rain' in lname:
                precip_names.append(name)
            if 'lat' in lname and ('itude' in lname or 'grid' in lname or lname.endswith('lat')):
                lat_names.append(name)
            if 'lon' in lname and ('itude' in lname or 'grid' in lname or lname.endswith('lon')):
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
    raise ValueError(f"Could not align precip (shape {p.shape}) to grid (target {target}). Orig {precip.shape}")

def read_imerg_precip_latlon(fname):
    with h5py.File(fname, 'r') as f:
        pnames, lnames, gnames = find_dataset_names(f)
        if not pnames:
            raise ValueError(f"No precipitation dataset found in {fname}; keys: {list(f.keys())}")
        precip_name = None
        for pn in pnames:
            if 'precipitation' in pn.lower() or 'precip' in pn.lower():
                precip_name = pn; break
        if precip_name is None:
            precip_name = pnames[0]
        precip = f[precip_name][()]
        lat = None; lon = None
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

def file_stats_for_pass1_imerg(fname, domain_lat_min, domain_lat_max, domain_lon_min, domain_lon_max,
                         target_res_m, hist_min, hist_max, hist_bins):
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
    mask_box = (Lat2 >= domain_lat_min) & (Lat2 <= domain_lat_max) & (Lon2 >= domain_lon_min) & (Lon2 <= domain_lon_max)
    if not np.any(mask_box):
        return None
    Xg, Yg = project_plate_carree_meters(Lon2, Lat2)
    Psub = np.where(mask_box, precip, np.nan)
    Xsub = np.where(mask_box, Xg, np.nan)
    Ysub = np.where(mask_box, Yg, np.nan)
    Xf = Xsub.ravel(); Yf = Ysub.ravel(); Pf = Psub.ravel()
    valid = np.isfinite(Pf)
    if not np.any(valid):
        return None
    Xf = Xf[valid]; Yf = Yf[valid]; Pf = Pf[valid]
    xmin = Xf.min(); xmax = Xf.max()
    ymin = Yf.min(); ymax = Yf.max()
    x0 = math.floor(xmin / target_res_m) * target_res_m
    y0 = math.floor(ymin / target_res_m) * target_res_m
    ix = np.floor((Xf - x0) / target_res_m).astype(int)
    iy = np.floor((Yf - y0) / target_res_m).astype(int)
    nx = int(ix.max() - ix.min() + 1)
    ny = int(iy.max() - iy.min() + 1)
    this_xmin = x0; this_xmax = x0 + nx * target_res_m
    this_ymin = y0; this_ymax = y0 + ny * target_res_m
    v = Pf[np.isfinite(Pf)]
    if v.size == 0:
        return None
    v_clip = np.clip(v, hist_min, hist_max - 1e-9)
    counts, _ = np.histogram(v_clip, bins=hist_bins)
    return (this_xmin, this_xmax, this_ymin, this_ymax, counts, int(v.size))

def file_chunk_pool_to_local_binary_imerg(file_list, domain_lat_min, domain_lat_max, domain_lon_min, domain_lon_max,
                                    target_res_m, ref_x0, ref_y0, ref_nx, ref_ny, threshold):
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
        mask = (Lat2 >= domain_lat_min) & (Lat2 <= domain_lat_max) & (Lon2 >= domain_lon_min) & (Lon2 <= domain_lon_max)
        if not np.any(mask):
            continue
        Xg, Yg = project_plate_carree_meters(Lon2, Lat2)
        Psub = np.where(mask, precip, np.nan)
        Xsub = np.where(mask, Xg, np.nan)
        Ysub = np.where(mask, Yg, np.nan)
        Xf = Xsub.ravel(); Yf = Ysub.ravel(); Pf = Psub.ravel()
        valid = np.isfinite(Pf)
        if not np.any(valid):
            continue
        Xf = Xf[valid]; Yf = Yf[valid]; Pf = Pf[valid]
        ix = np.floor((Xf - ref_x0) / target_res_m).astype(int)
        iy = np.floor((Yf - ref_y0) / target_res_m).astype(int)
        mask_idx = (ix >= 0) & (ix < ref_nx) & (iy >= 0) & (iy < ref_ny)
        if not np.any(mask_idx):
            continue
        ix = ix[mask_idx]; iy = iy[mask_idx]; vals = Pf[mask_idx]
        pos_mask = np.isfinite(vals) & (vals > threshold)
        if not np.any(pos_mask):
            continue
        ixp = ix[pos_mask]; iyp = iy[pos_mask]
        lin = iyp * ref_nx + ixp
        uniq = np.unique(lin)
        local_flat = local.ravel()
        local_flat[uniq] = 1
    return local

def extract_date_from_filename(fname):
    base = os.path.basename(fname)
    m = re.search(r'(\d{8})-S', base)
    if m:
        return m.group(1)
    m2 = re.search(r'(\d{8})', base)
    return m2.group(1) if m2 else None

def process_one_day_imerg(day, files_day, args, domain_lat_min, domain_lat_max, domain_lon_min, domain_lon_max):
    """IMERG two-pass for a given day; returns dict similar to model process_one_day_items"""
    print(f"\nProcessing IMERG day {day}: {len(files_day)} files")
    hist_min = 0.0; hist_max = HIST_RANGE_MAX
    hist_bins = np.linspace(hist_min, hist_max, args.hist_bins + 1)
    aggregate_counts = np.zeros(len(hist_bins) - 1, dtype=np.int64)
    xmin_all = np.inf; ymin_all = np.inf; xmax_all = -np.inf; ymax_all = -np.inf
    tot_cells = 0

    with ProcessPoolExecutor(max_workers=args.nworkers) as exe:
        futures = {exe.submit(file_stats_for_pass1_imerg, f, domain_lat_min, domain_lat_max, domain_lon_min, domain_lon_max, TARGET_RES_M_IMERG, hist_min, hist_max, hist_bins): f for f in files_day}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"IMERG Pass1 ({day})"):
            try:
                res = fut.result()
            except Exception:
                continue
            if res is None:
                continue
            this_xmin, this_xmax, this_ymin, this_ymax, counts, nvals = res
            xmin_all = min(xmin_all, this_xmin); xmax_all = max(xmax_all, this_xmax)
            ymin_all = min(ymin_all, this_ymin); ymax_all = max(ymax_all, this_ymax)
            aggregate_counts += counts
            tot_cells += nvals

    if tot_cells == 0:
        warnings.warn(f"No valid IMERG cells found for day {day}.")
        return {"day": day, "D_estimate": np.nan, "D_std": np.nan, "slope": np.nan, "R2": np.nan, "n_positive_cells": 0}

    cum = np.cumsum(aggregate_counts); total = cum[-1]
    pct_cut_idx = np.searchsorted(cum, (args.percentile / 100.0) * total)
    p_thresh = hist_bins[-1] if pct_cut_idx >= len(hist_bins)-1 else 0.5*(hist_bins[pct_cut_idx]+hist_bins[min(pct_cut_idx+1,len(hist_bins)-1)])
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
            if len(chunk) == 0: continue
            futures.append(exe.submit(file_chunk_pool_to_local_binary_imerg, chunk, domain_lat_min, domain_lat_max, domain_lon_min, domain_lon_max, TARGET_RES_M_IMERG, ref_x0, ref_y0, ref_nx, ref_ny, p_thresh))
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
        return {"day": day, "D_estimate": np.nan, "D_std": np.nan, "slope": np.nan, "R2": np.nan, "n_positive_cells": npos}
    bins = np.arange(dxy, rmax + dxy, 2*dxy)
    params = {"dxy": float(dxy), "cnv_idx": pooled_binary, "rmax": float(rmax), "bins": bins,
              "periodic_BCs": False, "periodic_zonal": False, "clustering_algo": False,
              "binomial_continuous": False, "binomial_discrete": True, "edge_mode": 'besag'}
    try:
        import organization_indices as orgidx
    except Exception:
        raise SystemExit("organization_indices module not found. Place it in PYTHONPATH.")
    res = orgidx._compute_organization_indices(params)
    Besag_theor_norm = res["Besag_theor"]; Besag_obs_norm = res["Besag_obs"]
    L_theor = Besag_theor_norm * rmax; L_obs = Besag_obs_norm * rmax
    logL_theor = np.log10(L_theor); logL_obs = np.log10(L_obs)
    valid_all = np.isfinite(logL_theor) & np.isfinite(logL_obs) & (L_obs > 0)
    fit_mask = valid_all & (logL_theor >= args.fit_xmin) & (logL_theor <= args.fit_xmax)
    if np.sum(fit_mask) >= 3:
        x = logL_theor[fit_mask]; y = logL_obs[fit_mask]
    else:
        n = len(bins); i0 = max(1, int(0.05 * n)); i1 = min(n - 2, int(0.75 * n))
        ix = np.arange(i0, i1 + 1)
        x = np.log10(L_theor[ix]); y = np.log10(L_obs[ix])
        valid = np.isfinite(x) & np.isfinite(y) & (y > 0)
        x = x[valid]; y = y[valid]
    if x.size < 3:
        return {"day": day, "D_estimate": np.nan, "D_std": np.nan, "slope": np.nan, "R2": np.nan, "n_positive_cells": npos,
                "logL_theor": logL_theor.tolist(), "logL_obs": logL_obs.tolist()}
    slope, intercept = np.polyfit(x, y, 1); D = 2.0 * slope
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

    return {"day": day, "D_estimate": float(D), "D_std": float(D_std), "slope": float(slope), "R2": float(r2),
            "n_positive_cells": npos, "p95": float(p_thresh), "logL_theor": logL_theor.tolist(), "logL_obs": logL_obs.tolist()}

def process_imerg_folder(imerg_folder, args, domain_lat_min=DEFAULT_IMERG_LAT_MIN, domain_lat_max=DEFAULT_IMERG_LAT_MAX,
                         domain_lon_min=DEFAULT_IMERG_LON_MIN, domain_lon_max=DEFAULT_IMERG_LON_MAX):
    pattern = os.path.join(imerg_folder, "3B-HHR.MS.MRG.3IMERG.*.HDF5")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No IMERG files found with pattern {pattern}")
        return {"region_name": os.path.basename(imerg_folder.rstrip("/")), "region_path": imerg_folder, "results": [], "meanD": float('nan'), "stdD": float('nan')}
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
        res = process_one_day_imerg(day, files_day, args, domain_lat_min, domain_lat_max, domain_lon_min, domain_lon_max)
        results.append(res)
    Ds = np.array([r["D_estimate"] for r in results], dtype=float)
    valid_mask = np.isfinite(Ds)
    meanD = float(np.nanmean(Ds)) if np.any(valid_mask) else float('nan')
    stdD = float(np.nanstd(Ds, ddof=0)) if np.any(valid_mask) else float('nan')
    return {"region_name": os.path.basename(imerg_folder.rstrip("/")), "region_path": imerg_folder, "results": results, "meanD": meanD, "stdD": stdD}

# ----------------- helpers for MMDD/day-of-month -----------------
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

# ----------------- fitting / area utilities -----------------
def fit_line_from_logs(logL_theor, logL_obs, fit_xmin, fit_xmax):
    """
    Mirror the selection logic used in processing functions to pick fit points.
    Returns (slope, intercept, x1, x2) or (None,...) if not possible.
    """
    lt = np.asarray(logL_theor, dtype=float).flatten()
    lo = np.asarray(logL_obs, dtype=float).flatten()
    ok = np.isfinite(lt) & np.isfinite(lo) & (10**lo > 0)
    if not np.any(ok):
        return (None, None, None, None)
    lt = lt[ok]; lo = lo[ok]
    fit_mask = (lt >= fit_xmin) & (lt <= fit_xmax)
    if np.sum(fit_mask) >= 3:
        x = lt[fit_mask]; y = lo[fit_mask]
    else:
        n = lt.size
        if n < 3:
            return (None, None, None, None)
        i0 = max(1, int(0.05 * n)); i1 = min(n - 2, int(0.75 * n))
        ix = np.arange(i0, i1 + 1)
        x = lt[ix]; y = lo[ix]
        valid = np.isfinite(x) & np.isfinite(y) & (10**y > 0)
        x = x[valid]; y = y[valid]
        if x.size < 3:
            return (None, None, None, None)
    slope, intercept = np.polyfit(x, y, 1)
    # integration bounds: clamp to requested fit_xmin/fit_xmax where sensible
    x1 = max(np.min(x), fit_xmin)
    x2 = min(np.max(x), fit_xmax)
    if x2 <= x1:
        x1 = np.min(x); x2 = np.max(x)
        if x2 <= x1:
            return (None, None, None, None)
    return (float(slope), float(intercept), float(x1), float(x2))

def area_under_line(slope, intercept, x1, x2):
    if slope is None or intercept is None or x1 is None or x2 is None:
        return np.nan
    return 0.5 * slope * (x2**2 - x1**2) + intercept * (x2 - x1)

# ----------------- higher-level area workflows -----------------
def compute_areas_from_results(region_res, fit_xmin, fit_xmax):
    """
    For region_res (returned by process_region_folder/process_imerg_folder),
    compute area per day: return list of tuples (daystr, area, slope, intercept, x1, x2)
    """
    out = []
    for r in region_res.get("results", []):
        day = r.get("day")
        lt = r.get("logL_theor", None)
        lo = r.get("logL_obs", None)
        if not lt or not lo:
            out.append((day, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        slope, intercept, x1, x2 = fit_line_from_logs(np.array(lt, dtype=float), np.array(lo, dtype=float), fit_xmin, fit_xmax)
        if slope is None:
            out.append((day, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        area = area_under_line(slope, intercept, x1, x2)
        out.append((day, float(area), float(slope), float(intercept), float(x1), float(x2)))
    return out

def mmdd_mean_from_dayarea_list(dayarea_list):
    """
    Input list of (daystr, area, ...)
    Return: mmdd_lists (dict mmdd -> list of areas), mmdd_mean (dict mmdd -> mean area)
    """
    mmmap = defaultdict(list)
    for daystr, area, *rest in dayarea_list:
        if not daystr:
            continue
        md = monthday_from_daystr(daystr)
        if not md:
            continue
        if np.isfinite(area):
            mmmap[md].append(area)
    mm_mean = {}
    for mm, vals in mmmap.items():
        mm_mean[mm] = float(np.nanmean(vals)) if vals else np.nan
    return mmmap, mm_mean

def union_model_dates(res1, res2, res3):
    dates = set()
    def collect(region_res):
        for r in region_res.get("results", []):
            day = r.get("day")
            if not day:
                continue
            try:
                dt = datetime.datetime.strptime(day, "%Y%m%d")
            except Exception:
                try:
                    dt = datetime.datetime.strptime(day[:10], "%Y-%m-%d")
                except Exception:
                    continue
            dates.add(dt)
    collect(res1); collect(res2)
    if not dates:
        collect(res3)
    return sorted(list(dates))

# ----------------- plotting helpers -----------------
COLORS = {'control': 'tab:blue', 'historic': 'tab:orange', 'imerg': 'tab:green'}

def plot_area_vs_time(control_list, historic_list, imerg_mm_mean, xdates, outname="area_vs_time_Control_Historic_IMERG.png"):
    # map lists to dict date->area
    def to_dict(daylist):
        dd = {}
        for day, area, *rest in daylist:
            if not day:
                continue
            try:
                dt = datetime.datetime.strptime(day, "%Y%m%d")
            except Exception:
                try:
                    dt = datetime.datetime.strptime(day[:10], "%Y-%m-%d")
                except Exception:
                    continue
            dd[dt] = area
        return dd
    cdict = to_dict(control_list)
    hdict = to_dict(historic_list)
    x = xdates
    cseries = [cdict.get(dt, np.nan) for dt in x]
    hseries = [hdict.get(dt, np.nan) for dt in x]
    imerg_series = [imerg_mm_mean.get(dt.strftime("%m%d"), np.nan) for dt in x]

    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(x, cseries, '-o', color=COLORS['control'], label='Control')
    ax.plot(x, hseries, '-o', color=COLORS['historic'], label='Historic')
    ax.plot(x, imerg_series, '-o', color=COLORS['imerg'], label='IMERG (MMDD mean)')
    ax.set_xlabel('Day'); ax.set_ylabel('Area (integral of fitted line)')
    ax.set_title('Area under fitted line vs time (Control / Historic / IMERG MMDD-mean)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=25)
    ax.grid(True); ax.legend(loc='upper right')
    plt.tight_layout(); plt.savefig(outname, dpi=200); plt.close()
    print(f"Saved Area vs time -> {outname}")

def plot_per_mmdd_shaded(mm, rlist_control, rlist_historic, rlist_imerg, fit_xmin, fit_xmax, outname=None):
    """
    Concatenate log arrays across years for each region for given MMDD, plot scatter, fit line and shade area.
    """
    plt.figure(figsize=(8,7)); ax = plt.gca()
    label_map = [("Control", rlist_control, COLORS['control']),
                 ("Historic", rlist_historic, COLORS['historic']),
                 ("IMERG", rlist_imerg, COLORS['imerg'])]
    plotted = False
    for label, rlist, color in label_map:
        if not rlist:
            continue
        log_theor = []
        log_obs = []
        for r in rlist:
            lt = r.get("logL_theor", [])
            lo = r.get("logL_obs", [])
            if lt and lo and (len(lt) == len(lo)):
                try:
                    log_theor.append(np.array(lt, dtype=float))
                    log_obs.append(np.array(lo, dtype=float))
                except Exception:
                    continue
        if not log_theor:
            continue
        logL_theor = np.concatenate([a.flatten() for a in log_theor])
        logL_obs = np.concatenate([a.flatten() for a in log_obs])
        ok = np.isfinite(logL_theor) & np.isfinite(logL_obs) & (10**logL_obs > 0)
        logL_theor = logL_theor[ok]; logL_obs = logL_obs[ok]
        if logL_theor.size == 0:
            continue
        plotted = True
        ax.scatter(logL_theor, logL_obs, s=20, alpha=0.45, label=f"{label} points", color=color)
        slope, intercept, x1, x2 = fit_line_from_logs(logL_theor, logL_obs, fit_xmin, fit_xmax)
        if slope is None:
            ax.text(0.02, 0.95, f"{label}: insufficient fit", transform=ax.transAxes, va='top', ha='left', color=color)
            continue
        xp = np.linspace(np.min(logL_theor), np.max(logL_theor), 200)
        ax.plot(xp, slope * xp + intercept, '-', color=color, lw=2, label=f"{label} fit (D={2*slope:.3f})")
        xa = np.linspace(x1, x2, 200)
        ya = slope * xa + intercept
        base = np.min(logL_obs) - 0.2 * abs(np.min(logL_obs)) if np.isfinite(np.min(logL_obs)) else 0.0
        ax.fill_between(xa, ya, base, alpha=0.12, color=color, label=f"{label} area")
    if not plotted:
        return
    try:
        display_dt = datetime.datetime.strptime(mm, "%m%d")
        display_label = display_dt.strftime("%b %d")
    except Exception:
        display_label = mm
    ax.set_xlabel('log10(L_theor)'); ax.set_ylabel('log10(L_obs)')
    ax.set_title(f'Per-MMDD area & fits: {mm} ({display_label}) — Control vs Historic vs IMERG')
    ax.grid(True); ax.legend(loc='lower right')
    if outname is None:
        outname = f"area_MMDD_{mm}_Control_Historic_IMERG.png"
    plt.tight_layout(); plt.savefig(outname, dpi=200); plt.close()
    print(f"Saved per-MMDD area plot -> {outname}")

def plot_area_by_day_of_month(control_list, historic_list, imerg_mm_mean, outname="area_by_dayofmonth_Control_Historic_IMERG.png"):
    """
    Similar to D-by-day-of-month plot: compute mean & std of area by DOM for control/historic,
    and for IMERG use mmdd_mean.
    """
    def collect_dom_map(daylist):
        dom_map = defaultdict(list)
        for daystr, area, *rest in daylist:
            if not daystr or not np.isfinite(area):
                continue
            dom = day_of_month_from_daystr(daystr)
            if dom is None:
                continue
            dom_map[dom].append(area)
        return dom_map

    dom1 = collect_dom_map(control_list)
    dom2 = collect_dom_map(historic_list)
    # convert imerg_mm_mean (mmdd->mean) to dom->values (mean used)
    dom3_map = defaultdict(list)
    for mm, meanarea in imerg_mm_mean.items():
        try:
            dt = datetime.datetime.strptime(mm, "%m%d")
            dom = dt.day
            if np.isfinite(meanarea):
                dom3_map[dom].append(meanarea)
        except Exception:
            continue

    days = np.arange(1, 32)
    def mean_std_from_dom_map(dom_map):
        means = []
        stds = []
        for d in days:
            vals = dom_map.get(d, [])
            if vals:
                arr = np.array(vals, dtype=float)
                means.append(np.nanmean(arr)); stds.append(np.nanstd(arr, ddof=0))
            else:
                means.append(np.nan); stds.append(np.nan)
        return np.array(means), np.array(stds)

    m1, s1 = mean_std_from_dom_map(dom1)
    m2, s2 = mean_std_from_dom_map(dom2)
    m3, s3 = mean_std_from_dom_map(dom3_map)

    any_valid = np.isfinite(m1).any() or np.isfinite(m2).any() or np.isfinite(m3).any()
    if not any_valid:
        print("No area-by-day-of-month data to plot.")
        return
    fig, ax = plt.subplots(figsize=(11,5))
    if np.isfinite(m1).any():
        ax.plot(days, m1, '-o', color=COLORS['control'], label='Control mean')
        ax.fill_between(days, m1 - s1, m1 + s1, alpha=0.12, color=COLORS['control'])
    if np.isfinite(m2).any():
        ax.plot(days, m2, '-o', color=COLORS['historic'], label='Historic mean')
        ax.fill_between(days, m2 - s2, m2 + s2, alpha=0.12, color=COLORS['historic'])
    if np.isfinite(m3).any():
        ax.plot(days, m3, '-o', color=COLORS['imerg'], label='IMERG mean (MMDD)')
        ax.fill_between(days, m3 - s3, m3 + s3, alpha=0.12, color=COLORS['imerg'])
    ax.set_xlabel('Day of month'); ax.set_ylabel('Area (integral)')
    ax.set_title('Area by day-of-month (years ignored) — Control / Historic / IMERG (MMDD mean)')
    ax.set_xlim(0.5, 31.5); ax.grid(True); ax.legend(loc='upper right')
    plt.tight_layout(); plt.savefig(outname, dpi=200); plt.close()
    print(f"Saved area-by-day-of-month -> {outname}")

# ----------------- main -----------------
def main(args):
    # validate paths
    for p in (args.input_dir1, args.input_dir2, args.input_dir3):
        if not os.path.isdir(p):
            raise SystemExit(f"Input directory not found: {p}")

    # run heavy computations independently
    print("Processing Control region (this will run heavy computations)...")
    res1 = process_region_folder(args.input_dir1, args)
    print("Processing Historic region (this will run heavy computations)...")
    res2 = process_region_folder(args.input_dir2, args)
    print("Processing IMERG region (this will run heavy computations)...")
    res3 = process_imerg_folder(args.input_dir3, args,
                                domain_lat_min=args.imerg_lat_min,
                                domain_lat_max=args.imerg_lat_max,
                                domain_lon_min=args.imerg_lon_min,
                                domain_lon_max=args.imerg_lon_max)

    # compute areas per day
    print("Computing areas (Control)...")
    areas1 = compute_areas_from_results(res1, args.fit_xmin, args.fit_xmax)
    print("Computing areas (Historic)...")
    areas2 = compute_areas_from_results(res2, args.fit_xmin, args.fit_xmax)
    print("Computing areas (IMERG)...")
    areas3 = compute_areas_from_results(res3, args.fit_xmin, args.fit_xmax)

    # IMERG: MMDD mean mapping (ignores year)
    mm_lists_3, mm_mean_3 = mmdd_mean_from_dayarea_list(areas3)

    # x-axis union of model dates (Control & Historic)
    xdates = union_model_dates(res1, res2, res3)

    # produce Area vs time plot (IMERG plotted as MMDD mean aligned with model dates)
    plot_area_vs_time(areas1, areas2, mm_mean_3, xdates, outname="area_vs_time_Control_Historic_IMERG.png")

    # produce per-MMDD shaded plots
    def group_results_by_mmdd(region_res):
        mmmap = defaultdict(list)
        for r in region_res.get("results", []):
            mm = monthday_from_daystr(r.get("day"))
            if mm:
                mmmap[mm].append(r)
        return mmmap

    mm1 = group_results_by_mmdd(res1)
    mm2 = group_results_by_mmdd(res2)
    mm3 = group_results_by_mmdd(res3)
    all_mm = sorted(set(list(mm1.keys()) + list(mm2.keys()) + list(mm3.keys())))
    for mm in all_mm:
        r1 = mm1.get(mm, [])
        r2 = mm2.get(mm, [])
        r3 = mm3.get(mm, [])
        # skip if no logs
        def has_logs(rr):
            return bool(rr.get("logL_theor") and rr.get("logL_obs"))
        if not any(has_logs(r) for r in (r1 + r2 + r3)):
            continue
        outname = f"area_MMDD_{mm}_Control_Historic_IMERG.png"
        plot_per_mmdd_shaded(mm, r1, r2, r3, args.fit_xmin, args.fit_xmax, outname=outname)

    # area by day-of-month timeseries plot (means + ±1σ)
    plot_area_by_day_of_month(areas1, areas2, mm_mean_3, outname="area_by_dayofmonth_Control_Historic_IMERG.png")

    # optionally save results as CSV summary (day, area) for each region
    try:
        def save_dayarea_csv(dayarea_list, outfn):
            with open(outfn, 'w') as f:
                f.write("day,area,slope,intercept,x1,x2\n")
                for day, area, slope, intercept, x1, x2 in dayarea_list:
                    f.write(f"{day},{area},{slope},{intercept},{x1},{x2}\n")
        save_dayarea_csv(areas1, "areas_Control.csv")
        save_dayarea_csv(areas2, "areas_Historic.csv")
        save_dayarea_csv(areas3, "areas_IMERG.csv")
        print("Saved CSV summaries: areas_Control.csv, areas_Historic.csv, areas_IMERG.csv")
    except Exception as e:
        warnings.warn(f"Failed saving CSVs: {e}")

    print("All done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Independent area-under-fitted-line computation and plots for Control, Historic, and IMERG (IMERG aligned by MMDD).")
    parser.add_argument("--input_dir1", type=str, default=DEFAULT_INPUT_DIR1, help="Control region folder (NetCDF files)")
    parser.add_argument("--input_dir2", type=str, default=DEFAULT_INPUT_DIR2, help="Historic region folder (NetCDF files)")
    parser.add_argument("--input_dir3", type=str, default=DEFAULT_INPUT_DIR3, help="IMERG folder (HDF5 files)")
    parser.add_argument("--hist_bins", type=int, default=DEFAULT_HIST_BINS)
    parser.add_argument("--percentile", type=float, default=DEFAULT_PERCENTILE)
    parser.add_argument("--nworkers", type=int, default=DEFAULT_NWORKERS)
    parser.add_argument("--fit_xmin", type=float, default=DEFAULT_FIT_XMIN)
    parser.add_argument("--fit_xmax", type=float, default=DEFAULT_FIT_XMAX)
    parser.add_argument("--imerg_lat_min", type=float, default=DEFAULT_IMERG_LAT_MIN)
    parser.add_argument("--imerg_lat_max", type=float, default=DEFAULT_IMERG_LAT_MAX)
    parser.add_argument("--imerg_lon_min", type=float, default=DEFAULT_IMERG_LON_MIN)
    parser.add_argument("--imerg_lon_max", type=float, default=DEFAULT_IMERG_LON_MAX)
    args = parser.parse_args()
    main(args)