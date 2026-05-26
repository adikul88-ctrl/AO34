#!/usr/bin/env python3
"""
compute_model_twofold_regions_daily_D_with_combined_dayplots.py

Process two region folders (each containing NetCDF timeslice files) and produce:
 - separate per-region daily D vs Day plots with error bars, mean lines and ±1σ shading
 - per-day combined scatter+fit plots for ITCZ and Amazon
 - all plots saved in a newly created folder called ITCZvsAmazon_Final

Usage example:
  python compute_model_twofold_regions_daily_D_with_combined_dayplots.py \
    --input_dir1 "/full/path/to/ITCZ/folder" \
    --input_dir2 "/full/path/to/Amazon/folder" \
    --nworkers 12 \
    --output_plot "L_loglog_fit_orgidx_daily.png"
"""

import os
import glob
import math
import argparse
import warnings
import re
import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm

import organization_indices as orgidx

# ---------- defaults ----------
DEFAULT_INPUT_DIR1 = "/Users/adityakulkarni/Documents/MPhys /MphysAditya/historic/ITCZ/selected"
DEFAULT_INPUT_DIR2 = "/Users/adityakulkarni/Documents/MPhys /MphysAditya/historic/Amazon/selected"
DEFAULT_HIST_BINS = 2000
HIST_RANGE_MAX = 100.0   # mm/hr
TARGET_RES_M = 10000.0   # meters
DEFAULT_PERCENTILE = 99.7
DEFAULT_NWORKERS = max(1, min(12, (os.cpu_count() or 4) - 1))
DEFAULT_FIT_XMIN = 4.4
DEFAULT_FIT_XMAX = 5.25

OUTPUT_DIR = "ITCZvsAmazon_Final"

# ---------- plotting style ----------
PLOT_LABEL_FONTSIZE = 13
PLOT_TICK_FONTSIZE = 12
PLOT_LEGEND_FONTSIZE = 12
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


def output_plot_with_suffix(base_output_plot, suffix):
    base = os.path.basename(base_output_plot)

    if base.lower().endswith(".png"):
        filename = base[:-4] + suffix + ".png"
    else:
        filename = base + suffix + ".png"

    return output_path(filename)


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


def read_model_timeslice(item):
    """
    item: (fname, time_index_or_None)

    returns:
        precip2d, Lat2, Lon2, time
        or None on failure
    """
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

            # convert kg m-2 s-1 -> mm hr-1
            if "kg" in units and "m-2" in units and "s-1" in units:
                p = p * 3600.0

            return p, Lat2, Lon2, time_val

    except Exception as e:
        warnings.warn(f"read_model_timeslice: failed for {fname} (tidx={tidx}): {e}")

    return None


def project_plate_carree_meters(lon2d, lat2d):
    mean_lat = np.nanmean(lat2d)

    meters_per_deg_lon = 111320.0 * math.cos(math.radians(mean_lat))
    meters_per_deg_lat = 110574.0

    x = (lon2d - np.mean(lon2d)) * meters_per_deg_lon
    y = (lat2d - np.mean(lat2d)) * meters_per_deg_lat

    return x, y


# ---------- pass1 / pass2 ----------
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


def file_chunk_pool_to_local_binary_items(
    file_list,
    target_res_m,
    ref_x0,
    ref_y0,
    ref_nx,
    ref_ny,
    threshold,
):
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


# ---------- per-day runner ----------
def process_one_day_items(day, items_day, args):
    print(f"\nProcessing day {day}: {len(items_day)} timeslices")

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
                TARGET_RES_M,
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

    ref_x0 = math.floor(xmin_all / TARGET_RES_M) * TARGET_RES_M
    ref_y0 = math.floor(ymin_all / TARGET_RES_M) * TARGET_RES_M
    ref_xmax = math.ceil(xmax_all / TARGET_RES_M) * TARGET_RES_M
    ref_ymax = math.ceil(ymax_all / TARGET_RES_M) * TARGET_RES_M

    ref_nx = int(round((ref_xmax - ref_x0) / TARGET_RES_M))
    ref_ny = int(round((ref_ymax - ref_y0) / TARGET_RES_M))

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
                    TARGET_RES_M,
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

    dxy = TARGET_RES_M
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

    # Optional single-region per-day plot.
    # This is kept close to the original formatting, but with fitted range shading.
    try:
        fig, ax = plt.subplots(figsize=(7, 6))

        ax.axvspan(
            args.fit_xmin,
            args.fit_xmax,
            color=FIT_SHADE_COLOR,
            alpha=FIT_SHADE_ALPHA,
            zorder=0,
        )

        ax.scatter(logL_theor, logL_obs, s=25, alpha=0.6, label="points")
        ax.scatter(x, y, s=30, facecolors="none", edgecolors="r", label="fit points")

        xf = np.linspace(args.fit_xmin, args.fit_xmax, 50)

        ax.plot(
            xf,
            slope * xf + intercept,
            "r-",
            lw=2,
            label=f"fit: D={D:.3f}, R²={r2:.3f}",
        )

        ax.set_xlabel("log(r)", fontsize=PLOT_LABEL_FONTSIZE)
        ax.set_ylabel("log(L)", fontsize=PLOT_LABEL_FONTSIZE)
        ax.set_title(f"log(L) vs log(r) — {day}", fontsize=PLOT_TITLE_FONTSIZE)

        stats_text = (
            f"R² = {r2:.3f}\n"
            f"D = {D:.4f}\n"
            f"D_std = {D_std:.4g}\n"
            f"n = {n_points}"
        )

        ax.text(
            0.02,
            0.98,
            stats_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round", alpha=0.18),
        )

        ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
        ax.grid(True)
        ax.legend(loc="lower right", fontsize=PLOT_LEGEND_FONTSIZE)

        plt.tight_layout()

        outplot = output_plot_with_suffix(args.output_plot, f"_{day}")

        plt.savefig(outplot, dpi=200)
        plt.close()

    except Exception:
        pass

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


# ---------- helper: build items for a folder ----------
def build_items_from_folder(folder):
    pattern = os.path.join(folder, "*.nc")
    files = sorted(glob.glob(pattern))

    if not files:
        return [], {}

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


# ---------- process a single region folder and return results ----------
def process_region_folder(region_path, args, plot_label=None, plot_color="tab:blue"):
    region_name = os.path.basename(region_path.rstrip("/"))
    display_name = plot_label if plot_label is not None else region_name

    print(f"\n=== Processing region: {display_name}  (path: {region_path}) ===")

    items, item_to_datetime = build_items_from_folder(region_path)

    if not items:
        print(f"  No .nc timeslices found in {region_path}; returning empty results")

        return {
            "region_name": region_name,
            "display_name": display_name,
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

    if not days:
        print(f"  No days detected for region {display_name}; returning empty results")

        return {
            "region_name": region_name,
            "display_name": display_name,
            "region_path": region_path,
            "results": [],
            "meanD": float("nan"),
            "stdD": float("nan"),
        }

    print(
        f"  Found {len(set([it[0] for it in items]))} files "
        f"and {len(days)} day-groups in region {display_name}"
    )

    region_results = []

    for day in tqdm(days, desc=f"Days ({display_name})"):
        items_day = sorted(items_by_day[day])
        res = process_one_day_items(day, items_day, args)
        region_results.append(res)

        print(
            f"  {display_name} {day}: "
            f"D={res.get('D_estimate')}, "
            f"D_std={res.get('D_std')}, "
            f"npos={res.get('n_positive_cells')}, "
            f"R2={res.get('R2')}"
        )

    Ds = np.array([r["D_estimate"] for r in region_results], dtype=float)
    valid_mask = np.isfinite(Ds)

    meanD = float(np.nanmean(Ds)) if np.any(valid_mask) else float("nan")
    stdD = float(np.nanstd(Ds, ddof=0)) if np.any(valid_mask) else float("nan")

    # Separate D vs Day plot for this region.
    # Formatting is kept close to the original combined D vs t style.
    try:
        x_idx = []
        vals = []
        errs = []
        r2_vals = []

        for r in region_results:
            try:
                dt = datetime.datetime.strptime(r["day"], "%Y%m%d")
                x_idx.append(dt)
            except Exception:
                x_idx.append(r["day"])

            vals.append(r.get("D_estimate", np.nan))
            errs.append(r.get("D_std", np.nan))
            r2_vals.append(r.get("R2", np.nan))

        plot_data = [
            (d, v, e, rr)
            for d, v, e, rr in zip(x_idx, vals, errs, r2_vals)
            if isinstance(d, datetime.datetime)
        ]

        if plot_data:
            plot_idx, plot_vals, plot_errs, plot_r2 = zip(*plot_data)

            plot_idx = np.array(plot_idx)
            plot_vals = np.array(plot_vals, dtype=float)
            plot_errs = np.array(plot_errs, dtype=float)
            plot_r2 = np.array(plot_r2, dtype=float)

            mean_r2 = float(np.nanmean(plot_r2)) if np.any(np.isfinite(plot_r2)) else float("nan")

            fig, ax = plt.subplots(figsize=(12, 5))

            ax.errorbar(
                plot_idx,
                plot_vals,
                yerr=plot_errs,
                fmt="o-",
                ms=5,
                capsize=3,
                color=plot_color,
                label=f"{display_name}",
            )

            if np.isfinite(meanD):
                ax.axhline(
                    meanD,
                    color=plot_color,
                    linestyle="--",
                    linewidth=1.5,
                    label=f"{display_name} mean D = {meanD:.4f}",
                )

                ax.fill_between(
                    plot_idx,
                    meanD - stdD,
                    meanD + stdD,
                    color=plot_color,
                    alpha=0.12,
                    label=f"{display_name} ±1σ = {stdD:.4f}",
                )

            if np.isfinite(mean_r2):
                ax.plot(
                    [],
                    [],
                    color=plot_color,
                    linestyle="none",
                    label=f"{display_name} mean R² = {mean_r2:.4f}",
                )

            ax.set_xlabel("Day", fontsize=PLOT_LABEL_FONTSIZE)
            ax.set_ylabel("D", fontsize=PLOT_LABEL_FONTSIZE)
            ax.set_title(f"{display_name}: D vs Day", fontsize=PLOT_TITLE_FONTSIZE)

            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            fig.autofmt_xdate(rotation=25)

            ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
            ax.grid(True)
            ax.legend(loc="upper right", fontsize=PLOT_LEGEND_FONTSIZE)

            outplot = output_plot_with_suffix(
                args.output_plot,
                f"_{display_name}_daily_D_vs_day",
            )

            plt.tight_layout()
            plt.savefig(outplot, dpi=200)
            plt.close()

            print(f"  Saved {display_name} D vs Day plot to {outplot}")

        else:
            print(f"  No parseable dates for plotting in region {display_name}")

    except Exception as e:
        warnings.warn(f"  Failed saving timeseries plot for {display_name}: {e}")

    return {
        "region_name": region_name,
        "display_name": display_name,
        "region_path": region_path,
        "results": region_results,
        "meanD": meanD,
        "stdD": stdD,
    }


# ---------- top-level main ----------
def main(args):
    ensure_output_dir()

    dir1 = args.input_dir1
    dir2 = args.input_dir2

    if not os.path.isdir(dir1):
        raise SystemExit(f"input_dir1 not found: {dir1}")

    if not os.path.isdir(dir2):
        raise SystemExit(f"input_dir2 not found: {dir2}")

    res1 = process_region_folder(
        dir1,
        args,
        plot_label="ITCZ",
        plot_color="tab:blue",
    )

    res2 = process_region_folder(
        dir2,
        args,
        plot_label="Amazon",
        plot_color="tab:orange",
    )

    # ---------- per-day combined scatter+fit plots ----------
    try:
        day_map1 = {r["day"]: r for r in res1["results"]}
        day_map2 = {r["day"]: r for r in res2["results"]}

        all_days = sorted(set(list(day_map1.keys()) + list(day_map2.keys())))

        for day in all_days:
            r1 = day_map1.get(day)
            r2 = day_map2.get(day)

            if (
                (r1 is None or not r1.get("logL_theor"))
                and (r2 is None or not r2.get("logL_theor"))
            ):
                continue

            fig, ax = plt.subplots(figsize=(7, 6))

            ax.axvspan(
                args.fit_xmin,
                args.fit_xmax,
                color=FIT_SHADE_COLOR,
                alpha=FIT_SHADE_ALPHA,
                zorder=0,
            )

            colors = ["tab:blue", "tab:orange"]
            plotted_any = False

            for region_res, color, label in [
                (r1, colors[0], "ITCZ"),
                (r2, colors[1], "Amazon"),
            ]:
                if region_res is None:
                    continue

                logL_theor = np.array(region_res.get("logL_theor", []), dtype=float)
                logL_obs = np.array(region_res.get("logL_obs", []), dtype=float)

                if logL_theor.size == 0 or logL_obs.size == 0:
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
                    i0 = max(1, int(0.05 * npts))
                    i1 = max(i0 + 2, min(npts - 2, int(0.75 * npts)))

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

                    xplot = np.linspace(np.min(logL_theor), np.max(logL_theor), 200)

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
                        0.95 - 0.08 * (0 if label == "ITCZ" else 1),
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

            ax.set_xlabel("log(r)", fontsize=PLOT_LABEL_FONTSIZE)
            ax.set_ylabel("log(L)", fontsize=PLOT_LABEL_FONTSIZE)

            ax.set_title(
                f"Per-day comparison — {day} (ITCZ vs Amazon)",
                fontsize=PLOT_TITLE_FONTSIZE,
            )

            ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
            ax.grid(True)

            ax.legend(
                loc="lower right",
                fontsize=PLOT_LEGEND_FONTSIZE,
            )

            outname = output_path(f"combined_{day}_ITCZ_vs_Amazon.png")

            plt.tight_layout()
            plt.savefig(outname, dpi=200)
            plt.close()

            print(f"Saved combined per-day plot for {day} -> {outname}")

    except Exception as e:
        warnings.warn(f"Failed creating per-day combined plots: {e}")

    return {
        "region1": res1,
        "region2": res2,
        "output_folder": OUTPUT_DIR,
    }


# ---------- CLI ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare daily D with errors for two region folders and produce "
            "separate D vs Day plots plus per-day ITCZ/Amazon log-log comparison plots."
        )
    )

    parser.add_argument(
        "--input_dir1",
        type=str,
        default=DEFAULT_INPUT_DIR1,
        help="Folder for region 1, labelled ITCZ, containing NetCDF files",
    )

    parser.add_argument(
        "--input_dir2",
        type=str,
        default=DEFAULT_INPUT_DIR2,
        help="Folder for region 2, labelled Amazon, containing NetCDF files",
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
        "--output_plot",
        type=str,
        default="L_loglog_fit_orgidx_daily.png",
    )

    args = parser.parse_args()

    summary = main(args)

    import json

    print(json.dumps(summary, indent=2, sort_keys=True))