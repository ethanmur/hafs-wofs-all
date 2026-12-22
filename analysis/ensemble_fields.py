"""WoFS and HAFS ensemble mean and probability-matched mean fields.

    python analysis/run.py storms/<case>.yaml build-ensembles

For every 3 h window, from the member files `regrid-wofs` and `regrid-hafs`
wrote (already on the verification grid, in mm):

  WoFS   one ensemble per init: the 18 members of that init's file.
  HAFS   one lagged ensemble per window per family: HFSA, HFSB, and HFSA+HFSB
         pooled (`hafs`), from the regridded cycles of the window's sample (the
         cycle initialized at the window start only with hafs.include_spinup).
         A family needs at least MIN_MEMBERS cycles. The ensemble is labelled by
         its youngest cycle, so its lead is the shortest lead of its members.

Each ensemble gets two fields, the ensemble mean and the probability-matched mean
(PMM; Ebert 2001, Mon. Wea. Rev. 129, 2461): the mean keeps the placement of the
rain but smooths it (amounts too low, area too wide); the PMM keeps the mean's
pattern and replaces its amounts by the members' own distribution:

  1. pool the values of every member over the whole domain and sort them;
  2. keep K of them, evenly spaced through the sorted pool, K being the number of
     cells (the quantiles of the pooled distribution);
  3. rank the cells by the ensemble mean and give the lowest-ranked cell the
     smallest kept value, and so on up to the highest-ranked cell.

Cells where the mean is zero (all members dry) therefore stay zero.

Files are written like the member files (a copy of a member file's grid and
attributes, one variable `precip`, mm), one folder per deployment under
data/ensemble-regrid/, named

    <window end>_i<init>_<source>_<res>.nc     e.g. 2024100921_i2024100915_hafsmean_3km.nc

with the member list in the global attribute `members`. A file is rewritten only
when its members changed, and its old grid_stat output is removed then, so a
rerun after new cycles are regridded rescored only what changed.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import accum_windows as aw
import ens_sources as es
import met_regrid
import wofs_windows as ww
from eyeball_plots import runs_for

MIN_MEMBERS = 2          # a HAFS family needs this many cycles in a window


# =============================================================================
# Pure logic
# =============================================================================

def ensemble_mean(fields):
    """(ny, nx) mean over members (axis 0), NaN members at a cell ignored, NaN
    where no member is valid."""
    fields = np.asarray(fields, dtype=float)
    valid = np.isfinite(fields)
    n = valid.sum(axis=0)
    total = np.where(valid, fields, 0.0).sum(axis=0)
    out = np.full(n.shape, np.nan)
    np.divide(total, n, out=out, where=n > 0)
    return out


def probability_matched_mean(fields):
    """(ny, nx) probability-matched mean of (n, ny, nx) member fields: the
    ensemble mean's ranks with the pooled members' quantile values (see the
    module docstring). Cells where the mean is NaN stay NaN."""
    fields = np.asarray(fields, dtype=float)
    mean = ensemble_mean(fields)
    ok = np.isfinite(mean)
    out = np.full(mean.shape, np.nan)
    k = int(ok.sum())
    if k == 0:
        return out
    pooled = fields[:, ok].ravel()
    pooled = np.sort(pooled[np.isfinite(pooled)])
    # k values evenly through the pooled distribution (cell-centered quantiles)
    pick = pooled[np.minimum(((np.arange(k) + 0.5) * pooled.size / k
                              ).astype(int), pooled.size - 1)]
    order = np.argsort(mean[ok], kind="stable")
    matched = np.empty(k)
    matched[order] = pick
    out[ok] = matched
    return out


def products(fields):
    """{"mean": field, "pmm": field} for (n, ny, nx) member fields."""
    return {"mean": ensemble_mean(fields),
            "pmm": probability_matched_mean(fields)}


# =============================================================================
# Files
# =============================================================================

def ensemble_path(case, source, end, init):
    """Where an ensemble product of a window is kept. The init is 12 digits for
    WoFS (a minute-resolution init) and 10 for a HAFS cycle."""
    fmt = "%Y%m%d%H%M" if source.startswith("wofs") else "%Y%m%d%H"
    return case.ensemble_regrid_dir / (
        f"{end:%Y%m%d%H}_i{init.strftime(fmt)}_{source}_{case.res_label}.nc")


def write_like(template, template_var, out_path, values, members):
    """Write `values` (ny, nx) mm as the variable `precip` of a new file that
    copies `template`'s dimensions, global attributes and coordinate variables,
    and `template_var`'s attributes, so MET reads it as it reads a member file.
    `members` is stored in the global attribute `members`."""
    import netCDF4
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(template) as src, \
            netCDF4.Dataset(out_path, "w", format="NETCDF4") as dst:
        for name in src.ncattrs():
            dst.setncattr(name, src.getncattr(name))
        dst.setncattr("members", ",".join(members))
        for name, dim in src.dimensions.items():
            dst.createDimension(name, None if dim.isunlimited() else len(dim))
        data = src.variables[template_var]
        for name, var in src.variables.items():
            if name == template_var or name.startswith(ww.VAR) \
                    or name == met_regrid.OUTPUT_NAME:
                continue                           # data variables, not coords
            fill = getattr(var, "_FillValue", None)
            new = dst.createVariable(name, var.dtype, var.dimensions,
                                     fill_value=fill)
            for a in var.ncattrs():
                if a != "_FillValue":
                    new.setncattr(a, var.getncattr(a))
            new[:] = var[:]
        fill = getattr(data, "_FillValue", met_regrid.MET_MISSING)
        var = dst.createVariable(met_regrid.OUTPUT_NAME, "f4", data.dimensions,
                                 fill_value=fill)
        for a in data.ncattrs():
            if a != "_FillValue":
                var.setncattr(a, data.getncattr(a))
        var.setncattr("long_name", "3 h precipitation ensemble product")
        var[:] = np.ma.masked_invalid(np.asarray(values, dtype="f4"))


def _members_attr(path):
    import netCDF4
    try:
        with netCDF4.Dataset(path) as nc:
            return nc.getncattr("members")
    except (OSError, AttributeError):
        return None


def _drop_stats(case, source, end, init):
    """Remove the grid_stat output of an ensemble file that was rewritten."""
    import grid_stat_windows as gw
    tag = es.ensemble_tag(source, init)
    for p in case.grid_stat_window_dir(end).glob(
            f"grid_stat_{gw.run_prefix(case, tag)}_*"):
        p.unlink()


def _write(case, source, end, init, template, template_var, values, members):
    """Write one product unless an identical one is there; True if written."""
    path = ensemble_path(case, source, end, init)
    if _members_attr(path) == ",".join(members):
        return False
    existed = path.exists()
    write_like(template, template_var, path, values, members)
    if existed:
        _drop_stats(case, source, end, init)
    return True


# =============================================================================
# Driver
# =============================================================================

def hafs_family_members(case, window, family):
    """[(init, path, config)] oldest first: the regridded cycles of a window for
    a HAFS family (the window-start cycle only when the case includes it)."""
    out = []
    for config in es.FAMILY_CONFIGS[family]:
        if config not in case.hafs_models:
            continue
        for init, path in runs_for(case.hafs_regrid_dir_for(config), window.end,
                                   config.lower(), case.res_label):
            if init < window.start or case.hafs_include_spinup:
                out.append((init, path, config))
    return sorted(out, key=lambda r: (r[0], r[2]))


def build_window(case, window, log=print):
    """Write every ensemble product of one window; {source: n written}."""
    written = {}
    for init, path in runs_for(case.wofs_regrid_3h_dir, window.end, "wofs",
                               case.res_label):
        members = ww.read_window(path)
        names = [f"{path.name}#m{m:02d}" for m in range(members.shape[0])]
        for kind, field in products(members).items():
            src = f"wofs{kind}"
            if _write(case, src, window.end, init, path, f"{ww.VAR}_m00",
                      field, names):
                written[src] = written.get(src, 0) + 1
    for family in ("hfsa", "hfsb", "hafs"):
        cycles = hafs_family_members(case, window, family)
        if len(cycles) < MIN_MEMBERS:
            continue
        fields = np.stack([met_regrid.read_regridded(p)[2]
                           for _, p, _ in cycles])
        youngest = max(i for i, _, _ in cycles)
        template = next(p for i, p, _ in reversed(cycles) if i == youngest)
        names = [f"{c}:{i:%Y%m%d%H}" for i, _, c in cycles]
        for kind, field in products(fields).items():
            src = f"{family}{kind}"
            if _write(case, src, window.end, youngest, template,
                      met_regrid.OUTPUT_NAME, field, names):
                written[src] = written.get(src, 0) + 1
    return written


def build_ensembles_case(case, log=print):
    """Driver for `build-ensembles`."""
    log(f"Case   : {case.storm_name} {case.deployment}  ({case.case_slug})")
    if not case.wofs_available:
        raise SystemExit(f"build-ensembles: {case.case_slug} has no complete "
                         "WoFS window; nothing to build.")
    log(f"Output : {case.ensemble_regrid_dir}\n"
        f"HAFS   : lagged ensembles of at least {MIN_MEMBERS} cycles"
        + (" (0-3 h cycle included)" if case.hafs_include_spinup else "")
        + "\n")
    total, n_win = {}, 0
    for w in aw.clock_windows(case.valid_start, case.valid_end):
        got = build_window(case, w, log)
        existing = sorted(p.name for p in case.ensemble_regrid_dir.glob(
            f"{w.end:%Y%m%d%H}_i*.nc")) if case.ensemble_regrid_dir.exists() \
            else []
        if existing:
            n_win += 1
        for k, v in got.items():
            total[k] = total.get(k, 0) + v
        log(f"  {w.end:%Y-%m-%d %HZ}  {len(existing):>2} ensemble files"
            + (f", {sum(got.values())} (re)written" if got else ", unchanged"))
    log(f"\n{n_win} windows with ensembles; written this run: "
        + (", ".join(f"{k} {v}" for k, v in sorted(total.items()))
           or "nothing new"))
    return total
