"""Global maps with cartopy."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
from matplotlib.colors import LogNorm
from scipy.spatial import cKDTree


def plot_fuel(fuel_2d_kg_km2, lat_e, lon_e, path):
    """Fuel burn per 1x1 deg cell (kg km-2); empty cells left blank."""
    f, ax = plt.subplots(figsize=(10, 5.5), subplot_kw={"projection": ccrs.PlateCarree()})
    data = np.ma.masked_less_equal(fuel_2d_kg_km2, 0)
    im = ax.pcolormesh(lon_e, lat_e, data, norm=LogNorm(), cmap="viridis",
                       transform=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.5)
    ax.set_global()
    cb = f.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, shrink=0.7)
    cb.set_label("Annual cruise fuel burn (kg km$^{-2}$)")
    ax.set_title("Annual fuel burn per 1°×1° cell")
    f.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(f)


def _cs_lonlat(grid):
    for lon_name, lat_name in (("lon", "lat"), ("lons", "lats")):
        if lon_name in grid and lat_name in grid:
            return np.asarray(grid[lon_name].values), np.asarray(grid[lat_name].values)
    raise KeyError(f"Cannot find lon/lat in grid file: {list(grid.variables)}")


def plot_cubed_sphere(grid, data_cs, label, path, title=""):
    """
    Plot [6,48,48] cubed-sphere data. The faces are regridded onto a 1 deg lat-lon grid, which avoids the stripes that appear
    when faces crossing the dateline are drawn directly with pcolormesh.
    """
    cs_lon, cs_lat = _cs_lonlat(grid)

    def xyz(lon, lat):
        lon, lat = np.radians(lon), np.radians(lat)
        return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)

    tree = cKDTree(xyz(cs_lon.ravel(), cs_lat.ravel()))
    lon_c, lat_c = np.meshgrid(np.arange(-179.5, 180, 1.0), np.arange(-89.5, 90, 1.0))
    _, idx = tree.query(xyz(lon_c.ravel(), lat_c.ravel()))
    data_ll = np.asarray(data_cs).ravel()[idx].reshape(lat_c.shape)

    lim = np.nanmax(np.abs(data_ll)) or 1.0
    f, ax = plt.subplots(figsize=(10, 5.5), subplot_kw={"projection": ccrs.PlateCarree()})
    im = ax.pcolormesh(np.arange(-180, 181), np.arange(-90, 91), data_ll, cmap="RdBu_r",
                       vmin=-lim, vmax=lim, transform=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.5)
    ax.set_global()
    cb = f.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, shrink=0.7)
    cb.set_label(label)
    ax.set_title(title)
    f.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(f)
