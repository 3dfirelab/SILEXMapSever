#!/usr/bin/env python3
"""
Generate Himawari-8 video overlays using xarray instead of GDAL.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
import pdb 

#matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from PIL import Image
from matplotlib import cm  # noqa: E402
from PIL import Image
from pyproj import Transformer
import rasterio
from affine import Affine
from rasterio import windows
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import array_bounds
from rasterio.warp import (
    Resampling,
    calculate_default_transform,
    reproject,
    transform_bounds,
)

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "FCI"
NC_DIR = BASE_DIR / "RASTER" / "nc"
TIFF_DIR = BASE_DIR / "RASTER" / "tiff"
OUTPUT_DIR = BASE_DIR / "web" / "media"
FFMPEG_CANDIDATES = [
    shutil.which("ffmpeg"),
    "/usr/bin/ffmpeg",
]
FFMPEG_BIN: Optional[str] = None
CLIP_CONFIG = BASE_DIR / "config" / "raster_bounds.json"
#Default for FCI
BANDS = {
    "B07": {"min": 290, "max": 350, "cmap": "inferno", "var": "ir_38"},
    "B13": {"min": 270, "max": 340, "cmap": "jet", "var": "ir_105"},
}
TRANSFORMER_FWD = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
DOMAIN_FILE: Optional[Path] = next(
    (path for path in BASE_DIR.glob("domain_*.txt") if path.is_file()), None
)


class CommandError(RuntimeError):
    """Raised when external commands fail."""


def run_cmd(args: Sequence[str]) -> None:
    result = subprocess.run(
        list(args), capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise CommandError(
            f"Command failed ({result.returncode}): {' '.join(args)}\n"
            f"{result.stdout}\n{result.stderr}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Himawari WEBM videos.")
    parser.add_argument("-j", "--jobs", type=int, default=1, help="Parallel workers.")
    parser.add_argument("-sn", "--sensorname", type=str, default=None, help="FCI or AHI")
    parser.add_argument(
        "--no-clip",
        action="store_true",
        help="Ignore config/raster_bounds.json and use full extent.",
    )
    parser.add_argument(
        "--clip-config",
        type=Path,
        default=CLIP_CONFIG,
        help="Custom clip bounds JSON.",
    )
    return parser.parse_args()


def parse_domain_time(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, "%Y-%m-%d %H%M").replace(tzinfo=dt.timezone.utc)


def load_domain_file(path: Optional[Path]) -> Optional[Dict[str, object]]:
    if path is None or not path.is_file():
        return None
    data: Dict[str, object] = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, raw_value = [part.strip() for part in line.split(":", 1)]
        key = key.lower()
        if key in {"lon_min", "lon_max", "lat_min", "lat_max"}:
            data[key] = float(raw_value)
        elif key in {"start", "end"}:
            data[key] = parse_domain_time(raw_value)
        elif key == "name":
            data[key] = raw_value
    required = {"lon_min", "lon_max", "lat_min", "lat_max"}
    if not required.issubset(data):
        return None
    return data


def write_clip_config_from_domain(domain: Dict[str, object], path: Path) -> Dict[str, float]:
    bounds = {
        "minLon": float(domain["lon_min"]),
        "maxLon": float(domain["lon_max"]),
        "minLat": float(domain["lat_min"]),
        "maxLat": float(domain["lat_max"]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bounds, indent=4))
    return bounds


def load_clip_bounds(path: Path) -> Optional[Dict[str, float]]:
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    for key in ("minLon", "maxLon", "minLat", "maxLat"):
        if key not in data:
            raise RuntimeError(f"Clip config missing {key}")
        data[key] = float(data[key])
    if data["minLon"] >= data["maxLon"] or data["minLat"] >= data["maxLat"]:
        raise RuntimeError("Clip config ranges are invalid.")
    return data


def compute_index_range(
    values: np.ndarray, min_val: float, max_val: float
) -> Tuple[int, int]:
    mask = np.isfinite(values) & (values >= min_val) & (values <= max_val)
    indices = np.where(mask)[0]
    if indices.size == 0:
        raise RuntimeError("Clip bounds lie outside dataset extent.")
    return int(indices[0]), int(indices[-1] + 1)


def prepare_subset(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    clip_bounds: Optional[Tuple[float, float, float, float]],
) -> Dict[str, object]:
    if clip_bounds is None:
        clip_bounds = (
            float(np.nanmin(x_vals)),
            float(np.nanmin(y_vals)),
            float(np.nanmax(x_vals)),
            float(np.nanmax(y_vals)),
        )
    min_x, min_y, max_x, max_y = clip_bounds
    x_start, x_stop = compute_index_range(x_vals, min_x, max_x)
    y_start, y_stop = compute_index_range(y_vals, min_y, max_y)
    subset_x = x_vals[x_start:x_stop]
    subset_y = y_vals[y_start:y_stop]
    min_x, max_x = float(np.nanmin(subset_x)), float(np.nanmax(subset_x))
    min_y, max_y = float(np.nanmin(subset_y)), float(np.nanmax(subset_y))
    return {
        "x_slice": (x_start, x_stop),
        "y_slice": (y_start, y_stop),
        "bounds_src": (min_x, min_y, max_x, max_y),
        "x_values": subset_x,
        "y_values": subset_y,
    }


_CMAP_CACHE: Dict[str, matplotlib.colors.Colormap] = {}


def get_colormap(name: str) -> matplotlib.colors.Colormap:
    if name not in _CMAP_CACHE:
        _CMAP_CACHE[name] = matplotlib.colormaps.get_cmap(name)
    return _CMAP_CACHE[name]


def apply_colormap(
    data: np.ndarray, scale_min: float, scale_max: float, cmap_name: str
) -> np.ndarray:
    arr = data.astype(np.float32)
    rgba = np.empty(arr.shape + (4,), dtype=np.uint8)
    rgba[...] = 0
    valid = np.isfinite(arr) & (arr < 9e19)
    if not valid.any():
        return rgba
    denom = max(scale_max - scale_min, 1e-6)
    norm = np.zeros_like(arr, dtype=np.float32)
    norm[valid] = np.clip((arr[valid] - scale_min) / denom, 0.0, 1.0)
    cmap = get_colormap(cmap_name)
    colors = (cmap(norm[valid]) * 255).astype(np.uint8)
    flat = rgba.reshape(-1, 4)
    flat_valid = valid.reshape(-1)
    flat[flat_valid] = colors.reshape(-1, 4)
    return rgba




def log_frame_assignment(kind: str, index: int, iso_value: str, source: Optional[Path]) -> None:
    label: Optional[str] = source.name if isinstance(source, Path) else None
    if not label:
        label = 'FILL'
    print(f"[{kind}] Frame {index:04d}: {iso_value} -> {label}")


def extract_xy(ds: xr.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    x_name = next((name for name in ("x", "lon", "longitude") if name in ds), None)
    y_name = next((name for name in ("y", "lat", "latitude") if name in ds), None)
    if x_name is None or y_name is None:
        raise RuntimeError("Unable to locate x/y coordinates in NetCDF dataset.")
    x_vals = ds[x_name].values
    y_vals = ds[y_name].values
    if x_vals.ndim == 2 and y_vals.ndim == 2:
        # Convert 2D grids into 1D axes for consistent slicing.
        x_vals = np.nanmean(x_vals, axis=0)
        y_vals = np.nanmean(y_vals, axis=1)
    return x_vals, y_vals


def get_src_crs(ds: xr.Dataset) -> CRS:
    if "mtg_geos_projection" in ds and "crs_wkt" in ds["mtg_geos_projection"].attrs:
        return CRS.from_wkt(ds["mtg_geos_projection"].attrs["crs_wkt"])
    raise RuntimeError("Unable to determine source CRS from NetCDF dataset.")


def get_dimension_names(da: xr.DataArray) -> Tuple[str, str]:
    lon_dim = next(
        (name for name in da.dims if name.lower().startswith("lon") or name == "x"),
        None,
    )
    lat_dim = next(
        (name for name in da.dims if name.lower().startswith("lat") or name == "y"),
        None,
    )
    if lon_dim is None or lat_dim is None:
        raise RuntimeError("Unable to resolve lon/lat dimensions.")
    return lon_dim, lat_dim


def prepare_webmercator_grid(subset: Dict[str, object], src_crs: CRS) -> Dict[str, object]:
    x_vals = np.asarray(subset["x_values"], dtype=float)
    y_vals = np.asarray(subset["y_values"], dtype=float)
    width = x_vals.size
    height = y_vals.size
    if width < 2 or height < 2:
        raise RuntimeError("Subset too small to reproject.")
    x_step = float(x_vals[1] - x_vals[0]) if width > 1 else 0.01
    y_step = float(y_vals[1] - y_vals[0]) if height > 1 else -0.01
    origin_x = float(x_vals[0] - x_step / 2.0)
    origin_y = float(y_vals[0] - y_step / 2.0)
    src_transform = Affine.translation(origin_x, origin_y) * Affine.scale(
        x_step,
        y_step,
    )
    min_x, min_y, max_x, max_y = subset["bounds_src"]
    dst_transform, dst_width, dst_height = calculate_default_transform(
        src_crs,
        "EPSG:3857",
        width,
        height,
        min_x,
        min_y,
        max_x,
        max_y,
    )
    merc_bounds = array_bounds(int(dst_height), int(dst_width), dst_transform)
    bounds_merc = [
        [float(merc_bounds[1]), float(merc_bounds[0])],
        [float(merc_bounds[3]), float(merc_bounds[2])],
    ]
    ll_bounds = transform_bounds(
        "EPSG:3857", "EPSG:4326", *merc_bounds, densify_pts=21
    )
    bounds_latlon = [
        [float(ll_bounds[1]), float(ll_bounds[0])],
        [float(ll_bounds[3]), float(ll_bounds[2])],
    ]
    return {
        "src_transform": src_transform,
        "src_crs": src_crs,
        "dst_transform": dst_transform,
        "dst_width": int(dst_width),
        "dst_height": int(dst_height),
        "bounds_latlon": bounds_latlon,
        "bounds_merc": bounds_merc,
    }

def build_frame(task: Dict[str, object]) -> None:
    nc_path = Path(task["nc_path"])
    band_var = task["var_name"]
    subset = task["subset"]
    cmap_name = task["cmap"]
    scale_min = task["scale_min"]
    scale_max = task["scale_max"]
    png_path = Path(task["png_path"])
    grid = task["grid"]

    y_start, y_stop = subset["y_slice"]
    x_start, x_stop = subset["x_slice"]
    with xr.open_dataset(nc_path) as ds:
        da = ds[band_var].isel(time=0)
        lon_dim, lat_dim = get_dimension_names(da)
        da = da.isel(
            {
                lat_dim: slice(y_start, y_stop),
                lon_dim: slice(x_start, x_stop),
            }
        )
        data = da.values.astype(np.float32)
        data = np.where(data >= 65535.0, np.nan, data)

    dst = np.full((grid["dst_height"], grid["dst_width"]), np.nan, dtype=np.float32)
    reproject(
        source=data,
        destination=dst,
        src_transform=grid["src_transform"],
        src_crs=grid["src_crs"],
        dst_transform=grid["dst_transform"],
        dst_crs="EPSG:3857",
        resampling=Resampling.nearest,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )

    rgba = apply_colormap(dst, scale_min, scale_max, cmap_name)
    Image.fromarray(rgba, mode="RGBA").save(png_path)

def project_clip_bounds_merc(clip_bounds: Dict[str, float]) -> Tuple[float, float, float, float]:
    xs: List[float] = []
    ys: List[float] = []
    for lon in (clip_bounds["minLon"], clip_bounds["maxLon"]):
        for lat in (clip_bounds["minLat"], clip_bounds["maxLat"]):
            x_val, y_val = TRANSFORMER_FWD.transform(lon, lat)
            xs.append(x_val)
            ys.append(y_val)
    return min(xs), min(ys), max(xs), max(ys)


def project_clip_bounds_to_src(
    clip_bounds: Dict[str, float], src_crs: CRS
) -> Tuple[float, float, float, float]:
    transformer = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
    xs: List[float] = []
    ys: List[float] = []
    for lon in (clip_bounds["minLon"], clip_bounds["maxLon"]):
        for lat in (clip_bounds["minLat"], clip_bounds["maxLat"]):
            x_val, y_val = transformer.transform(lon, lat)
            xs.append(x_val)
            ys.append(y_val)
    return min(xs), min(ys), max(xs), max(ys)


def build_tif_frame(task: Dict[str, object]) -> None:
    tif_path = Path(task["path"])
    png_path = Path(task["png_path"])
    transform = task["transform"]
    width = task["width"]
    height = task["height"]
    max_bands = task["max_bands"]
    src_transform_override = task.get("src_transform")
    src_crs_override = task.get("src_crs")

    with rasterio.open(tif_path) as src:
        band_count = min(max_bands, src.count)
        if band_count == 0 or width <= 0 or height <= 0:
            Image.new('RGBA', (width, height), (0, 0, 0, 0)).save(png_path)
            return
        dst = np.full((band_count, height, width), np.nan, dtype=np.float32)
        for idx in range(band_count):
            src_data = src.read(idx + 1)
            reproject(
                source=src_data,
                destination=dst[idx],
                src_transform=src_transform_override or src.transform,
                src_crs=src_crs_override or src.crs,
                dst_transform=transform,
                dst_crs="EPSG:3857",
                resampling=Resampling.nearest,
            )
    arr = np.transpose(dst, (1, 2, 0)).astype(np.float32)
    arr = np.where(arr >= 65535.0, np.nan, arr)

    base_channel = arr[:, :, 0]
    finite_vals = base_channel[np.isfinite(base_channel)]
    if finite_vals.size == 0:
        Image.new("RGBA", (width, height), (0, 0, 0, 0)).save(png_path)
        return
    p5, p95 = np.percentile(finite_vals, (5, 95))
    spread = float(p95 - p5)
    std_val = float(np.std(finite_vals))
    if spread < 0.02 or std_val < 0.01:
        print(
            f"Skipping {tif_path.name}: band03 distribution looks like noise (spread={spread:.4f}, std={std_val:.4f}). Rendering black frame."
        )
        Image.new("RGBA", (width, height), (0, 0, 0, 255)).save(png_path)
        return
    if arr.shape[2] == 1:
        color = np.repeat(arr[:, :, 0:1], 3, axis=2)
    elif arr.shape[2] == 2:
        color = np.stack([arr[:, :, 0], arr[:, :, 1], arr[:, :, 1]], axis=2)
    else:
        channels = min(3, arr.shape[2])
        color = arr[:, :, :channels]
        if channels < 3:
            color = np.repeat(color, 3, axis=2)

    valid_mask = ~np.isnan(color).any(axis=2)
    finite_values = color[np.isfinite(color)]
    if finite_values.size > 0:
        p2, p98 = np.nanpercentile(finite_values, (2, 98))
        if p98 > p2:
            color = (color - p2) / (p98 - p2)
        else:
            color = np.zeros_like(color)
    else:
        color = np.zeros_like(color)
    color = np.clip(color, 0.0, 1.0)
    rgb_filled = np.nan_to_num(color, nan=0.0)
    alpha = np.where(valid_mask, 1.0, 0.0)[..., None]
    rgba = np.concatenate([rgb_filled, alpha], axis=-1)
    Image.fromarray((rgba * 255).astype(np.uint8), mode="RGBA").save(png_path)



def detect_original_bounds(nc_path: Path, band_var: str) -> Optional[List[List[float]]]:
    try:
        with xr.open_dataset(nc_path) as ds:
            _ = ds[band_var].isel(time=0)
            x_vals, y_vals = extract_xy(ds)
        return [
            [float(np.nanmin(y_vals)), float(np.nanmin(x_vals))],
            [float(np.nanmax(y_vals)), float(np.nanmax(x_vals))],
        ]
    except Exception:
        return None


def detect_codec() -> str:
    global FFMPEG_BIN
    cache = getattr(detect_codec, "_cache", None)
    if cache:
        return cache
    for candidate in FFMPEG_CANDIDATES:
        if not candidate or not Path(candidate).exists():
            continue
        result = subprocess.run(
            [candidate, "-hide_banner", "-codecs"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            continue
        output = (result.stdout + result.stderr).lower()
        if "libvpx-vp9" in output:
            FFMPEG_BIN = candidate
            detect_codec._cache = "libvpx-vp9"  # type: ignore[attr-defined]
            return "libvpx-vp9"
        if "libvpx" in output:
            FFMPEG_BIN = candidate
            detect_codec._cache = "libvpx"  # type: ignore[attr-defined]
            return "libvpx"
    raise RuntimeError("Neither libvpx-vp9 nor libvpx encoders are available.")


def build_codec_flags(codec: str, threads: int) -> List[str]:
    args = ["-threads", str(max(1, threads))]
    if codec == "libvpx-vp9" and threads > 1:
        import math

        tile_cols = max(0, min(6, int(math.floor(math.log(threads, 2)))))
        if tile_cols:
            args += ["-tile-columns", str(tile_cols)]
        args += ["-tile-rows", "1", "-row-mt", "1"]
    args += ["-g", "1", "-keyint_min", "1", "-auto-alt-ref", "0"]
    return args


def build_lossless_flags(codec: str) -> List[str]:
    if codec.startswith("libvpx"):
        return ["-lossless", "1", "-crf", "0", "-b:v", "0"]
    return ["-b:v", "20M"]


def parse_julian_datetime(name: str) -> Optional[dt.datetime]:
    """
    Extract a datetime from filenames such as fci-ir-XX-2025217.1400.nc or fci-rgb-XX-2025217.1400.tiff.
    """
    match = re.search(r"(\d{7})\.(\d{4})", name)
    if not match:
        return None
    day_code, hm = match.groups()
    date_part = dt.datetime.strptime(day_code, "%Y%j").date()
    hour = int(hm[:2])
    minute = int(hm[2:])
    return dt.datetime(date_part.year, date_part.month, date_part.day, hour, minute, tzinfo=dt.timezone.utc)


def parse_nc_iso(filename: str) -> Optional[dt.datetime]:
    return parse_julian_datetime(filename)


def parse_tif_iso(filename: str) -> Optional[dt.datetime]:
    return parse_julian_datetime(filename)


def build_uniform_timeline(
    files: Sequence[Path],
    parser: Callable[[str], Optional[dt.datetime]],
    start_time: Optional[dt.datetime] = None,
    end_time: Optional[dt.datetime] = None,
) -> List[Dict[str, object]]:
    time_map: Dict[dt.datetime, Path] = {}
    for path in files:
        dt_obj = parser(path.name)
        if not dt_obj:
            continue
        time_map[dt_obj] = path
    if not time_map:
        return []
    min_time = min(time_map.keys())
    max_time = max(time_map.keys())
    start = max(start_time or min_time, min_time)
    end = end_time or max_time
    if start > end:
        return []
    timeline: List[Dict[str, object]] = []
    current = start
    step = dt.timedelta(minutes=10)
    while current <= end:
        timeline.append({"datetime": current, "path": time_map.get(current)})
        current += step
    return timeline


def build_nc_timeline(
    nc_files: Sequence[Path],
    start_time: Optional[dt.datetime] = None,
    end_time: Optional[dt.datetime] = None,
) -> List[Dict[str, object]]:
    return build_uniform_timeline(nc_files, parse_nc_iso, start_time, end_time)


def build_tif_timeline(
    tif_files: Sequence[Path],
    start_time: Optional[dt.datetime] = None,
    end_time: Optional[dt.datetime] = None,
) -> List[Dict[str, object]]:
    return build_uniform_timeline(tif_files, parse_tif_iso, start_time, end_time)


def process_tif_stack(
    metadata: Dict[str, object],
    jobs: int,
    clip_bounds: Optional[Dict[str, float]],
    bounds_hint: Optional[Dict[str, float]],
    tif_files: Sequence[Path],
    timeline: Optional[List[Dict[str, object]]] = None,
    grid: Optional[Dict[str, object]] = None,
) -> None:
    tif_files = sorted(
        [path for path in tif_files if path.suffix.lower() in {".tif", ".tiff"}]
    )
    if not tif_files:
        if timeline is None or grid is None:
            return
        print("No TIFF stack found; creating black RGB frames.")
        frames_dir = OUTPUT_DIR / "frames_rgb"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True)
        sequence_dir = frames_dir / "sequence"
        sequence_dir.mkdir(parents=True, exist_ok=True)

        frame_map = []
        for idx, entry in enumerate(timeline):
            png_path = sequence_dir / f"frame_{idx:04d}.png"
            iso_value = entry["datetime"].isoformat()
            file_name = entry["path"].name if entry["path"] else f"FILL_{iso_value}"
            log_frame_assignment("RGB", idx, iso_value, entry["path"])
            frame_map.append({"file": file_name, "iso": iso_value, "offset": idx})
            Image.new(
                "RGBA",
                (grid["dst_width"], grid["dst_height"]),
                (0, 0, 0, 255),
            ).save(png_path)

        video_path = OUTPUT_DIR / "rgb.webm"
        codec = detect_codec()
        codec_flags = build_codec_flags(codec, min(jobs, 32))
        ffmpeg_bin = FFMPEG_BIN or "ffmpeg"
        lossless_flags = build_lossless_flags(codec)
        ffmpeg_cmd = [
            ffmpeg_bin,
            "-y",
            "-framerate",
            "6",
            "-i",
            str(sequence_dir / "frame_%04d.png"),
            "-c:v",
            codec,
            "-pix_fmt",
            "yuva420p",
            *lossless_flags,
            *codec_flags,
            str(video_path),
        ]
        run_cmd(ffmpeg_cmd)

        metadata.setdefault("bands", {})
        metadata["bands"]["RGB"] = {
            "video": f"media/{video_path.name}",
            "bounds": grid["bounds_latlon"],
            "boundsWebMercator": grid["bounds_merc"],
            "scale": None,
            "frameDuration": 1 / 6,
            "frames": frame_map,
        }
        return
    print("Processing TIFF stack...")
    if timeline:
        tif_iso_map: Dict[dt.datetime, Path] = {}
        for tif_path in tif_files:
            iso = parse_tif_iso(tif_path.name)
            if iso:
                tif_iso_map[iso] = tif_path
        tif_timeline = []
        for entry in timeline:
            tif_timeline.append(
                {"datetime": entry["datetime"], "path": tif_iso_map.get(entry["datetime"])}
            )
    else:
        tif_timeline = build_tif_timeline(tif_files)
    if not tif_timeline:
        return
    src_override_transform: Optional[Affine] = None
    src_override_crs: Optional[str] = None
    with rasterio.open(tif_files[0]) as ref:
        src_crs = ref.crs
        src_transform = ref.transform
        if (src_crs is None) or (
            src_transform.is_identity and not ref.gcps[0]
        ):
            extent_source = bounds_hint or clip_bounds
            if extent_source is None:
                raise RuntimeError(
                    "TIFF dataset lacks georeferencing. Provide raster_bounds.json "
                    "so the extent can be inferred."
                )
            lon_span = extent_source["maxLon"] - extent_source["minLon"]
            lat_span = extent_source["maxLat"] - extent_source["minLat"]
            src_transform = (
                Affine.translation(extent_source["minLon"], extent_source["maxLat"])
                * Affine.scale(
                    lon_span / ref.width,
                    (extent_source["minLat"] - extent_source["maxLat"]) / ref.height,
                )
            )
            src_crs = "EPSG:4326"
            src_override_transform = src_transform
            src_override_crs = src_crs
        if src_crs is None:
            raise RuntimeError("Unable to determine source CRS for TIFF stack.")
        if src_override_transform is not None:
            dst_transform, dst_width, dst_height = calculate_default_transform(
                src_override_crs,
                "EPSG:3857",
                ref.width,
                ref.height,
                src_transform=src_override_transform,
            )
        else:
            dst_transform, dst_width, dst_height = calculate_default_transform(
                src_crs, "EPSG:3857", ref.width, ref.height, *ref.bounds
            )
    clip_transform = dst_transform
    clip_width = dst_width
    clip_height = dst_height
    if clip_bounds:
        min_x, min_y, max_x, max_y = project_clip_bounds_merc(clip_bounds)
        clip_window = windows.from_bounds(
            min_x, min_y, max_x, max_y, transform=dst_transform
        )
        full_window = windows.Window(0, 0, dst_width, dst_height)
        clip_window = clip_window.intersection(full_window)
        clip_window = clip_window.round_offsets().round_lengths()
        if clip_window.width <= 0 or clip_window.height <= 0:
            raise RuntimeError("Clip bounds fall outside TIFF extent.")
        clip_transform = windows.transform(clip_window, dst_transform)
        clip_width = int(round(clip_window.width))
        clip_height = int(round(clip_window.height))

    bounds_merc = array_bounds(clip_height, clip_width, clip_transform)
    ll_bounds = transform_bounds(
        "EPSG:3857", "EPSG:4326", *bounds_merc, densify_pts=21
    )
    latlon_bounds = [[ll_bounds[1], ll_bounds[0]], [ll_bounds[3], ll_bounds[2]]]
    merc_bounds = [[bounds_merc[1], bounds_merc[0]], [bounds_merc[3], bounds_merc[2]]]

    frames_dir = OUTPUT_DIR / "frames_rgb"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    sequence_dir = frames_dir / 'sequence'
    sequence_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    frame_map = []
    timeline_entries = []
    for idx, entry in enumerate(tif_timeline):
        png_path = sequence_dir / f"frame_{idx:04d}.png"
        iso_value = entry["datetime"].isoformat()
        file_name = entry["path"].name if entry["path"] else f"FILL_{iso_value}"
        log_frame_assignment("RGB", idx, iso_value, entry["path"])
        frame_map.append(
            {"file": file_name, "iso": iso_value, "offset": idx}
        )
        if entry["path"]:
            tasks.append(
                {
                    "path": str(entry["path"]),
                    "png_path": str(png_path),
                    "transform": clip_transform,
                    "width": clip_width,
                    "height": clip_height,
                    "max_bands": 3,
                    "src_transform": src_override_transform,
                    "src_crs": src_override_crs,
                }
            )
        timeline_entries.append((entry, png_path))

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as executor:
            list(executor.map(build_tif_frame, tasks))

    last_png: Optional[Path] = None
    for entry, png_path in timeline_entries:
        if entry["path"]:
            last_png = png_path
        else:
            Image.new("RGBA", (clip_width, clip_height), (0, 0, 0, 0)).save(png_path)

    video_path = OUTPUT_DIR / "rgb.webm"
    codec = detect_codec()
    codec_flags = build_codec_flags(codec, min(jobs, 32))
    ffmpeg_bin = FFMPEG_BIN or "ffmpeg"
    lossless_flags = build_lossless_flags(codec)
    ffmpeg_cmd = [
        ffmpeg_bin,
        "-y",
        "-framerate",
        "6",
        "-i",
        str(sequence_dir / "frame_%04d.png"),
        "-c:v",
        codec,
        "-pix_fmt",
        "yuva420p",
        *lossless_flags,
        *codec_flags,
        str(video_path),
    ]
    run_cmd(ffmpeg_cmd)


    metadata.setdefault("bands", {})
    metadata["bands"]["RGB"] = {
        "video": f"media/{video_path.name}",
        "bounds": latlon_bounds,
        "boundsWebMercator": merc_bounds,
        "scale": None,
        "frameDuration": 1 / 6,
        "frames": frame_map,
    }


def main() -> None:
    args = parse_args()
    jobs = max(1, args.jobs)
    sensorname = args.sensorname
    if sensorname == 'AHI':
        BANDS['B07']['var'] = 'ir_39'
        BANDS['B13']['var'] = 'ir_104'
    domain_data = load_domain_file(DOMAIN_FILE)
    bounds_hint: Optional[Dict[str, float]] = None
    clip_config_path = args.clip_config
    if domain_data and clip_config_path:
        bounds_hint = write_clip_config_from_domain(domain_data, clip_config_path)
    elif clip_config_path:
        bounds_hint = load_clip_bounds(clip_config_path)
    clip_bounds = None if args.no_clip else bounds_hint
    if clip_bounds:
        print(
            "Clipping to lon [{minLon:.6f}, {maxLon:.6f}], "
            "lat [{minLat:.6f}, {maxLat:.6f}].".format(**clip_bounds)
        )
    elif args.no_clip:
        print("Clipping disabled; using full NetCDF extent.")
    else:
        print("No clip bounds provided; using dataset extent.")

    for path in [NC_DIR]:
        if not Path(path).exists():
            raise RuntimeError(f"Required path missing: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    nc_files = sorted(NC_DIR.rglob("*.nc"))
    if not nc_files:
        raise RuntimeError("No NetCDF files found.")

    start_time = domain_data.get("start") if domain_data else None
    end_time = domain_data.get("end") if domain_data else None
    timeline = build_nc_timeline(nc_files, start_time, end_time)
    if not timeline:
        raise RuntimeError("Unable to build NetCDF timeline.")

    first_nc_path = next((entry["path"] for entry in timeline if entry["path"]), None)
    if first_nc_path is None:
        raise RuntimeError("No valid NetCDF frames available.")

    reference_band = next(iter(BANDS))
    reference_var = BANDS[reference_band]["var"]
    original_bounds = detect_original_bounds(first_nc_path, reference_var)
    if original_bounds:
        print(
            f"Original dataset bounds (source CRS): x [{original_bounds[0][1]:.2f}, "
            f"{original_bounds[1][1]:.2f}], y [{original_bounds[0][0]:.2f}, "
            f"{original_bounds[1][0]:.2f}]."
        )
    else:
        print("Warning: unable to determine original dataset bounds.")

    metadata = {"generated": dt.datetime.utcnow().isoformat() + "Z", "bands": {}}

    with xr.open_dataset(first_nc_path) as ds0:
        src_crs = get_src_crs(ds0)
        x_vals, y_vals = extract_xy(ds0)
    clip_bounds_src = None
    if clip_bounds:
        clip_bounds_src = project_clip_bounds_to_src(clip_bounds, src_crs)
    subset = prepare_subset(x_vals, y_vals, clip_bounds_src)
    grid = prepare_webmercator_grid(subset, src_crs)

    tif_files = list(TIFF_DIR.rglob("*.tif*"))
    process_tif_stack(metadata, jobs, clip_bounds, bounds_hint, tif_files, timeline, grid)

    for band, scale in BANDS.items():
        print(f"Processing {band}...")
        frames_dir = OUTPUT_DIR / f"frames_{band}"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True)
        sequence_dir = frames_dir / 'sequence'
        sequence_dir.mkdir(parents=True, exist_ok=True)

        tasks = []
        frame_map = []
        timeline_entries = []
        for idx, entry in enumerate(timeline):
            png_path = sequence_dir / f"frame_{idx:04d}.png"
            iso_value = entry["datetime"].isoformat()
            file_name = entry["path"].name if entry["path"] else f"FILL_{iso_value}"
            log_frame_assignment(band, idx, iso_value, entry["path"])
            frame_map.append(
                {
                    "file": file_name,
                    "iso": iso_value,
                    "offset": idx,
                }
            )
            if entry["path"]:
                tasks.append(
                    {
                        "nc_path": str(entry["path"]),
                        "var_name": scale["var"],
                        "png_path": str(png_path),
                        "subset": subset,
                        "grid": grid,
                        "cmap": scale["cmap"],
                        "scale_min": scale["min"],
                        "scale_max": scale["max"],
                    }
                )
            timeline_entries.append((entry, png_path))

        if tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as executor:
                list(executor.map(build_frame, tasks))

        last_png: Optional[Path] = None
        for entry, png_path in timeline_entries:
            if entry["path"]:
                last_png = png_path
            else:
                if last_png is None:
                    continue
                shutil.copyfile(last_png, png_path)

        video_path = OUTPUT_DIR / f"{band.lower()}.webm"
        codec = detect_codec()
        codec_flags = build_codec_flags(codec, min(jobs, 32))
        ffmpeg_bin = FFMPEG_BIN or "ffmpeg"
        lossless_flags = build_lossless_flags(codec)
        run_cmd(
            [
                ffmpeg_bin,
                "-y",
                "-framerate",
                "6",
                "-i",
                str(sequence_dir / "frame_%04d.png"),
                "-c:v",
                codec,
                "-pix_fmt",
                "yuva420p",
                *lossless_flags,
                *codec_flags,
                str(video_path),
            ]
        )


        metadata["bands"][band] = {
            "video": f"media/{video_path.name}",
            "bounds": grid["bounds_latlon"],
            "boundsWebMercator": grid["bounds_merc"],
            "scale": {
                "min": scale["min"],
                "max": scale["max"],
                "colormap": scale["cmap"],
            },
            "frameDuration": 1 / 6,
            "frames": frame_map,
        }


    meta_path = OUTPUT_DIR / "video_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=4))
    print(f"Video metadata saved to {meta_path}")


if __name__ == "__main__":
    try:
        main()
    except CommandError as err:
        print(err, file=sys.stderr)
        sys.exit(1)
    except Exception as err:  # pragma: no cover
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
