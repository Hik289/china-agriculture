"""Download national raster from Zenodo -> crop to study bbox -> delete national.
Peak extra disk ~= 1 national file. Logs progress to stdout (redirect to a log file)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, time, subprocess, rasterio, numpy as np
from rasterio.windows import from_bounds

BASE = CFG.DATA_DIR
TMP  = f"{BASE}/tmp"
CROP = f"{BASE}/crop"
os.makedirs(TMP, exist_ok=True); os.makedirs(CROP, exist_ok=True)

# study bbox in EPSG:4326 (lon/lat) for CACD; for CLCD(Albers) we transform
BBOX_LL = (104.3, 18.0, 118.6, 30.2)
YEARS = [1990, 2000, 2010, 2020, 2021]

# (product, year) -> (url, out_crop_name, crs_kind)
def cacdv1_url(y): return f"https://zenodo.org/records/16927779/files/CACD-v1-{y}.tif"
def cacdorig_url(y): return f"https://zenodo.org/records/7936885/files/CACD-{y}.tif"
def clcd_url(y): return f"https://zenodo.org/records/15853565/files/CLCD_v01_{y}_albert.tif"

def download(url, dest):
    for attempt in range(1, 6):
        print(f"  [dl try {attempt}] {url}", flush=True)
        # resume-capable, no hard timeout (slow Zenodo)
        r = subprocess.run(["curl", "-sL", "-C", "-", "-o", dest, url,
                            "--retry", "5", "--retry-delay", "5",
                            "-w", "%{http_code} %{size_download}"],
                           capture_output=True, text=True)
        print(f"  curl out: {r.stdout.strip()}", flush=True)
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            # validate it's a complete readable tif
            try:
                with rasterio.open(dest) as s:
                    _ = s.profile
                    # try reading a corner block to confirm not truncated mid-file
                    s.read(1, window=((0,256),(0,256)))
                return True
            except Exception as e:
                print(f"  validate failed: {e}; retrying full", flush=True)
                os.remove(dest)
    return False

def crop_ll(src, out, bbox):
    with rasterio.open(src) as s:
        win = from_bounds(*bbox, s.transform).round_offsets().round_lengths()
        data = s.read(1, window=win); tr = s.window_transform(win)
        prof = s.profile.copy()
        prof.update(width=int(win.width), height=int(win.height), transform=tr,
                    compress='deflate', predictor=2, tiled=True,
                    blockxsize=512, blockysize=512, BIGTIFF='YES')
        with rasterio.open(out, 'w', **prof) as d: d.write(data, 1)
    return data

def crop_albers(src, out, bbox_ll):
    # transform lon/lat bbox to the raster's Albers CRS, then window-read
    from rasterio.warp import transform_bounds
    with rasterio.open(src) as s:
        b = transform_bounds("EPSG:4326", s.crs, *bbox_ll, densify_pts=21)
        win = from_bounds(*b, s.transform).round_offsets().round_lengths()
        data = s.read(1, window=win); tr = s.window_transform(win)
        prof = s.profile.copy()
        prof.update(width=int(win.width), height=int(win.height), transform=tr,
                    compress='deflate', predictor=2, tiled=True,
                    blockxsize=512, blockysize=512, BIGTIFF='YES')
        with rasterio.open(out, 'w', **prof) as d: d.write(data, 1)
    return data

def process(product, year, url, crs_kind):
    out = f"{CROP}/{product}_{year}_region.tif"
    if os.path.exists(out) and os.path.getsize(out) > 100000:
        print(f"[SKIP] {product} {year} already cropped", flush=True)
        return
    nat = f"{TMP}/{product}_{year}_nat.tif"
    t0 = time.time()
    print(f"[START] {product} {year}", flush=True)
    if not download(url, nat):
        print(f"[FAIL-DL] {product} {year}", flush=True); return
    print(f"  downloaded {os.path.getsize(nat)/1e6:.0f} MB in {time.time()-t0:.0f}s", flush=True)
    try:
        if crs_kind == 'll':
            data = crop_ll(nat, out, BBOX_LL)
        else:
            data = crop_albers(nat, out, BBOX_LL)
        v, c = np.unique(data, return_counts=True)
        hist = {int(a): int(b) for a, b in zip(v, c)}
        print(f"  CROP OK {data.shape} -> {os.path.getsize(out)/1e6:.1f}MB hist={hist}", flush=True)
    except Exception as e:
        print(f"[FAIL-CROP] {product} {year}: {e}", flush=True)
    finally:
        if os.path.exists(nat):
            os.remove(nat); print(f"  deleted national {nat}", flush=True)
    print(f"[DONE] {product} {year} total {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    jobs = []
    for y in YEARS:
        jobs.append(("CACDv1", y, cacdv1_url(y), 'll'))
        jobs.append(("CACDorig", y, cacdorig_url(y), 'll'))
        jobs.append(("CLCD", y, clcd_url(y), 'albers'))
    for prod, y, url, kind in jobs:
        try:
            process(prod, y, url, kind)
        except Exception as e:
            print(f"[ERR] {prod} {y}: {e}", flush=True)
        print(f"  disk: ", subprocess.run(["df","-h",BASE],capture_output=True,text=True).stdout.splitlines()[-1], flush=True)
    print("ALL_JOBS_COMPLETE", flush=True)
