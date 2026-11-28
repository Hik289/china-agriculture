"""Core geo-metric library for cropland dynamics analysis.
Functions are pixel-area-weighted and validated against hand computation
(see toy_test()). Area uses per-pixel geodesic-ish area via equal-area grid
when raster is projected (CLCD Albers, 30m => 900 m^2/px). For EPSG:4326
rasters (CACD) we compute per-row pixel area from latitude.
"""
import numpy as np

def pixel_area_km2_lat(transform, height, width):
    """Per-row pixel area (km^2) for an EPSG:4326 raster.
    Returns array shape (height,) of area per pixel in that row."""
    from math import pi
    R = 6371.0088  # km
    a, b, c, d, e, f = transform.a, transform.b, transform.c, transform.d, transform.e, transform.f
    # pixel size in degrees
    dlon = abs(a); dlat = abs(e)
    rows = np.arange(height)
    lat_top = f + rows * e          # e is negative
    lat_bot = lat_top + e
    lat_top_r = np.deg2rad(lat_top); lat_bot_r = np.deg2rad(lat_bot)
    # area of a cell band = R^2 * dlon_rad * (sin(lat_top)-sin(lat_bot))
    dlon_r = np.deg2rad(dlon)
    area = (R**2) * dlon_r * (np.sin(lat_top_r) - np.sin(lat_bot_r))
    return np.abs(area)  # km^2 per pixel in each row

def cropland_mask(arr, crop_values, valid_values=None, nodata=None):
    """Return (is_crop bool, is_valid bool)."""
    is_crop = np.isin(arr, crop_values)
    if valid_values is not None:
        is_valid = np.isin(arr, valid_values)
    else:
        is_valid = np.ones_like(arr, dtype=bool)
        if nodata is not None:
            is_valid &= (arr != nodata)
    return is_crop, is_valid

def area_km2(is_crop, row_area):
    """Sum area of crop pixels. row_area shape (H,), is_crop shape (H,W)."""
    return float((is_crop.sum(axis=1) * row_area).sum())

def loss_gain(crop0, crop1, valid, row_area):
    """Gross loss, gross gain, net change (km^2) over common valid range."""
    v = valid
    loss = (crop0 & ~crop1 & v)
    gain = (~crop0 & crop1 & v)
    L = float((loss.sum(axis=1) * row_area).sum())
    G = float((gain.sum(axis=1) * row_area).sum())
    return L, G, G - L

def iou(a, b, valid):
    """IoU of two boolean masks over valid range."""
    v = valid
    inter = np.count_nonzero(a & b & v)
    union = np.count_nonzero((a | b) & v)
    return inter / union if union else float('nan')

# ------------------ TOY VALIDATION ------------------
def toy_test():
    import rasterio
    from rasterio.transform import from_origin
    # Build a 4x4 projected (equal-area) toy, 30m px => 900 m^2 = 9e-4 km^2
    # t0 cropland pattern vs t1
    c0 = np.array([
        [1,1,0,0],
        [1,1,0,0],
        [0,0,1,1],
        [0,0,1,1]], dtype=np.uint8)
    c1 = np.array([
        [1,0,0,0],
        [1,1,0,0],
        [0,1,1,0],
        [0,0,1,1]], dtype=np.uint8)
    px = 30.0
    pa = (px*px)/1e6  # km^2 per pixel
    row_area = np.full(4, pa)
    cr0 = c0.astype(bool); cr1 = c1.astype(bool); valid = np.ones_like(c0, bool)
    A0 = area_km2(cr0, row_area); A1 = area_km2(cr1, row_area)
    # hand: c0 has 8 crop px, c1 has 7 crop px
    assert abs(A0 - 8*pa) < 1e-12, A0
    assert abs(A1 - 7*pa) < 1e-12, A1
    L, G, net = loss_gain(cr0, cr1, valid, row_area)
    # loss pixels (1->0): positions where c0=1,c1=0
    loss_px = int(np.count_nonzero(cr0 & ~cr1))
    gain_px = int(np.count_nonzero(~cr0 & cr1))
    assert abs(L - loss_px*pa) < 1e-12, (L, loss_px)
    assert abs(G - gain_px*pa) < 1e-12, (G, gain_px)
    assert abs(net - (gain_px-loss_px)*pa) < 1e-12
    # IoU of c0 vs c1
    inter = int(np.count_nonzero(cr0 & cr1)); union = int(np.count_nonzero(cr0 | cr1))
    assert abs(iou(cr0, cr1, valid) - inter/union) < 1e-12
    print(f"TOY metrics OK: A0={A0:.6f} A1={A1:.6f} L={L:.6f}({loss_px}px) G={G:.6f}({gain_px}px) IoU={inter/union:.4f}")

    # Moran's I toy on 3x3 grid rook weights, known checkerboard => negative I
    from libpysal.weights import lat2W
    from esda.moran import Moran
    w = lat2W(3,3, rook=True)
    x = np.array([1,0,1, 0,1,0, 1,0,1], dtype=float)  # perfect checkerboard
    mi = Moran(x, w, permutations=0)
    print(f"TOY Moran checkerboard I={mi.I:.4f} (expect strongly negative)")
    assert mi.I < -0.3, mi.I
    # clustered: top row high, bottom low
    x2 = np.array([1,1,1, 0.5,0.5,0.5, 0,0,0], dtype=float)
    mi2 = Moran(x2, w, permutations=0)
    print(f"TOY Moran clustered I={mi2.I:.4f} (expect positive)")
    assert mi2.I > 0.2, mi2.I
    print("ALL TOY TESTS PASSED")

if __name__ == "__main__":
    toy_test()
