"""Build the archived VIS and colour displays from the selected public MER products."""
import argparse
import colorsys
import csv
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import map_coordinates
from PIL import Image
import cutouts

DATA = Path(__file__).resolve().parents[2] / 'data/imaging'
INTEGER_GRID_TOLERANCE_PIX = 1.e-4
ALLOW_BILINEAR_REPROJECTION = False
MAX_WCS_ROUNDTRIP_ERROR_PIX = 1.e-5

def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))

def register_to_vis(data, header, vis_header, shape):
    """Use WCS pixel correspondence; preserve samples exactly on common MER grids."""
    w_in, w_out = WCS(header).celestial, WCS(vis_header).celestial
    yy, xx = np.indices(shape, dtype=float)
    ra, dec = w_out.pixel_to_world_values(xx, yy)
    sx, sy = w_in.world_to_pixel_values(ra, dec)
    grid_error = float(max(np.max(np.abs(sx - np.rint(sx))), np.max(np.abs(sy - np.rint(sy)))))
    in_scale = np.asarray(proj_plane_pixel_scales(w_in)) * 3600
    out_scale = np.asarray(proj_plane_pixel_scales(w_out)) * 3600
    if not np.allclose(in_scale, out_scale, rtol=0, atol=0.002):
        raise ValueError("Input is not a common-scale MER mosaic: {} versus {}".format(in_scale, out_scale))
    if grid_error <= INTEGER_GRID_TOLERANCE_PIX:
        ix, iy = np.rint(sx).astype(int), np.rint(sy).astype(int)
        valid = (ix >= 0) & (iy >= 0) & (ix < data.shape[1]) & (iy < data.shape[0])
        result = np.full(shape, np.nan)
        result[valid] = data[iy[valid], ix[valid]]
        method = "integer_WCS_mapping_no_interpolation"
    else:
        if not ALLOW_BILINEAR_REPROJECTION:
            raise ValueError("Different pixel grids require explicit reprojection")
        result = map_coordinates(data, [sy, sx], order=1, mode="constant", cval=np.nan, prefilter=False)
        method = "bilinear_WCS_reprojection_self_implemented"
    bx, by = w_out.world_to_pixel_values(*w_out.pixel_to_world_values(xx, yy))
    roundtrip = float(np.max(np.hypot(bx - xx, by - yy)))
    if roundtrip > MAX_WCS_ROUNDTRIP_ERROR_PIX:
        raise ValueError("WCS round-trip validation failed")
    return result, dict(method=method, maximum_distance_to_integer_pixel=grid_error,
                        roundtrip_error_pixels=roundtrip, pixel_scale_arcsec=in_scale.tolist())


def arcsinh_scale(data, Q):
    vmax = np.percentile(data, 99.9)

    clipped = np.clip(data, 1e-6, vmax)
    scaled = np.arcsinh(Q * clipped)
    return scaled / np.max(scaled)


def normalize_band(data, Q):
    return arcsinh_scale(data, Q)


def combine_hsl(blue_band, green_band, red_band):
    h, w = blue_band.shape
    hsl_image = np.zeros((h, w, 3))


    b = 1 * normalize_band(blue_band, Q=100)
    g = 0.73 * normalize_band(green_band, Q=1)
    r = 0.77 * normalize_band(red_band, Q=0.5)

    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb, 0, 1)
    flat_rgb = rgb.reshape(-1, 3)
    hls = np.array([colorsys.rgb_to_hls(*pixel) for pixel in flat_rgb])
    vis_l = b.reshape(-1)
    hls[:, 1] = vis_l
    new_rgb_flat = np.array([colorsys.hls_to_rgb(*pixel) for pixel in hls])
    hsl_rgb_image = new_rgb_flat.reshape(rgb.shape)
    return np.clip(hsl_rgb_image, 0, 1)

def midtones(x, m):
    x = np.clip(x, 0., 1.)
    return (1.-m)*x / ((1.-m)*x + m*(1.-x))

def save_display(path, array):
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    valid = np.isfinite(array).all(axis=2)
    rgb = np.rint(np.clip(np.nan_to_num(array), 0., 1.) * 255).astype(np.uint8)
    pixels = np.dstack((rgb, valid.astype(np.uint8)*255))
    Image.fromarray(np.flipud(pixels)).save(path)

def compose(source, raw_dir, output, fetch=False):
    products = [r for r in read('bands.csv') if r['source_label'] == source]
    if not products:
        raise ValueError(f'Unknown VIS source {source}')
    dest = output / source
    dest.mkdir(parents=True, exist_ok=True)
    native = {}
    factors = {}
    for row in products:
        b = row['band']
        path = raw_dir / source / (b+'.fits')
        if not path.is_file():
            if not fetch:
                raise FileNotFoundError(f'{path} is missing. Supply native cutouts or use --fetch.')
            opts = SimpleNamespace(size=int(row['size_pix']),timeout=90,retries=3,range_workers=4)
            url = 'https://nasa-irsa-euclid-dr1.s3.amazonaws.com/' + row['product_key']
            body, _ = cutouts.irsa_cutout_bytes(url, float(row['ra_deg']), float(row['dec_deg']), opts)
            path.parent.mkdir(parents=True, exist_ok=True)
            cutouts.atomic_bytes(path, body)
        image, header = fits.getdata(path, header=True)
        image = np.where(image == 0, np.nan, image.astype(float))
        if b == 'VIS':
            vis_header, shape = header, image.shape
            if shape != (100, 100):
                raise ValueError(f'Expected a 100-pixel VIS cutout for {source}')
        # MER bands share a native WCS grid. Integer registration preserves the samples.
        aligned, _ = register_to_vis(image, header, vis_header, shape)
        native[b] = aligned
        factors[b] = 10**(.4*(25.-float(row['zero_point'])))
    pars, = [r for r in read('vis_stretch.csv') if r['source_label']==source]
    p = {k:float(v) for k,v in pars.items() if k!='source_label'}
    x = np.clip((native['VIS']-p['low'])/(p['high']-p['low']), 0., 1.)
    gray = (midtones((x-p['shadows'])/(p['highlights']-p['shadows']), p['midtones'])-p['lower'])/(p['upper']-p['lower'])
    save_display(dest/'VIS.png', gray)
    for r in read('colour_stretch.csv'):
        if r['source_label'] != source:
            continue
        planes = [float(r[c+'_gain'])*(native[b]*factors[b]-float(r[c+'_sky']))
                  for c,b in zip('RGB',r['recipe'].split('_'))]
        rgb = np.stack(planes, axis=-1)
        rgb[~np.isfinite(rgb).all(axis=2)] = np.nan
        rgb = midtones((rgb-float(r['black']))/(float(r['white'])-float(r['black'])),float(r['midtones']))
        save_display(dest/(r['recipe']+'.png'), rgb)
    if 'Y' in native and 'J' in native:
        # The archived HSL path used native float32 FITS inputs, including for percentiles.
        planes = [native[b].astype('float32') for b in ('VIS','Y','J')]
        valid = np.logical_and.reduce([np.isfinite(a) for a in planes])
        hsl = np.full((*shape,3),np.nan)
        hsl[valid] = combine_hsl(*(a[valid,None] for a in planes)).reshape(-1,3)
        save_display(dest/'HSL_J_Y_VIS.png', hsl)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', action='append', help='Repeat for multiple r labels. Default: the final eight.')
    parser.add_argument('--raw-dir', type=Path, default=Path('external/cutouts'))
    parser.add_argument('--output', type=Path, default=Path('outputs/images'))
    parser.add_argument('--fetch', action='store_true', help='Retrieve missing cutouts by verified HTTP byte ranges')
    args = parser.parse_args()
    labels = args.source
    if not labels:
        with (DATA.parent/'catalogues/final_eight.csv').open() as stream:
            labels = [r['source_label'] for r in csv.DictReader(stream)]
    for label in labels:
        compose(label,args.raw_dir,args.output,args.fetch)
        print(label)

if __name__ == '__main__':
    main()
