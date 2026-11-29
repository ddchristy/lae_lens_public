"""Reproduce the 75 km/s blue-side test in Section 4.2 on the final line windows."""
import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.signal import find_peaks
from scipy.special import ndtr

DATA = Path(__file__).resolve().parents[2] / 'data'
C_KMS = 299792.458
LOG_HALF_WINDOW = 25 * 0.0001
MIN_LOG_DISTANCE = 2 * 0.0001
SUPPORT_SIGMA = 7.5 / 1.1


def desi_curve(label, anchor, parent):
    with fits.open(DATA / 'spectra' / f'{label}.fits') as hdus:
        spec = hdus['SPECTRUM'].data
        use = ((spec['CAMERA'] == parent['primary_camera']) &
               (abs(np.log10(spec['WAVELENGTH'] / anchor)) <= LOG_HALF_WINDOW + .001))
        wave = spec['WAVELENGTH'][use]
        residual = spec['RESIDUAL'][use]
        ivar = spec['IVAR'][use] / float(parent['specscale'])**2
        good = spec['NATIVE_GOOD'][use] & np.isfinite(residual) & np.isfinite(ivar) & (ivar > 0)
        weight = np.where(good, ivar, 0.)
    edges = np.r_[wave[0] - (wave[1] - wave[0]) / 2, (wave[:-1] + wave[1:]) / 2,
                  wave[-1] + (wave[-1] - wave[-2]) / 2]
    distance = (edges[None, :] - wave[:, None]) / (wave[:, None] * 75. / C_KMS)
    mass = np.diff(ndtr(np.clip(distance, -SUPPORT_SIGMA, SUPPORT_SIGMA)), axis=1)
    mass /= ndtr(SUPPORT_SIGMA) - ndtr(-SUPPORT_SIGMA)
    kernel = mass / np.diff(edges)
    info = kernel**2 @ weight
    numerator = kernel @ (np.nan_to_num(residual) * weight)
    sn = np.divide(numerator, np.sqrt(info), out=np.full_like(wave, np.nan), where=info > 0)
    return wave, sn, good & ((mass @ good) >= .8)


def check(row, anchor, wave, sn, eligible):
    # Find all maxima first. Suppress neighbours in descending significance order
    # before matching the narrow-filter primary to the original catalogue trigger.
    maxima, _ = find_peaks(np.where(np.isfinite(sn), sn, -np.inf))
    window = abs(np.log10(wave / anchor)) <= LOG_HALF_WINDOW + 1e-9
    maxima = maxima[window[maxima] & eligible[maxima]]
    peaks = []
    for i in sorted(maxima, key=lambda j: -sn[j]):
        if all(abs(np.log10(wave[i] / wave[j])) >= MIN_LOG_DISTANCE - 1e-9 for j in peaks):
            peaks.append(i)
    peaks.sort()
    primary = max((i for i in peaks if sn[i] > 2.5 and abs(np.log(wave[i] / anchor)) * C_KMS <= 150.),
                  key=lambda i: sn[i])
    blue = [i for i in peaks if i < primary]
    highest = max(blue, key=lambda i: sn[i])
    accepted = [i for i in blue if sn[i] > 2.5]
    np.testing.assert_allclose([wave[primary], sn[primary], wave[highest], sn[highest]],
                               [float(row[k]) for k in ('main_wave_A','main_mf75_sn','blue_max_wave_A','blue_max_sn')],
                               rtol=0, atol=1e-8, err_msg=row['source_label'])
    assert len(accepted) == int(row['blue_count']), row['source_label']
    for values, field in ((wave, 'blue_waves_A'), (sn, 'blue_mf75_sn')):
        assert '|'.join(f'{values[i]:.3f}' for i in accepted) == row[field], row['source_label']


def records(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lesser-curves-dir', type=Path,
                        help='Optional directory containing the original digitized LESSER filter curves in NPZ format')
    args = parser.parse_args()
    parents = {r['observation']: r for r in records(DATA / 'spectra/parent_products.csv')}
    anchors = {r['source_label']: float(r['candidate_wave_A']) for r in records(DATA / 'catalogues/final_eight.csv')}
    for r in records(DATA / 'profiles/blue_peak_check.csv'):
        label = r['source_label']
        if r['instrument'] == 'DESI':
            wave, sn, good = desi_curve(label, anchors[label], parents[label])
        elif args.lesser_curves_dir:
            with np.load(args.lesser_curves_dir / f'{label}_original_LESSER_PDF_arrays.npz') as original:
                wave, sn = original['filtered_wave'], original['filtered_flux']
                good = np.isfinite(sn)
        else:
            print(f'{label}  archived LESSER measurement; supply its original curve to rerun.')
            continue
        check(r, anchors[label], wave, sn, good)
        print(f"{label}  verified 75 km/s blue peaks above S/N 2.5: {r['blue_count']}")


if __name__ == '__main__':
    main()
