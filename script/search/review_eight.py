"""Repeat the native-weight fixed-position line checks for the final sample."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.special import ndtr
from scipy.sparse import csr_matrix
DATA = Path(__file__).resolve().parents[2] / 'data'
COMPONENTS = {"LYA": (1215.67,), "CIV": (1548.204, 1550.781), "HEII": (1640.42,),
              "CIII": (1906.683, 1908.734), "MGII": (2796.352, 2803.531),
              "OII": (3727.092, 3729.875), "HBETA": (4862.683,),
              "OIII": (5008.239,), "HALPHA": (6564.614,)}
HYPOTHESES = ("MGII", "CIII", "CIV", "HEII", "OII", "LYA")
SIGMA_V_KMS = 150.
C_KMS = 299792.458
KERNEL_LENGTH = 15
KERNEL_SIGMA_PIXELS = 2.2
MIN_KERNEL_COVERAGE = .80
MAX_GAP_FACTOR = 1.5
NATIVE_EDGE_PIXELS = 1
LESSER_5577_MASK_A = (5575., 5584.)
LEGACY_COMPANION_THRESHOLD = 2.5
REST = {k: float(np.exp(np.mean(np.log(v)))) for k, v in COMPONENTS.items()}


def pixel_edges(wave):
    return np.r_[wave[0] - (wave[1] - wave[0]) / 2,
                 (wave[:-1] + wave[1:]) / 2, wave[-1] + (wave[-1] - wave[-2]) / 2]


def kernel_at(wave, centre):
    edge = pixel_edges(wave)
    sigma = centre * SIGMA_V_KMS / C_KMS
    support = KERNEL_LENGTH / 2 / KERNEL_SIGMA_PIXELS
    lo, hi = centre - support * sigma, centre + support * sigma
    first = max(np.searchsorted(edge, lo, side="right") - 1, 0)
    last = min(np.searchsorted(edge, hi, side="left"), len(wave) - 1)
    ix = np.arange(first, last + 1)
    kernel = (ndtr((np.minimum(edge[ix + 1], hi) - centre) / sigma)
              - ndtr((np.maximum(edge[ix], lo) - centre) / sigma)) / (ndtr(support) - ndtr(-support))
    return ix, kernel, lo, hi, edge


@lru_cache(maxsize=9)
def filter_matrix(wave_bytes):
    wave = np.frombuffer(wave_bytes, dtype=np.float64)
    rows, columns, values = [], [], []
    full = np.zeros(len(wave), dtype=bool)
    for j, centre in enumerate(wave):
        ix, kernel, lo, hi, edge = kernel_at(wave, centre)
        rows.extend([j] * len(ix)); columns.extend(ix); values.extend(kernel)
        full[j] = lo >= edge[0] and hi <= edge[-1]
    matrix = csr_matrix((values, (rows, columns)), shape=(len(wave), len(wave)))
    return matrix, matrix.multiply(matrix), full


def filtered_arms(data, instrument):
    scale = float(data["SPECSCALE"])
    assert np.isfinite(scale) and scale > 0
    result = {}
    for camera in ("B", "R", "Z", "S"):
        take = data["camera"] == camera
        if not np.any(take):
            continue
        wave = np.asarray(data["wave"][take], dtype=float)
        residual, ivar, raw = data["residual"][take], data["ivar"][take], data["raw_mask"][take]
        assert np.all(np.diff(wave) > 0)
        native = np.isfinite(residual) & np.isfinite(ivar) & (ivar > 0) & (raw == 0) & np.isfinite(data["flux"][take])
        native[:NATIVE_EDGE_PIXELS] = False; native[-NATIVE_EDGE_PIXELS:] = False
        lesser = (wave < LESSER_5577_MASK_A[0]) | (wave > LESSER_5577_MASK_A[1])
        if instrument == "DESI":
            # Reuse the frozen search weights, including every search mask.
            # Do not restore masked pixels or estimate a new noise scale.
            weight = np.asarray(data["res_ivar"][take], dtype=float).copy()
            assert np.all(np.isfinite(weight)) and np.all(weight >= 0)
            good = weight > 0
            np.testing.assert_array_equal(good, data["search_good"][take])
            assert np.all(np.isfinite(residual[good]))
        else:
            # The original LESSER H5 weights are unavailable. Keep this public
            # SDSS check separate from an original-LESSER reproduction.
            good = native & lesser
            weight = np.where(good, data["res_ivar"][take], 0.)
        dlam = np.gradient(wave)
        f, w = np.where(good, residual * dlam, 0.), weight / dlam ** 2
        matrix, square, full = filter_matrix(np.asarray(wave, dtype=np.float64).tobytes())
        numerator, denominator = matrix @ (f * w), square @ w
        coverage = matrix @ good.astype(float)
        # Search accepts a filter sample by kernel coverage and information;
        # it does not add a separate centre-pixel or local-baseline veto.
        measurable = (coverage >= MIN_KERNEL_COVERAGE) & (denominator > 0)
        sn = np.full(len(wave), np.nan)
        sn[measurable] = numerator[measurable] / np.sqrt(denominator[measurable])
        result[camera] = dict(wave=wave, residual=residual, flux=data["flux"][take],
                              model=data["model"][take], weight=weight, native=native, lesser=lesser,
                              good=good, sn=sn, coverage=coverage, full=full,
                              spacing=float(np.median(np.diff(wave))))
    return result


def interpolate_sn(predicted, arms):
    available = {c: a for c, a in arms.items() if a["wave"][0] < predicted < a["wave"][-1]}
    if not available:
        return dict(STATUS="OUT_OF_RANGE", SN=None, CAMERA="", COVERAGE=None, REASON="NO_CAMERA_COVERAGE")
    camera = min(available, key=lambda c: available[c]["spacing"])
    a, reason = available[camera], ""
    wave = a["wave"]
    right = int(np.searchsorted(wave, predicted)); left = right - 1
    if np.isclose(wave[right], predicted, rtol=0, atol=1e-10): left = right
    elif np.isclose(wave[left], predicted, rtol=0, atol=1e-10): right = left
    ids = np.array([left, right])
    if np.min(a["coverage"][ids]) < MIN_KERNEL_COVERAGE: reason = "INSUFFICIENT_KERNEL_COVERAGE"
    elif wave[right] - wave[left] > MAX_GAP_FACTOR * a["spacing"]: reason = "INTERPOLATION_GAP"
    elif not np.isfinite(a["sn"][ids]).all(): reason = "ZERO_INFORMATION"
    sn = None if reason else float(np.interp(predicted, wave[ids], a["sn"][ids]))
    nearest = left if abs(wave[left] - predicted) <= abs(wave[right] - predicted) else right
    return dict(STATUS="UNMEASURABLE" if reason else "MEASURED", SN=sn, CAMERA=camera,
                COVERAGE=float(np.min(a["coverage"][ids])), REASON=reason)


def measure(centre, arms):
    return interpolate_sn(centre, arms)
def branches(identity):
    result = [("CENTROID", REST[identity])]
    if len(COMPONENTS[identity]) == 2:
        result.extend(zip(("BLUE_COMPONENT", "RED_COMPONENT"), COMPONENTS[identity]))
    return result


def diagnose(observation, arms, wave0, wave_reference):
    rows = []
    for identity in HYPOTHESES:
        for anchor, anchor_rest in branches(identity):
            redshift = wave0 / anchor_rest - 1
            if redshift < 0:
                continue
            for family in REST:
                for location, line_rest in branches(family):
                    centre = wave0 * line_rest / anchor_rest
                    measurement = measure(centre, arms)
                    rows.append(dict(SOURCE=observation["source_label"], OBSERVATION=observation["observation"],
                                     WAVE_REFERENCE=wave_reference, PRIMARY_WAVE_A=wave0,
                                     IDENTITY=identity, ANCHOR_BRANCH=anchor, IDENTITY_REST_A=anchor_rest,
                                     HYPOTHESIS_Z=redshift, FOREGROUND_Z=observation["z_foreground"],
                                     SOURCE_BEHIND_FOREGROUND=redshift > observation["z_foreground"],
                                     LINE_GROUP=family, LINE_LOCATION=location, REST_A=line_rest,
                                     EXPECTED_A=centre, IS_PRIMARY_FAMILY=family == identity,
                                     TRIGGER_GE2P5=measurement["SN"] is not None and measurement["SN"] >= LEGACY_COMPANION_THRESHOLD,
                                     **measurement))
    return rows


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    parents = {r['observation']:r for r in read(DATA/'spectra/parent_products.csv')}
    anchors = read(DATA/'selection/review_anchors.csv')
    measurements = []
    for obs, parent in parents.items():
        subdir = DATA/'spectra' if obs == parent['source_label'] else DATA/'spectra/repeat'
        with fits.open(subdir/(obs+'.fits')) as hdus:
            table = hdus['SPECTRUM'].data
            data = {k:np.asarray(table[k.upper()]) for k in
                    ('flux','model','ivar','raw_mask','camera','residual','search_good','res_ivar')}
            data.update(wave=table['WAVELENGTH'], SPECSCALE=float(parent['specscale']))
            arms = filtered_arms(data,parent['instrument'])
        for r in anchors:
            if r['observation'] == obs:
                observation = dict(r,z_foreground=float(r['z_foreground']))
                measurements.extend(diagnose(observation,arms,float(r['wave0']),r['wave_reference']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        fields = list(read(DATA/'selection/eight_companion_measurements.csv')[0])
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(measurements)
    print(f'{len(measurements)} fixed-position measurements')

if __name__ == '__main__':
    main()
