"""Fixed Redrock subtraction, native-pixel likelihood, noise scaling and two-frame vetoes."""
import csv
import hashlib
import json
import math
from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.sparse import csr_matrix, dia_matrix
from scipy.special import ndtr
from astropy.io import fits

import settings as s
from mask_reader import read_rows

C_KMS = 299792.458
CAMERAS = ('B', 'R', 'Z')
METHOD_VERSION = 'desi-p1d-karp-lesser-native-20261021-v1'
OII_METHOD = 'native-ivar-no-line-mask-adjacent-brackets-v1'


def config(variant):
    if variant != 'desi':
        raise ValueError('This independent version uses only the desi mask')
    frozen = json.loads((s.PACKAGE / 'noise_config.json').read_text())
    bundle = json.loads((s.MASK_BUNDLE / 'config.json').read_text())
    groups = []
    for group in bundle['groups']:
        rows = [row for _, row in read_rows(s.MASK_BUNDLE / group['path'])]
        groups.append(dict(group, rows=rows))
    mask_files = {str(p.relative_to(s.MASK_BUNDLE)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [s.MASK_BUNDLE / 'config.json', *sorted((s.MASK_BUNDLE / 'tables').glob('*.txt'))] if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    if s.USE_SKYRENORM:
        raise ValueError('This frozen native-IVAR workflow requires USE_SKYRENORM=False')
    return dict(method=METHOD_VERSION, variant=variant,
        line_mask=dict(bundle_id=bundle['bundle_id'], groups=groups, file_sha256=mask_files,
                       endpoints='inclusive', target_foreground_redshift=True,
                       sky_foreground=False), native_edge_pixels=s.NATIVE_EDGE_PIXELS,
        specscale=frozen['specscale'], search=dict(wavelength_min_A=s.WAVE_MIN_A,
        wavelength_max_A=s.WAVE_MAX_A, sn_threshold=s.SN_THRESHOLD, maxhits=s.MAX_HITS,
        sigma_v_km_s=s.SIGMA_V_KMS, min_kernel_coverage=s.MIN_KERNEL_COVERAGE,
        legacy_kernel_length_pixels=s.KERNEL_LENGTH, legacy_kernel_sigma_pixels=s.KERNEL_SIGMA_PIXELS),
        use_skyrenorm=False, histogram=s.HISTOGRAM, oii_rest_A=s.OII_REST_A,
        companions=s.COMPANIONS, oii_veto_sn=s.OII_VETO_SN,
        max_native_gap_factor=s.MAX_NATIVE_GAP_FACTOR,
        oii_method='native adjacent brackets; full kernel and valid centre; any signed SN >=2.5')


def eligible_rows(coadd, redrock):
    fm, rr = coadd['FIBERMAP'].data, redrock['REDSHIFTS'].data
    survey = str(coadd[0].header['SURVEY']).strip().lower()
    target_column, lrg_bits = s.LRG_SELECTION[survey]
    if fm['TARGETID'].dtype.kind not in 'iu' or rr['TARGETID'].dtype.kind not in 'iu':
        raise ValueError('TARGETID must be an integer FITS column')
    required_fm = {'TARGETID', 'OBJTYPE', 'COADD_FIBERSTATUS', target_column}
    required_rr = {'TARGETID', 'SPECTYPE', 'ZWARN', 'Z', 'NCOEFF', 'COEFF'}
    if not required_fm.issubset(fm.names) or not required_rr.issubset(rr.names):
        raise ValueError('Missing sample eligibility columns')
    index = {int(t): j for j, t in enumerate(rr['TARGETID'])}
    if len(index) != len(rr) or len(set(int(t) for t in fm['TARGETID'])) != len(fm):
        raise ValueError('Duplicate TARGETID within one coadd/Redrock')
    targets, sky, entry_galaxies = [], [], 0
    for j, fiber in enumerate(fm):
        if str(fiber['OBJTYPE']).strip() == 'SKY' and int(fiber['COADD_FIBERSTATUS']) == 0:
            sky.append(j)
        if int(fiber['TARGETID']) not in index:
            continue
        fit = rr[index[int(fiber['TARGETID'])]]
        n = int(fit['NCOEFF'])
        coeff = np.asarray(fit['COEFF'], float)[:n]
        if (str(fiber['OBJTYPE']).strip() == 'TGT' and int(fiber['COADD_FIBERSTATUS']) == 0
                and str(fit['SPECTYPE']).strip() == 'GALAXY' and int(fit['ZWARN']) == 0
                and np.isfinite(float(fit['Z'])) and n > 0 and len(coeff) == n
                and np.all(np.isfinite(coeff))):
            # The original entrypoint checks galaxies before its LRG-bit gate.
            entry_galaxies += 1
            if int(fiber[target_column]) & lrg_bits:
                targets.append(j)
    return targets, sky, index, entry_galaxies


def load_basis():
    with fits.open(s.TEMPLATE, memmap=False) as h:
        if str(h[0].header['RRTYPE']).strip() != 'GALAXY' or str(h[0].header['VERSION']).strip() != '2.6':
            raise ValueError('Require GALAXY template v2.6')
        basis = np.asarray(h[0].data, float)
        wave = float(h[0].header['CRVAL1']) + float(h[0].header['CDELT1']) * np.arange(basis.shape[1])
    return wave, basis


def exposure_fiber(coadd,targetid):
    """A HEALPix FIBERMAP has no unique fibre; keep the modal exposure label."""
    if 'EXP_FIBERMAP' not in coadd:
        return -1
    table=coadd['EXP_FIBERMAP'].data
    if 'FIBER' not in table.names:
        return -1
    values=np.asarray(table['FIBER'][table['TARGETID']==targetid],np.int64)
    if not len(values):
        return -1
    unique,counts=np.unique(values,return_counts=True)
    return int(unique[np.argmax(counts)])


def reconstruct(coadd, row, fit, basis_wave, basis):
    import hashlib
    z = float(fit['Z']) if fit is not None else np.nan
    coeff = np.asarray(fit['COEFF'], float)[:int(fit['NCOEFF'])] if fit is not None else np.array([])
    if len(coeff) > len(basis) or (fit is not None and z <= -1):
        raise ValueError('Invalid Redrock coefficient count/redshift')
    rest_model = coeff @ basis[:len(coeff)] if fit is not None else None
    parts, digest = [], hashlib.sha256()
    for c in CAMERAS:
        wave = np.asarray(coadd[f'{c}_WAVELENGTH'].data, float)
        if len(wave) < 2 or not np.all(np.isfinite(wave)) or np.any(np.diff(wave) <= 0):
            raise ValueError(f'Invalid native wavelength grid: {c}')
        flux = np.asarray(coadd[f'{c}_FLUX'].data[row], float)
        ivar = np.asarray(coadd[f'{c}_IVAR'].data[row], float)
        raw_mask = np.asarray(coadd[f'{c}_MASK'].data[row], np.int64)
        if fit is not None:
            diag = np.asarray(coadd[f'{c}_RESOLUTION'].data[row], float)
            half = diag.shape[0] // 2
            resolution = dia_matrix((diag, np.arange(half, -half-1, -1)), shape=(len(wave), len(wave)))
            model = np.asarray(resolution @ np.interp(wave/(1+z), basis_wave, rest_model, left=0., right=0.))
            digest.update(np.ascontiguousarray(diag).tobytes())
        else:
            model = np.zeros(len(wave))
        for a in (wave, flux, ivar, raw_mask):
            digest.update(np.ascontiguousarray(a).tobytes())
        parts.append((wave, flux, ivar, raw_mask, model, np.full(len(wave), c)))
    digest.update(coeff.tobytes())
    digest.update(np.asarray([z], np.float64).tobytes())
    joined = [np.concatenate([p[j] for p in parts]) for j in range(6)]
    order = np.argsort(joined[0], kind='stable')
    a = dict(zip(('wave', 'flux', 'ivar', 'raw_mask', 'model', 'camera'), (x[order] for x in joined)))
    a['residual'] = a['flux'] - a['model']
    a['input_arrays_sha256'] = digest.hexdigest()
    return a


def line_mask(wave, lines, half_widths):
    good = np.ones(len(wave), bool)
    for line, half in zip(lines, np.broadcast_to(half_widths, np.shape(lines))):
        good &= np.abs(np.log(wave / line)) > half / C_KMS
    return good


@lru_cache(maxsize=16)
def observed_mask(wave_bytes, intervals):
    """Cache the fixed observed-frame mask on each native grid."""
    wave = np.frombuffer(wave_bytes, dtype=np.float64)
    good = np.ones(len(wave), bool)
    for lower, upper in intervals:
        good &= ~((wave >= lower) & (wave <= upper))
    good.setflags(write=False)
    return good


def bundle_masks(wave, source, z, cfg):
    """Shift only the foreground masks to the target redshift."""
    if source not in ('TARGET', 'SKY'):
        raise ValueError('source must be TARGET or SKY')
    # The parent sample allows negative redshifts, so shift the line list by the measured 1 + z.
    if source == 'TARGET' and (not np.isfinite(z) or z <= -1):
        raise ValueError('Mask requires a finite foreground redshift > -1')
    groups = cfg['line_mask']['groups']
    bounds = tuple((float(r[1]), float(r[2])) for g in groups
                   if g['id'] == 'observed' for r in g['rows'])
    masks = dict(observed=observed_mask(np.asarray(wave, np.float64).tobytes(), bounds).copy(),
                 foreground_emission=np.ones(len(wave), bool),
                 foreground_residual=np.ones(len(wave), bool))
    if source == 'TARGET':
        for group in groups:
            if group['id'] == 'observed':
                continue
            for name, rest, width in group['rows']:
                centre = float(rest) * (1.0 + float(z))
                if group['width_rule'] == 'linear_fractional_velocity_full_width':
                    half = float(width) / (2.0 * C_KMS)
                    lower, upper = centre * (1 - half), centre * (1 + half)
                elif group['width_rule'] == 'log_velocity_half_width':
                    lower = centre * math.exp(-float(width) / C_KMS)
                    upper = centre * math.exp(float(width) / C_KMS)
                else:
                    raise ValueError('Unknown width rule: ' + group['width_rule'])
                masks[group['id']] &= ~((wave >= lower) & (wave <= upper))
    masks['good'] = np.isfinite(wave) & (wave > 0)
    for name in ('observed', 'foreground_emission', 'foreground_residual'):
        masks['good'] &= masks[name]
    return masks


def prepare(a, source, z, cfg):
    wave, flux, ivar, camera = (a[k] for k in ('wave', 'flux', 'ivar', 'camera'))
    native = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0) & (a['raw_mask'] == 0)
    edge = cfg['native_edge_pixels']
    for c in CAMERAS:
        ix = np.flatnonzero(camera == c)
        if edge and len(ix):
            native[ix[:edge]] = False
            native[ix[-edge:]] = False
    masks = bundle_masks(wave, source, z, cfg)
    foreground = masks['foreground_emission'] & masks['foreground_residual']
    sky = masks['observed']
    good = native & masks['good']
    pre = np.where(good, ivar, 0.)
    values = a['residual'][pre > 0] * np.sqrt(pre[pre > 0])
    q = cfg['specscale']
    scale = 1. if len(values) < q['min_pixels'] else max(
        np.diff(np.quantile(values, [q['quantile_low'], q['quantile_high']]))[0] / q['gaussian_quantile_width'], 1.)
    if not np.isfinite(scale):
        raise ValueError('Nonfinite SPECSCALE')
    return dict(native_good=native, foreground_good=foreground, sky_good=sky,
                foreground_emission_good=masks['foreground_emission'],
                foreground_residual_good=masks['foreground_residual'],
                search_good=good, res_ivar=pre / scale**2, specscale=float(scale))


def pixel_edges(wave):
    return np.r_[wave[0] - (wave[1]-wave[0])/2, (wave[:-1]+wave[1:])/2,
                 wave[-1] + (wave[-1]-wave[-2])/2]


def gaussian_bins(wave, centre, cfg):
    edges = pixel_edges(wave)
    sigma = centre * cfg['sigma_v_km_s'] / C_KMS
    support = cfg['legacy_kernel_length_pixels'] / 2 / cfg['legacy_kernel_sigma_pixels']
    lo, hi = centre-support*sigma, centre+support*sigma
    first = max(np.searchsorted(edges, lo, side='right')-1, 0)
    last = min(np.searchsorted(edges, hi, side='left'), len(wave)-1)
    ix = np.arange(first, last+1)
    kernel = (ndtr((np.minimum(edges[ix+1], hi)-centre)/sigma)
              - ndtr((np.maximum(edges[ix], lo)-centre)/sigma)) / (ndtr(support)-ndtr(-support))
    return ix, kernel, lo, hi, edges


@lru_cache(maxsize=12)
def filter_matrix(wave_bytes, parameters):
    wave = np.frombuffer(wave_bytes, dtype=np.float64)
    cfg = dict(zip(('wavelength_min_A','wavelength_max_A','sigma_v_km_s',
                    'legacy_kernel_length_pixels','legacy_kernel_sigma_pixels'), parameters))
    rows, cols, values = [], [], []
    for j in np.flatnonzero((wave >= cfg['wavelength_min_A']) & (wave <= cfg['wavelength_max_A'])):
        ix, kernel, *_ = gaussian_bins(wave, wave[j], cfg)
        rows.extend([j]*len(ix)); cols.extend(ix); values.extend(kernel)
    matrix = csr_matrix((values, (rows, cols)), shape=(len(wave), len(wave)))
    return matrix, matrix.multiply(matrix), np.gradient(wave)


def filter_camera(wave, residual, ivar, cfg):
    params = tuple(cfg[k] for k in ('wavelength_min_A','wavelength_max_A','sigma_v_km_s',
                                   'legacy_kernel_length_pixels','legacy_kernel_sigma_pixels'))
    matrix, square, dlam = filter_matrix(np.asarray(wave, np.float64).tobytes(), params)
    f, w = residual * dlam, ivar / dlam**2
    valid = np.isfinite(f) & np.isfinite(w) & (w > 0)
    w = np.where(valid, w, 0.)
    numerator = matrix @ (np.where(valid, f, 0.) * w)
    denominator = square @ w
    coverage = matrix @ valid.astype(float)
    good = (coverage >= cfg['min_kernel_coverage']) & (denominator > 0)
    sn, flux, error = (np.full(len(wave), np.nan) for _ in range(3))
    sn[good] = numerator[good]/np.sqrt(denominator[good])
    flux[good] = numerator[good]/denominator[good]
    error[good] = 1/np.sqrt(denominator[good])
    return sn, flux, error, coverage


def peaks_from_sn(wave, camera, sn, flux, error, cfg):
    above = ((wave >= cfg['wavelength_min_A']) & (wave <= cfg['wavelength_max_A'])
             & np.isfinite(sn) & (sn > cfg['sn_threshold']))
    blocks, start = [], None
    for j, yes in enumerate(above):
        if start is not None and (not yes or camera[j] != camera[j-1]):
            blocks.append((start, j)); start = None
        if yes and start is None:
            start = j
    if start is not None:
        blocks.append((start, len(wave)))
    accepted = len(blocks) <= cfg['maxhits']
    peaks = []
    for block, (first, stop) in enumerate(blocks, 1):
        j = first + int(np.argmax(sn[first:stop]))
        peaks.append(dict(BLOCK_ID=block, FIRST=first, STOP=stop, PEAK_INDEX=j,
            WAVE=float(wave[j]), SN=float(sn[j]), LINE_FLUX=float(flux[j]),
            LINE_FLUX_ERR=float(error[j]), CAMERA=str(camera[j]),
            N_BLOCKS_IN_SPECTRUM=len(blocks), SUBMITTED=accepted))
    return peaks, accepted


def search(a, prepared, cfg):
    wave, camera = a['wave'], a['camera']
    sn, flux, error = (np.full(len(wave), np.nan) for _ in range(3))
    coverage = np.zeros(len(wave))
    for c in CAMERAS:
        ix = np.flatnonzero(camera == c)
        if len(ix):
            sn[ix], flux[ix], error[ix], coverage[ix] = filter_camera(
                wave[ix], a['residual'][ix], prepared['res_ivar'][ix], cfg['search'])
    peaks, accepted = peaks_from_sn(wave, camera, sn, flux, error, cfg['search'])
    return dict(mf_sn=sn, mf_flux=flux, mf_error=error, coverage=coverage,
                peaks=peaks, accepted=accepted)


def histogram_cut(target_wave, target_z, sky_wave, sky_z, frame, cfg):
    def coordinates(wave, z):
        wave, z = np.asarray(wave, float), np.asarray(z, float)
        if frame == 'rest':
            z = np.where(np.isfinite(z), z, cfg['sky_restframe_z_when_missing'])
            return np.log10(wave/(1+z))
        return np.log10(wave)
    tv, sv = coordinates(target_wave, target_z), coordinates(sky_wave, sky_z)
    empty = np.array([])
    if np.isfinite(tv).sum() <= 1:
        return dict(base=empty, counts=empty.astype(int), baseline=empty, threshold=empty,
            seed=empty.astype(bool), grown=empty.astype(bool),
            target_cut=np.zeros(len(tv), bool), sky_cut=np.zeros(len(sv), bool))
    dlog = cfg['dlog10lambda']
    low, high = np.min(tv[np.isfinite(tv)]), np.max(tv[np.isfinite(tv)])
    n = max(int(np.ceil((high-low)/dlog)), 1)
    counts, _ = np.histogram(tv[np.isfinite(tv)], bins=n, range=(low, low+n*dlog))
    base = low + dlog * (np.arange(n)+.5)
    half = cfg['median_half_width_bins']
    baseline = median_filter(counts.astype(float), size=2*half+1, mode='nearest')
    if n > half+1:
        baseline[:half+1] = baseline[half+1]
        baseline[n-half-1:] = baseline[n-half-2]
    baseline = np.maximum(baseline, cfg['baseline_floor'])
    threshold = baseline + cfg['sigma_threshold'] * np.sqrt(baseline)
    seed = counts > threshold
    grown = maximum_filter1d(seed.astype(np.int8), size=2*cfg['grow_bins']+1, mode='nearest') > 0
    def assign(values):
        return np.interp(values, base, grown.astype(float), left=0., right=0.) > .5
    return dict(base=base, counts=counts, baseline=baseline, threshold=threshold,
                seed=seed, grown=grown, target_cut=assign(tv), sky_cut=assign(sv))


def companion_config(cfg):
    """Record the step 04 method separately to preserve the step 02 search settings and array hashes."""
    return dict(method=OII_METHOD, artificial_line_masks=False,
        weights='native IVAR / frozen SPECSCALE**2',
        native_edge_pixels=cfg['native_edge_pixels'],
        kernel={k: cfg['search'][k] for k in ('sigma_v_km_s', 'min_kernel_coverage',
            'legacy_kernel_length_pixels', 'legacy_kernel_sigma_pixels')},
        max_native_gap_factor=cfg['max_native_gap_factor'],
        oii_rest_A=cfg['oii_rest_A'], companions=cfg['companions'],
        oii_veto_sn=cfg['oii_veto_sn'])


def companion_arrays(a, cfg):
    """Restore native weights for companion lines while preserving the search mask, main peak and SPECSCALE."""
    scale = float(a['SPECSCALE'])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid frozen SPECSCALE')
    native = (np.isfinite(a['wave']) & np.isfinite(a['flux']) & np.isfinite(a['residual'])
              & np.isfinite(a['ivar']) & (a['ivar'] > 0) & (a['raw_mask'] == 0))
    edge = cfg['native_edge_pixels']
    for camera in CAMERAS:
        ix = np.flatnonzero(a['camera'] == camera)
        if edge and len(ix):
            native[ix[:edge]] = False
            native[ix[-edge:]] = False
    return dict(a, native_good=native,
                res_ivar=np.where(native, a['ivar']/scale**2, 0.))


def native_measurement(arm, index, cfg):
    wave, residual, weight = (arm[k] for k in ('wave','residual','res_ivar'))
    ix, kernel, lo, hi, edges = gaussian_bins(wave, wave[index], cfg['search'])
    dlam = np.gradient(wave)
    f, w = residual[ix]*dlam[ix], weight[ix]/dlam[ix]**2
    good = np.isfinite(f) & np.isfinite(w) & (w > 0)
    coverage = float(np.sum(kernel[good]))
    reason = ''
    if lo < edges[0] or hi > edges[-1]:
        reason = 'ARM_BOUNDARY'
    elif np.any(np.diff(wave[ix]) > cfg['max_native_gap_factor']*np.median(np.diff(wave))):
        reason = 'NATIVE_WAVELENGTH_GAP'
    elif (not arm['native_good'][index] or arm['raw_mask'][index] != 0
          or not np.isfinite(residual[index]) or not np.isfinite(weight[index]) or weight[index] <= 0):
        reason = 'NATIVE_INVALID_CENTRE'
    if coverage < cfg['search']['min_kernel_coverage']:
        reason = reason or 'INSUFFICIENT_KERNEL_COVERAGE'
    denominator = float(np.sum(w[good]*kernel[good]**2))
    if denominator <= 0:
        reason = reason or 'ZERO_INFORMATION'
    result = dict(wave=float(wave[index]), sn=None, coverage=coverage,
                  status='UNAVAILABLE' if reason else 'AVAILABLE', reason=reason)
    if not reason:
        result['sn'] = float(np.sum(f[good]*w[good]*kernel[good]) / np.sqrt(denominator))
    return result


def measure_line(predicted, a, cfg):
    a = companion_arrays(a, cfg)
    arms = {}
    for c in CAMERAS:
        ix = np.flatnonzero(a['camera'] == c)
        if len(ix) < 2:
            continue
        arm = {k: a[k][ix] for k in ('wave','residual','res_ivar','raw_mask','native_good')}
        wave = arm['wave']
        if not wave[0] < predicted < wave[-1]:
            continue
        right = int(np.searchsorted(wave, predicted)); left = right-1
        if np.isclose(wave[right], predicted, rtol=0, atol=1e-10):
            left = right
        elif np.isclose(wave[left], predicted, rtol=0, atol=1e-10):
            right = left
        first = native_measurement(arm, left, cfg)
        second = native_measurement(arm, right, cfg) if left != right else first.copy()
        reason = '|'.join(dict.fromkeys(r['reason'] for r in (first, second) if r['reason']))
        if wave[right]-wave[left] > cfg['max_native_gap_factor']*np.median(np.diff(wave)):
            reason = 'INTERPOLATION_WAVELENGTH_GAP'
        sn = None if reason else float(np.interp(predicted, [wave[left],wave[right]], [first['sn'],second['sn']]))
        arms[c] = dict(status='UNAVAILABLE' if reason else 'AVAILABLE', reason=reason, sn=sn,
            coverage=min(first['coverage'], second['coverage']), left=first, right=second,
            spacing=float(np.median(np.diff(wave))))
    if not arms:
        return dict(wave=float(predicted), camera='', sn=None, coverage=None,
                    status='UNAVAILABLE', reason='NO_CAMERA_COVERAGE', arms={})
    # Decide arm from sampling, before looking at measured S/N. Do not try a
    # second arm just because the prescribed arm is masked or has lower S/N.
    selected = min(arms, key=lambda c: arms[c]['spacing'])
    return dict(arms[selected], wave=float(predicted), camera=selected, arms=arms)


def oii_test(hit_wave, a, cfg):
    lines = {name: measure_line(hit_wave*rest/cfg['oii_rest_A'], a, cfg)
             for name, rest in cfg['companions'].items()}
    available = [r['sn'] for r in lines.values() if r['status'] == 'AVAILABLE']
    all_available = len(available) == 3
    veto = any(sn >= cfg['oii_veto_sn'] for sn in available)
    quad = float(np.linalg.norm(available)) if all_available else None
    return dict(status='REJECTED_OII' if veto else 'OII_TEST_PASSED' if all_available else 'REVIEW_REQUIRED',
        all_lines_available=all_available, n_available=len(available), veto=veto,
        quadrature_diagnostic=quad, paper_diagnostic_veto=quad > cfg['oii_veto_sn'] if quad is not None else None,
        lines=lines, method=OII_METHOD)
