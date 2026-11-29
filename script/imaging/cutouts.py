"""Extract 100-pixel native VIS cutouts from DR1 MER products and assess pixel validity."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.nddata import Cutout2D
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales
    from reportlab.lib.pagesizes import A3, A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfgen import canvas
except ImportError as exc:
    raise SystemExit("Missing dependency: {}\nInstall with:\n  {} -m pip install numpy astropy pillow reportlab".format(
        exc, sys.executable))


# Use one imaging position per TARGETID from the merged target catalogue. The full peak catalogue is stored separately.
DEFAULT_INPUT_CSV = Path(__file__).resolve().parents[2] / 'data/catalogues/desi_lesser_3591.csv'
ADJACENT_MOSAICS_CSV = Path(__file__).resolve().parent / 'dr1_vis_mosaics.csv'

TAP_URL = 'https://eas.esac.esa.int/tap-server/tap/sync'
CUTOUT_URL = 'https://eas.esac.esa.int/sas-cutout/cutout'
IRSA_ROOT = 'https://irsacloud.ipac.caltech.edu/ibe/data/euclid/dr1/MER'
NETWORK_PROXY = 'direct'
RANGE_CONNECTIONS = threading.BoundedSemaphore(8)
RANGE_STATS_LOCK = threading.Lock()
QUERY = ("SELECT tile_index,ra,dec,stc_s,file_name,file_path,processing_mode,zero_point "
         "FROM dr1.mosaic_product WHERE filter_name='VIS' "
         "AND file_name LIKE 'EUC_MER_BGSUB%'")
MAX_MOSAICS = 100000
READY = {'ok', 'partial'}
PRINT_LOCK = threading.Lock()
FIELDS = ['input_row', 'target_id', 'lesser_id', 'record_id', 'ra_deg', 'dec_deg',
          'primary_input_row', 'is_duplicate', 'status', 'image_status', 'fits_file',
          'tile_index', 'processing_mode', 'valid_fraction', 'central_valid_fraction',
          'pixel_scale_arcsec', 'backend', 'bytes_downloaded', 'parent_file_bytes',
          'range_requests', 'download_url', 'message']


def say(*args):
    with PRINT_LOCK:
        print(*args, flush=True)


def atomic_bytes(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    temporary.write_bytes(body)
    os.replace(str(temporary), str(path))


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))


def write_csv(path, rows, fields=FIELDS):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, out.getvalue().encode('utf-8-sig'))


class DownloadError(RuntimeError):
    """A remote product could not be downloaded after the allowed attempts."""


def network_opener():
    """Choose proxy explicitly; TLS certificate verification remains enabled."""
    if NETWORK_PROXY == 'auto':
        handler = urllib.request.ProxyHandler()
    elif NETWORK_PROXY == 'direct':
        handler = urllib.request.ProxyHandler({})
    else:
        handler = urllib.request.ProxyHandler({'http': NETWORK_PROXY, 'https': NETWORK_PROXY})
    return urllib.request.build_opener(handler)


def fetch_bytes(url, *, timeout=90, retries=3, max_bytes=64000000):
    """Bounded downloads; retry only transient network/server failures."""
    endpoint = urllib.parse.urlsplit(url)
    label = '{}{}'.format(endpoint.hostname, endpoint.path)
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'Euclid-VIS-contact-sheet/1.0'})
            with network_opener().open(request, timeout=timeout) as response:
                if int(response.headers.get('Content-Length', '0')) > max_bytes:
                    raise ValueError('Response is too large for the requested product')
                body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise ValueError('Response exceeded download-size limit')
            return body
        except urllib.error.HTTPError as exc:
            retryable = exc.code in (408, 429) or 500 <= exc.code < 600
            detail = exc.read(400).decode('utf-8', errors='replace')
            exc.close()
            reason = 'HTTP {}: {}'.format(exc.code, detail)
            if not retryable or attempt + 1 == retries:
                raise DownloadError('{} failed (attempt {}/{}): {}'.format(
                    label, attempt + 1, retries, reason)) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = str(exc)
            if attempt + 1 == retries:
                raise DownloadError('{} failed after {} attempt(s), timeout={}s: {}'.format(
                    label, retries, timeout, reason)) from exc
        delay = min(2 ** (attempt + 1), 10)
        say('Request failed:', label, '| attempt {}/{} | {} | retrying in {}s'.format(
            attempt + 1, retries, reason, delay))
        time.sleep(delay)
    raise DownloadError('Download failed: ' + label)


def read_http_range(url, start, end, args, stats):
    """Require HTTP 206 and exact Content-Range. Never read a full mosaic."""
    for attempt in range(args.retries):
        try:
            request = urllib.request.Request(url, headers={
                'User-Agent': 'Euclid-VIS-range-cutout/1.0',
                'Range': 'bytes={}-{}'.format(start, end), 'Accept-Encoding': 'identity'})
            with RANGE_CONNECTIONS:
                with network_opener().open(request, timeout=args.timeout) as response:
                    if response.status != 206:
                        raise DownloadError('Mirror did not honor HTTP byte ranges; refusing a full-image download')
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if not match:
                        raise DownloadError('Missing/invalid Content-Range')
                    actual_start, actual_end, total = map(int, match.groups())
                    if actual_start != start or actual_end != min(end, total - 1):
                        raise DownloadError('Mirror returned the wrong byte range')
                    expected = actual_end - actual_start + 1
                    body = response.read(expected + 1)
                    if len(body) != expected:
                        raise DownloadError('Incomplete byte-range response')
            with RANGE_STATS_LOCK:
                if stats.get('parent_file_bytes') not in (None, total):
                    raise DownloadError('Remote FITS size changed between range requests')
                stats['parent_file_bytes'] = total
                stats['bytes_downloaded'] += len(body)
                stats['range_requests'] += 1
            return body
        except urllib.error.HTTPError as exc:
            retryable = exc.code in (408, 429) or 500 <= exc.code < 600
            detail = exc.read(300).decode('utf-8', errors='replace')
            exc.close()
            if not retryable or attempt + 1 == args.retries:
                raise DownloadError('IRSA HTTP {}: {}'.format(exc.code, detail)) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt + 1 == args.retries:
                raise DownloadError('IRSA range request failed: {}'.format(exc)) from exc
        time.sleep(min(2 ** (attempt + 1), 10))
    raise DownloadError('IRSA byte-range request failed')


def irsa_image_url(product):
    return '{}/{}/VIS/{}'.format(IRSA_ROOT, urllib.parse.quote(str(product['tile_index']), safe=''),
                                urllib.parse.quote(product['file_name'], safe=''))


def irsa_cutout_bytes(url, ra, dec, args):
    """Read an uncompressed primary FITS rectangle from the IRSA mirror.

    Read only the requested columns of each row. A typical 100x100 float32
    cutout transfers about 69 KB including its header, instead of a 1.47 GB
    mosaic. At most eight range connections run globally across all targets.
    """
    stats = dict(backend='irsa-range', bytes_downloaded=0, parent_file_bytes=None, range_requests=0)
    raw = read_http_range(url, 0, 28799, args, stats)

    def end_position(body):
        return next((i + 80 for i in range(0, len(body) - 79, 80)
                     if body[i:i + 8] == b'END     '), None)

    header_end = end_position(raw)
    if header_end is None:
        raw = read_http_range(url, 0, 184319, args, stats)
        header_end = end_position(raw)
    if header_end is None:
        raise DownloadError('FITS primary header is unexpectedly large or invalid')
    header = fits.Header.fromstring(raw[:header_end].decode('ascii'), sep='')
    dtypes = {8: 'u1', 16: '>i2', 32: '>i4', 64: '>i8', -32: '>f4', -64: '>f8'}
    bitpix = header.get('BITPIX')
    if not header.get('SIMPLE') or header.get('NAXIS') != 2 or bitpix not in dtypes:
        raise DownloadError('Range backend requires an uncompressed 2-D primary FITS image')
    width, height = int(header['NAXIS1']), int(header['NAXIS2'])
    if min(width, height) < 1:
        raise DownloadError('Empty primary FITS image')
    data_offset = ((header_end + 2879) // 2880) * 2880
    itemsize = abs(bitpix) // 8
    # Zero-stride view supplies the parent shape to Astropy without allocating
    # a 19200x19200 array. Only the requested small pixel rectangle is stored.
    dummy = np.broadcast_to(np.zeros((1, 1), dtype=np.float32), (height, width))
    crop = Cutout2D(dummy, SkyCoord(ra, dec, unit='deg', frame='icrs'),
                    (args.size, args.size), wcs=WCS(header).celestial,
                    mode='partial', fill_value=np.nan, copy=False)
    ys, xs = crop.slices_original
    count = ys.stop - ys.start
    rectangle = np.empty((count, xs.stop - xs.start), dtype=dtypes[bitpix])

    def one_row(index):
        first = data_offset + ((ys.start + index) * width + xs.start) * itemsize
        last = first + (xs.stop - xs.start) * itemsize - 1
        body = read_http_range(url, first, last, args, stats)
        return index, np.frombuffer(body, dtype=dtypes[bitpix])

    with ThreadPoolExecutor(max_workers=min(args.range_workers, count)) as pool:
        pending = [pool.submit(one_row, index) for index in range(count)]
        try:
            for completed, future in enumerate(as_completed(pending), 1):
                index, values = future.result()
                rectangle[index] = values
                if completed % 25 == 0:
                    tile = re.search(r'TILE(\d+)', url)
                    say('IRSA tile', tile.group(1) if tile else '', 'rows', completed, '/', count)
        except Exception:
            for future in pending:
                future.cancel()
            raise
    blank = rectangle == header['BLANK'] if bitpix > 0 and 'BLANK' in header else None
    values = rectangle.astype(np.float64)
    values = values * float(header.get('BSCALE', 1)) + float(header.get('BZERO', 0))
    if blank is not None:
        values[blank] = np.nan
    image = np.full((args.size, args.size), np.nan, dtype=np.float32)
    image[crop.slices_cutout] = values.astype(np.float32)
    for key in ('BSCALE', 'BZERO', 'BLANK'):
        header.pop(key, None)
    if not isinstance(header.get('EXTNAME'), str):
        header.pop('EXTNAME', None)
    header.update(crop.wcs.to_header(relax=True))
    header['REQRA'] = ra
    header['REQDEC'] = dec
    header['BACKEND'] = 'IRSA-RANGE'
    header.add_history('Native pixel rectangle read from IRSA using verified HTTP byte ranges.')
    output = io.BytesIO()
    fits.PrimaryHDU(image, header=header).writeto(output, checksum=True)
    return output.getvalue(), stats


def load_mosaics(args, outdir):
    if args.mosaics_csv:
        path = Path(args.mosaics_csv).expanduser()
    elif ADJACENT_MOSAICS_CSV.is_file() and not args.refresh_metadata:
        path = ADJACENT_MOSAICS_CSV
    else:
        path = outdir / 'cache/dr1_vis_mosaics.csv'
    if args.refresh_metadata and args.mosaics_csv:
        raise ValueError('--refresh-metadata cannot overwrite an explicitly supplied --mosaics-csv')
    if not path.is_file() or args.refresh_metadata:
        if args.offline:
            raise RuntimeError('Offline mode needs an existing mosaic CSV: use --mosaics-csv PATH')
        query_url = TAP_URL + '?' + urllib.parse.urlencode({
            'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv',
            'MAXREC': MAX_MOSAICS, 'QUERY': QUERY})
        say('Downloading DR1 VIS footprint metadata (not full images)...')
        timeout = args.metadata_timeout if args.metadata_timeout is not None else max(args.timeout, 180)
        say('Metadata timeout:', timeout, 'seconds per attempt; attempts:', args.retries)
        try:
            body = fetch_bytes(query_url, timeout=timeout, retries=args.retries)
        except DownloadError as exc:
            raise DownloadError(
                'Could not download DR1 VIS footprint metadata. {}\n'
                'Check access to {} from this machine (including HTTP_PROXY/HTTPS_PROXY).\n'
                'To reuse metadata downloaded on another machine, pass --mosaics-csv PATH.\n'
                'A metadata CSV alone does not restore cutout downloads; those also need access to {}.\n'
                'No coverage decisions were made; rerun the same command once access is restored.'
                .format(exc, TAP_URL, CUTOUT_URL)) from exc
        rows = list(csv.DictReader(io.StringIO(body.decode('utf-8-sig'))))
        required = {'tile_index', 'ra', 'dec', 'stc_s', 'file_name', 'file_path'}
        if not rows or not required.issubset(rows[0]):
            raise RuntimeError('TAP did not return the requested mosaic columns: ' +
                               body[:300].decode('utf-8', errors='replace'))
        if len(rows) >= MAX_MOSAICS:
            raise RuntimeError('Metadata may be truncated; increase MAX_MOSAICS before continuing')
        atomic_bytes(path, body)
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    return Footprints(rows), fingerprint, path


def unit_vector(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)), axis=-1)


class Footprints:
    """Exact spherical point-in-convex-polygon tests, including RA wraparound."""
    def __init__(self, records):
        self.records, centers, radii, normals = [], [], [], []
        rejected = 0
        for row in records:
            try:
                if 'BGSUB-MOSAIC-VIS_' not in row['file_name']:
                    continue
                tokens = row['stc_s'].replace(',', ' ').split()
                if not tokens or tokens.pop(0).lower() != 'polygon':
                    raise ValueError('Expected a convex STC-S polygon')
                # Optional frame token: ICRS, J2000, etc.
                try:
                    float(tokens[0])
                except ValueError:
                    tokens.pop(0)
                coordinates = np.asarray([float(v) for v in tokens]).reshape(-1, 2)
                if len(coordinates) != 4:
                    raise ValueError('Expected a four-corner MER mosaic footprint')
                vertices = unit_vector(coordinates[:, 0], coordinates[:, 1])
                center = unit_vector(float(row['ra']), float(row['dec']))
                edges = np.cross(vertices, np.roll(vertices, -1, axis=0))
                edges /= np.linalg.norm(edges, axis=1)[:, None]
                radius = np.max(np.arccos(np.clip(vertices @ center, -1, 1))) + 1e-7
                self.records.append(row)
                centers.append(center)
                radii.append(np.cos(radius))
                normals.append(edges)
            except (ValueError, KeyError, IndexError):
                rejected += 1
        if not self.records:
            raise ValueError('No usable VIS mosaic footprints were loaded')
        if rejected:
            raise ValueError('{} invalid footprint records; refusing an incomplete coverage scan'.format(rejected))
        self.centers = np.asarray(centers)
        self.cos_radii = np.asarray(radii)
        self.normals = np.asarray(normals)
        say('Loaded', len(self.records), 'VIS mosaic footprints')

    def find(self, ra, dec):
        point = unit_vector(ra, dec)
        dots = np.einsum('ij,j->i', self.centers, point)
        nearby = np.flatnonzero(dots >= self.cos_radii)
        if not len(nearby):
            return []
        signs = np.einsum('ijk,k->ij', self.normals[nearby], point)
        inside = np.all(signs >= -1e-11, axis=1) | np.all(signs <= 1e-11, axis=1)
        indexes = nearby[inside].tolist()
        # Retain the pilot's wide-first preference. Try EVERY intersecting
        # mosaic if a preferred tile is blank or only partly usable.
        indexes.sort(key=lambda j: (self.records[j].get('processing_mode') != 'WIDE', -dots[j],
                                    self.records[j]['file_name']))
        return [self.records[j] for j in indexes]


def coordinate_key(ra, dec, size):
    text = '{}|{}|{}|VIS'.format(float(ra).hex(), float(dec).hex(), size)
    return hashlib.sha256(text.encode('ascii')).hexdigest()[:24]


def inspect_fits(body_or_path, ra, dec, size):
    """Integer pixel crop, WCS/center validation, and coverage diagnostics."""
    source = io.BytesIO(body_or_path) if isinstance(body_or_path, bytes) else body_or_path
    with fits.open(source, memmap=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None and h.data.ndim == 2), None)
        if hdu is None:
            raise ValueError('No 2-D science image in FITS response')
        if 'CHECKSUM' in hdu.header and hdu.verify_checksum() != 1:
            raise ValueError('FITS checksum mismatch')
        header = hdu.header.copy()
        wcs = WCS(header).celestial
        if not wcs.has_celestial:
            raise ValueError('Missing celestial WCS')
        position = SkyCoord(ra, dec, unit='deg', frame='icrs')
        crop = Cutout2D(np.asarray(hdu.data, dtype=np.float32), position, (size, size),
                        wcs=wcs, mode='partial', fill_value=np.nan, copy=True)
    data = np.asarray(crop.data, dtype=np.float32)
    x, y = crop.wcs.world_to_pixel(position)
    if max(abs(float(x) - (size - 1) / 2), abs(float(y) - (size - 1) / 2)) > 0.76:
        raise ValueError('Requested coordinate is not at the cutout center')
    scale = float(np.mean(proj_plane_pixel_scales(crop.wcs)) * 3600)
    if not math.isfinite(scale) or abs(scale - 0.1) > 0.002:
        raise ValueError('Unexpected VIS mosaic pixel scale: {}'.format(scale))
    valid = np.isfinite(data) & (data != 0)
    cx, cy = int(round(float(x))), int(round(float(y)))
    central = valid[max(0, cy - 2):min(size, cy + 3), max(0, cx - 2):min(size, cx + 3)]
    center_fraction = float(central.mean()) if central.size else 0.0
    fraction = float(valid.mean())
    if fraction < 0.1 or center_fraction < 0.5 or np.nanstd(data[valid]) == 0:
        raise ValueError('Blank/missing data at the galaxy position')
    status = 'ok' if fraction >= 0.98 and center_fraction == 1.0 else 'partial'
    if not isinstance(header.get('EXTNAME'), str):
        header.pop('EXTNAME', None)  # ESA can return an invalid blank primary EXTNAME.
    header.update(crop.wcs.to_header(relax=True))
    header['REQRA'] = (ra, 'Requested ICRS right ascension, degrees')
    header['REQDEC'] = (dec, 'Requested ICRS declination, degrees')
    header['RELEASE'] = 'Euclid DR1'
    header['FILTER'] = 'VIS'
    header.add_history('100% native pixels: integer crop only, no resampling or smoothing.')
    return data, header, dict(status=status, valid_fraction=fraction,
                             central_valid_fraction=center_fraction,
                             pixel_scale_arcsec=scale)


def save_fits(path, data, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    fits.PrimaryHDU(data=data, header=header).writeto(temporary, overwrite=True, checksum=True)
    os.replace(str(temporary), str(path))


def reuse_index(directories):
    result = {}
    for directory in directories:
        directory = Path(directory).expanduser().resolve()
        summary_path = directory / 'summary.json'
        if not summary_path.is_file():
            raise ValueError('Missing pilot summary: ' + str(summary_path))
        for row in json.loads(summary_path.read_text(encoding='utf-8')).get('cutouts', []):
            path = directory / row.get('fits_file', '')
            if path.is_file():
                result[(float(row['RA_DEG']), float(row['DEC_DEG']))] = (path, row)
    return result


def process_position(job, args, footprints, metadata_hash, imported):
    ra, dec, key = job['ra'], job['dec'], job['key']
    outdir = Path(args.outdir)
    relative = 'fits/{}_VIS_{}x{}.fits'.format(key, args.size, args.size)
    destination = outdir / relative
    cache_json = outdir / 'cache/positions' / (key + '.json')

    def persist(value):
        value.update(metadata_sha256=metadata_hash, size=args.size)
        atomic_json(cache_json, value)
        return value

    if destination.is_file() and not args.refresh_cutouts:
        try:
            _, _, quality = inspect_fits(destination, ra, dec, args.size)
            old = json.loads(cache_json.read_text()) if cache_json.is_file() else {}
            old.update(quality, fits_file=relative)
            return persist(old)
        except Exception as exc:
            say('Cached FITS will be retried:', key, str(exc))
    if not args.refresh_cutouts and (ra, dec) in imported:
        path, original = imported[(ra, dec)]
        try:
            data, header, quality = inspect_fits(path, ra, dec, args.size)
            save_fits(destination, data, header)
            return persist(dict(quality, fits_file=relative, tile_index=original.get('tile_index', ''),
                                processing_mode=original.get('processing_mode', ''),
                                download_url=original.get('download_url', ''), message='Imported existing pilot FITS'))
        except Exception as exc:
            say('Could not reuse', path.name, str(exc))

    products = footprints.find(ra, dec)
    if not products:
        return persist(dict(status='no_coverage', fits_file='', message='Outside known DR1 VIS mosaic footprints'))
    if cache_json.is_file() and not args.refresh_cutouts:
        old = json.loads(cache_json.read_text())
        if old.get('metadata_sha256') == metadata_hash and old.get('status') == 'blank':
            return old
    if args.offline:
        return dict(status='offline_missing', fits_file='', message='No reusable FITS; offline mode made no request')

    best = None
    messages, network_errors = [], 0
    for product in products:
        # The service returns a square bounding the circle. A 10-pixel margin
        # allows an exact 100x100 native-pixel crop centered with FITS WCS.
        radius = (args.size / 2 + 10) * 0.1 / 3600
        url = (irsa_image_url(product) if args.backend == 'irsa' else
               CUTOUT_URL + '?' + urllib.parse.urlencode({
                   'FILEPATH': product['file_path'].rstrip('/') + '/' + product['file_name'],
                   'POS': 'CIRCLE,{},{},{}'.format(ra, dec, radius), 'TAPCLIENT': 'ASTROQUERY'}))
        try:
            if args.backend == 'irsa':
                body, transport = irsa_cutout_bytes(url, ra, dec, args)
            else:
                body = fetch_bytes(url, timeout=args.timeout, retries=args.retries,
                                   max_bytes=max(5000000, 8 * (args.size + 32) ** 2 + 2000000))
                transport = dict(backend='esa-cutout', bytes_downloaded=len(body),
                                 parent_file_bytes='', range_requests=0)
        except Exception as exc:
            network_errors += 1
            messages.append('{}: {}'.format(product['tile_index'], exc))
            continue
        try:
            data, header, quality = inspect_fits(body, ra, dec, args.size)
        except Exception as exc:
            messages.append('{}: {}'.format(product['tile_index'], exc))
            continue
        info = dict(quality, **transport, fits_file=relative, tile_index=product['tile_index'],
                    processing_mode=product.get('processing_mode', ''), download_url=url,
                    message='Partial coverage' if quality['status'] == 'partial' else '')
        if best is None or quality['valid_fraction'] > best[0]['valid_fraction']:
            best = (info, data, header)
        if quality['status'] == 'ok':
            best = (info, data, header)
            break
    if best is not None:
        info, data, header = best
        save_fits(destination, data, header)
        say('Saved', job['id'], info['status'], 'tile', info['tile_index'],
            'via', info.get('backend', 'cache'),
            'downloaded {:.2f} MiB'.format(info.get('bytes_downloaded', 0) / 1024 ** 2))
        return persist(info)
    return persist(dict(status='error' if network_errors else 'blank', fits_file='',
                        message=' | '.join(messages)[:4000]))


def read_sources(args):
    with Path(args.input).expanduser().open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'RA_DEG', 'DEC_DEG'}.issubset(reader.fieldnames or []):
            raise ValueError('Input CSV must have RA_DEG and DEC_DEG columns')
        raw = list(reader)
    if args.limit:
        raw = raw[:args.limit]
    records, jobs, seen = [], [], {}
    for index, row in enumerate(raw, 1):
        record = dict(input_row=index, target_id=row.get('TARGETID', row.get('DESI_TARGETIDS', '')).strip(),
                      lesser_id=row.get('LESSER_ID', row.get('LESSER_IDS', '')).strip(), record_id=row.get('RECORD_ID', ''),
                      ra_deg=row['RA_DEG'], dec_deg=row['DEC_DEG'], status='pending', image_status='pending',
                      is_duplicate=False, primary_input_row=index)
        try:
            ra, dec = float(row['RA_DEG']), float(row['DEC_DEG'])
            if not (math.isfinite(ra) and math.isfinite(dec) and 0 <= ra < 360 and -90 <= dec <= 90):
                raise ValueError('RA must be in [0,360); Dec in [-90,90]; both must be finite')
            record.update(ra_deg=ra, dec_deg=dec)
        except (TypeError, ValueError) as exc:
            record.update(status='invalid_coordinate', image_status='invalid_coordinate', message=str(exc))
            records.append(record)
            continue
        coordinate = (ra, dec)
        if coordinate in seen:
            record.update(is_duplicate=True, primary_input_row=seen[coordinate], status='duplicate')
        else:
            seen[coordinate] = index
            jobs.append(dict(ra=ra, dec=dec, key=coordinate_key(ra, dec, args.size), input_row=index,
                             id=record['target_id'] or record['lesser_id'] or 'row{}'.format(index)))
        records.append(record)
    return records, jobs


def fill_manifest(records, results):
    output = []
    for source in records:
        row = source.copy()
        value = results.get(source['primary_input_row'])
        if value:
            row.update({k: v for k, v in value.items() if k in FIELDS})
            row['image_status'] = value['status']
            row['status'] = 'duplicate' if source['is_duplicate'] else value['status']
        output.append(row)
    return output


def grayscale_png(path, expected_size):
    with fits.open(path, memmap=False) as h:
        image = np.array(h[0].data, dtype=float)
    if image.shape != (expected_size, expected_size):
        raise ValueError('FITS dimensions do not match --size; use the original cutout size')
    valid = np.isfinite(image) & (image != 0)
    values = image[valid]
    if not values.size:
        raise ValueError('Blank cached image')
    median = float(np.median(values))
    sigma = 1.4826 * float(np.median(np.abs(values - median)))
    lo = median - max(sigma, 1e-12)
    hi = max(float(np.percentile(values, 99.5)), median + 8 * sigma, lo + 1e-10)
    normal = np.clip((np.nan_to_num(image, nan=lo) - lo) / (hi - lo), 0, 1)
    stretched = np.arcsinh(normal / 0.1) / np.arcsinh(10)
    pixels = np.rint(stretched * 255).astype(np.uint8)
    pixels[~valid] = 0
    # FITS lower-left origin -> PNG top-left origin; native pixels unchanged.
    return Image.fromarray(np.flipud(pixels).copy(), mode='L')


def render_pdf(records, args):
    outdir = Path(args.outdir)
    pdf_dir = outdir / 'pdf'
    pdf_dir.mkdir(exist_ok=True, parents=True)
    destination = pdf_dir / 'euclid_dr1_VIS_{}px.pdf'.format(args.size)
    temp = destination.with_name(destination.name + '.part')
    entries = [r for r in records if (args.keep_duplicates or not r.get('is_duplicate'))
               and (r.get('image_status') in READY or args.include_missing)]
    page_width, page_height = A3 if args.paper == 'A3' else A4
    if args.landscape:
        page_width, page_height = page_height, page_width
    margin, header_height, footer_height = 16.0, 23.0, 14.0
    cell_w = (page_width - 2 * margin) / args.cols
    cell_h = (page_height - 2 * margin - header_height - footer_height) / args.rows
    side = min(cell_w - 2, cell_h - 15)
    if side < 24:
        raise ValueError('Grid is too dense for this page size; reduce --cols or --rows')
    # Tight cells make a dense sheet. Crop the last page's unused rows by default.
    cell_h = side + 15
    per_page = args.cols * args.rows
    pages = max(1, math.ceil(len(entries) / per_page))
    pdf = canvas.Canvas(str(temp), pagesize=(page_width, page_height), pageCompression=1)
    pdf.setTitle('Euclid DR1 VIS grayscale cutouts')
    pdf.setAuthor('Euclid VIS cutout script')
    for page in range(pages):
        chunk = entries[page * per_page:(page + 1) * per_page]
        used_rows = max(1, math.ceil(len(chunk) / args.cols))
        height = (2 * margin + header_height + footer_height + used_rows * cell_h
                  if not args.full_last_page and page == pages - 1 else page_height)
        pdf.setPageSize((page_width, height))
        pdf.setFont('Helvetica-Bold', 9)
        pdf.drawString(margin, height - margin - 7,
                       'Euclid DR1 VIS | {} x {} pixels | {:.1f} x {:.1f} arcsec'.format(
                           args.size, args.size, args.size * 0.1, args.size * 0.1))
        pdf.setFont('Helvetica', 5.5)
        pdf.drawRightString(page_width - margin, height - margin - 6,
                            '{} panels | page {}/{}'.format(len(entries), page + 1, pages))
        for index, record in enumerate(chunk):
            col, row = index % args.cols, index // args.cols
            left = margin + col * cell_w + (cell_w - side) / 2
            top = height - margin - header_height - row * cell_h
            identifier = record.get('target_id') or record.get('lesser_id') or 'unknown'
            label = 'r{:04d} {}'.format(int(record['input_row']), identifier)
            label = label.encode('ascii', errors='replace').decode('ascii')
            font_size = min(5.0, (cell_w - 3) / max(stringWidth(label, 'Courier', 1), 1))
            pdf.setFillColorRGB(0, 0, 0)
            pdf.setFont('Courier', max(3.0, font_size))
            pdf.drawCentredString(left + side / 2, top - 4.6, label)
            image_bottom = top - 7 - side
            if record.get('image_status') in READY and record.get('fits_file'):
                image_path = outdir / record['fits_file']
                try:
                    picture = grayscale_png(image_path, args.size)
                    pdf.drawImage(ImageReader(picture), left, image_bottom, side, side, mask=None)
                    bar = side * min(20, args.size / 3) / args.size
                    pdf.setStrokeColorRGB(1, 1, 1)
                    pdf.setLineWidth(0.65)
                    pdf.line(left + 0.07 * side, image_bottom + 0.08 * side,
                             left + 0.07 * side + bar, image_bottom + 0.08 * side)
                    pdf.setFillColorRGB(1, 1, 1)
                    pdf.setFont('Helvetica', 4)
                    pdf.drawString(left + 0.07 * side, image_bottom + 0.08 * side + 2,
                                   '{:.1f}"'.format(min(20, args.size / 3) * 0.1))
                    if record['image_status'] == 'partial':
                        pdf.setFont('Helvetica-Bold', 4.5)
                        pdf.drawString(left + 2, top - 13, 'PARTIAL')
                except Exception as exc:
                    raise RuntimeError('Cannot render {}: {}'.format(image_path, exc)) from exc
            else:
                pdf.setFillColorRGB(0.94, 0.94, 0.94)
                pdf.rect(left, image_bottom, side, side, stroke=0, fill=1)
                pdf.setFillColorRGB(0.3, 0.3, 0.3)
                pdf.setFont('Helvetica', min(6, side / 11))
                pdf.drawCentredString(left + side / 2, image_bottom + side / 2,
                                       record.get('image_status', 'missing'))
            pdf.setFillColorRGB(0, 0, 0)
            pdf.setFont('Helvetica', 4.5)
            try:
                coordinate = '{:.5f} {:+.5f}'.format(float(record['ra_deg']), float(record['dec_deg']))
            except (ValueError, TypeError):
                coordinate = 'invalid coordinate'
            pdf.drawCentredString(left + side / 2, image_bottom - 5.5, coordinate)
        if not entries:
            pdf.setFont('Helvetica', 9)
            pdf.drawString(margin, height - margin - header_height - 18, 'No usable VIS images. See source_manifest.csv.')
        pdf.setFont('Helvetica', 5.2)
        pdf.drawString(margin, margin - 2,
                       'r = input data record, 1-based, header excluded | independent asinh grayscale scaling')
        pdf.showPage()
    pdf.save()
    os.replace(str(temp), str(destination))
    return destination, len(entries), pages


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', default=str(DEFAULT_INPUT_CSV),
                   help='CSV with RA_DEG, DEC_DEG (ICRS degrees); default: combined DESI target table')
    p.add_argument('--outdir', default=str(Path('outputs/vis')),
                   help='Output/cache directory; default: outputs/vis')
    p.add_argument('--size', type=int, default=100, help='Native VIS pixel width and height (default 100)')
    p.add_argument('--cols', type=int, default=8, help='PDF columns (default 8)')
    p.add_argument('--rows', type=int, default=9, help='PDF rows per full page (default 9)')
    p.add_argument('--paper', choices=['A4', 'A3'], default='A4')
    p.add_argument('--landscape', action='store_true')
    p.add_argument('--full-last-page', action='store_true', help='Keep A4/A3 height on last page')
    p.add_argument('--workers', type=int, default=3, help='Concurrent cutout requests (default 3)')
    p.add_argument('--timeout', type=float, default=90, help='Cutout network timeout, seconds')
    p.add_argument('--metadata-timeout', type=float,
                   help='Metadata request timeout in seconds (default: max(--timeout, 180))')
    p.add_argument('--retries', type=int, default=3, help='Attempts per transient request error')
    p.add_argument('--backend', choices=['irsa', 'esa'], default='irsa',
                   help='Image backend: IRSA byte-range mirror (default) or ESA cutout service')
    p.add_argument('--proxy', default='direct',
                   help='direct (default), auto (system/environment), or HTTP proxy URL')
    p.add_argument('--range-workers', type=int, default=4,
                   help='Parallel row requests per IRSA image; globally capped at 8 connections')
    p.add_argument('--limit', type=int, default=0, help='Only first N CSV records; 0 means the whole table')
    p.add_argument('--mosaics-csv', help='Use an existing official DR1 VIS mosaic metadata CSV')
    p.add_argument('--reuse-dir', action='append', default=[], help='Reuse an earlier pilot folder with summary.json; repeatable')
    p.add_argument('--refresh-metadata', action='store_true', help='Requery the default footprint cache')
    p.add_argument('--refresh-cutouts', action='store_true', help='Retry/redownload previously cached products')
    p.add_argument('--offline', action='store_true', help='No network; use cached metadata/FITS and --reuse-dir only')
    p.add_argument('--pdf-only', action='store_true', help='Rebuild PDF from source_manifest.csv without querying/downloading')
    p.add_argument('--include-missing', action='store_true', help='Include labeled placeholders for uncovered/failed records')
    p.add_argument('--keep-duplicates', action='store_true', help='Show duplicate-coordinate records again in PDF; downloads stay deduplicated')
    return p


def main(argv=None):
    global NETWORK_PROXY
    p = parser()
    args = p.parse_args(argv)
    if args.proxy not in ('direct', 'auto'):
        parsed_proxy = urllib.parse.urlsplit(args.proxy)
        if parsed_proxy.scheme not in ('http', 'https') or not parsed_proxy.hostname:
            p.error('--proxy must be direct, auto, or an HTTP(S) proxy URL')
    NETWORK_PROXY = args.proxy
    say('Network backend:', args.backend, '| proxy mode:',
        args.proxy if args.proxy in ('direct', 'auto') else urllib.parse.urlsplit(args.proxy).hostname)
    if not args.input and not args.pdf_only:
        p.error('--input is required unless --pdf-only is used')
    if not (8 <= args.size <= 2048) or min(args.cols, args.rows, args.workers, args.retries, args.range_workers) < 1 or args.limit < 0:
        p.error('Size must be 8..2048; grid/workers/retries positive; limit nonnegative')
    if (not math.isfinite(args.timeout) or args.timeout <= 0 or
            (args.metadata_timeout is not None and
             (not math.isfinite(args.metadata_timeout) or args.metadata_timeout <= 0)) or
            (args.offline and (args.refresh_metadata or args.refresh_cutouts))):
        p.error('Timeout must be positive; refresh options cannot be combined with --offline')
    outdir = Path(args.outdir).expanduser().resolve()
    args.outdir = str(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = outdir / 'source_manifest.csv'
    if args.pdf_only:
        with manifest.open(encoding='utf-8-sig', newline='') as f:
            records = list(csv.DictReader(f))
        for row in records:
            row['is_duplicate'] = str(row['is_duplicate']).lower() in ('true', '1')
        destination, panels, pages = render_pdf(records, args)
        say('PDF:', destination, '| panels:', panels, '| pages:', pages)
        return 0
    args.input = str(Path(args.input).expanduser().resolve())
    records, jobs = read_sources(args)
    try:
        footprints, metadata_hash, metadata_path = load_mosaics(args, outdir)
    except DownloadError as exc:
        say('ERROR:', str(exc))
        return 1
    imported = reuse_index(args.reuse_dir)
    say('Input:', len(records), 'records;', len(jobs), 'distinct valid positions;',
        sum(bool(r['is_duplicate']) for r in records), 'duplicates')
    results = {}
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = {pool.submit(process_position, job, args, footprints, metadata_hash, imported): job for job in jobs}
    try:
        for future in as_completed(futures):
            job = futures[future]
            try:
                results[job['input_row']] = future.result()
            except Exception as exc:
                results[job['input_row']] = dict(status='error', fits_file='', message=repr(exc))
            if len(results) % 100 == 0 or len(results) == len(jobs):
                write_csv(manifest, fill_manifest(records, results))
                say('Progress:', len(results), '/', len(jobs), dict(Counter(v['status'] for v in results.values())))
    except KeyboardInterrupt:
        for future in futures:
            future.cancel()
        write_csv(manifest, fill_manifest(records, results))
        say('Interrupted. Cached FITS/position records are safe; rerun the same command to resume.')
        return 130
    finally:
        pool.shutdown(wait=True)
    final = fill_manifest(records, results)
    write_csv(manifest, final)
    failures = [r for r in final if r['image_status'] not in READY and not r['is_duplicate']]
    write_csv(outdir / 'unavailable_sources.csv', failures)
    destination, panels, pages = render_pdf(final, args)
    summary = dict(created_at=datetime.now(timezone.utc).isoformat(), input_csv=args.input,
                   input_sha256=hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
                   input_records=len(records), unique_valid_positions=len(jobs),
                   duplicate_records=sum(bool(r['is_duplicate']) for r in records),
                   unique_image_status_counts=dict(Counter(v['status'] for v in results.values())),
                   metadata_csv=str(metadata_path), metadata_sha256=metadata_hash,
                   pdf=str(destination), pdf_panels=panels, pdf_pages=pages,
                   parameters=vars(args))
    atomic_json(outdir / 'run_summary.json', summary)
    say('PDF:', destination, '| panels:', panels, '| pages:', pages)
    say('Every input record is accounted for in', manifest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
