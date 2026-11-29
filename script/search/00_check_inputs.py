"""Check paired Iron coadd and Redrock FITS files and freeze the eligible sample."""
from pathlib import Path

import settings as s  # Defines DATA_ROOT, RUN_NAME, RUN_MODE and MASK_MODE.

import importlib.metadata
import os
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from astropy.io import fits
import science
import workflow as w


def list_input_files(data_root):
    """Walk the input tree directly, including files matched by .gitignore."""
    data_root = Path(data_root).resolve()
    if not data_root.exists():
        raise FileNotFoundError(f'DATA_ROOT does not exist: {data_root}')
    if not data_root.is_dir():
        raise NotADirectoryError(f'DATA_ROOT is not a directory: {data_root}')

    def report_error(error):
        # Report unreadable directories so the inventory cannot mistake them for empty ones.
        raise error

    paths = []
    for directory, subdirs, filenames in os.walk(data_root, onerror=report_error, followlinks=False):
        subdirs.sort()
        # Keep .part and .partial names for the exclusion report without checking file sizes.
        paths.extend((Path(directory)/name).resolve() for name in sorted(filenames))
    return sorted(paths)


def check_pair(path, rr_path):
    hp = int(path.stem.rsplit('-',1)[-1])
    out = dict(coadd_key=f'{s.SURVEY}-{s.PROGRAM}-{hp}', survey=s.SURVEY, program=s.PROGRAM,
        healpix=hp, task_id=-1, attempt=0, n_input_spectra=0, n_input_tgt=0,
        coadd_path=str(path), redrock_path=str(rr_path) if rr_path else '',
        coadd_path_original='', original_status='NO_ARCHIVE_REFERENCE', original_config_hash='',
        status='UNAVAILABLE', reason='', n_targets=0, n_sky=0)
    try:
        if rr_path is None:
            raise FileNotFoundError('MISSING_COMPLETE_REDROCK')
        co_stat, rr_stat = w.stat_key(path), w.stat_key(rr_path)
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter('always')
            with fits.open(path,memmap=True) as co, fits.open(rr_path,memmap=True) as rr:
                for hdul in (co,rr):
                    hdul.verify('exception')
                    for hdu in hdul:
                        info = hdu.fileinfo()
                        if info['datLoc'] + info['datSpan'] > Path(hdul.filename()).stat().st_size:
                            raise ValueError('TRUNCATED_FITS_DATA_EXTENT')
                    header = hdul[0].header
                    if (str(header['SURVEY']).strip(),str(header['PROGRAM']).strip(),int(header['HPXPIXEL'])) != (s.SURVEY,s.PROGRAM,hp):
                        raise ValueError('HEADER_FILENAME_SURVEY_PROGRAM_HEALPIX_MISMATCH')
                deps = {str(co[0].header.get(f'DEPVER{i:02d}','')).strip() for i in range(40)}
                if (not {'iron','2.6.0'}.issubset(deps)
                    or not set(s.ALLOWED_DESISPEC_VERSIONS).intersection(deps)
                    or str(rr[0].header.get('TEMVER00','')).strip() != '2.6'):
                    raise ValueError('UNSUPPORTED_PRODUCTION_OR_TEMPLATE_VERSION')
                out.update(n_input_spectra=len(co['FIBERMAP'].data),
                    n_input_tgt=sum(str(v).strip() == 'TGT' for v in co['FIBERMAP'].data['OBJTYPE']))
                targets, sky, _, entry_galaxies = science.eligible_rows(co,rr)
                out.update(n_targets=len(targets),n_sky=len(sky),entry_galaxies=entry_galaxies)
                if not entry_galaxies:
                    out.update(status='NO_ELIGIBLE_GALAXIES_SKY_NOT_RUN',reason='original science entrypoint has no eligible GALAXY')
                    return out
                n = len(co['FIBERMAP'].data)
                pixels = 0
                for c in science.CAMERAS:
                    wave = co[f'{c}_WAVELENGTH'].data
                    if len(wave) < 2:
                        raise ValueError('MISSING_CAMERA_WAVELENGTH')
                    pixels += len(wave)
                    for field in ('FLUX','IVAR','MASK'):
                        if co[f'{c}_{field}'].shape != (n,len(wave)):
                            raise ValueError(f'INVALID_CAMERA_ARRAY_SHAPE: {c}_{field}')
                    if co[f'{c}_RESOLUTION'].shape[0] != n or co[f'{c}_RESOLUTION'].shape[-1] != len(wave):
                        raise ValueError(f'INVALID_RESOLUTION_SHAPE: {c}')
                out.update(target_rows=targets,sky_rows=sky,native_pixels_per_spectrum=pixels,
                    uncompressed_step01_array_bytes=(len(targets)+len(sky))*pixels*48)
            if any('truncat' in str(m.message).lower() for m in messages):
                raise ValueError('FITS_TRUNCATION_WARNING')
        rr_digest = w.sha(rr_path)
        if co_stat != w.stat_key(path) or rr_stat != w.stat_key(rr_path):
            raise ValueError('INPUT_CHANGED_DURING_INVENTORY')
        out.update(status='READY', coadd_stat=co_stat,redrock_stat=rr_stat,redrock_sha256=rr_digest,
            redrock_reference_status='COMPUTED_AT_INVENTORY')
    except Exception as exc:
        out.update(status='UNAVAILABLE',reason=repr(exc))
    return out


def scan_inputs(data_root):
    """Inventory the inputs and require duplicate filenames to match the selected copy by checksum."""
    data_root = Path(data_root).resolve()
    if s.PAPER_INPUTS:
        roster = w.read_csv(s.ROOT/'data/selection/input_healpix.csv')
        pixels = [r['HEALPIX'] for r in roster if (r['SURVEY'], r['PROGRAM']) == (s.SURVEY, s.PROGRAM)]
        group_dir = s.DR1_ROOT / s.SURVEY / s.PROGRAM
        if data_root != group_dir:
            pixels = [hp for hp in pixels if data_root == group_dir / str(int(hp)//100) / hp]
        if not pixels:
            raise ValueError('No recorded input for this survey/program/HEALPix selection')
        paths = [group_dir / str(int(hp)//100) / hp / f'{prefix}-{s.SURVEY}-{s.PROGRAM}-{hp}.fits'
                 for hp in pixels for prefix in ('coadd','redrock')]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f'Required by the paper input roster: {path}')
    else:
        paths = list_input_files(data_root)
    grouped = defaultdict(list)
    unsupported = []
    for path in paths:
        match = re.fullmatch(r'(coadd|redrock)-' + re.escape(s.SURVEY) + '-' + re.escape(s.PROGRAM) + r'-(\d+)\.fits', path.name)
        if match:
            if not path.is_relative_to(data_root):
                raise ValueError(f'Input symlink leaves DATA_ROOT: {path}')
            grouped[path.name].append(path)
        elif path.name.startswith(('coadd-', 'redrock-')) and path.suffix == '.fits':
            unsupported.append(str(path))
    selected, duplicates, errors = {}, [], []
    for name, copies in sorted(grouped.items()):
        copies = sorted(set(copies))
        hp = int(Path(name).stem.rsplit('-', 1)[-1])
        canonical = data_root / str(hp // 100) / str(hp) / name
        chosen = canonical if canonical in copies else copies[0]
        selected[name] = chosen
        if len(copies) > 1:
            expected = None
            for duplicate in copies:
                if duplicate == chosen:
                    continue
                try:
                    if duplicate.stat().st_size != chosen.stat().st_size:
                        raise ValueError('Duplicate filename has different sizes')
                    expected = expected or w.sha(chosen)
                    actual = w.sha(duplicate)
                    if actual != expected:
                        raise ValueError('Duplicate filename has different contents')
                    duplicates.append(dict(path=str(duplicate), canonical_path=str(chosen),
                                           status='IDENTICAL_COPY_NOT_COUNTED_TWICE', sha256=actual))
                except Exception as exc:
                    errors.append(dict(path=str(duplicate), canonical_path=str(chosen), reason=repr(exc)))
    coadds = sorted((p for name, p in selected.items() if name.startswith('coadd-')),
                    key=lambda p: int(p.stem.rsplit('-', 1)[-1]))
    pairs = [(p, selected.get(p.name.replace('coadd-', 'redrock-', 1))) for p in coadds]
    orphans = [str(p) for name, p in selected.items() if name.startswith('redrock-')
               and name.replace('redrock-', 'coadd-', 1) not in selected]
    stats = {str(p): w.stat_key(p) for copies in grouped.values() for p in copies}
    return dict(pairs=pairs, duplicates=duplicates, errors=errors, orphan_redrock=orphans,
                unsupported=unsupported, input_stats=stats,
                partial_files=[str(p) for p in paths if p.name.endswith(('.part', '.partial'))])


def run(mode=None, root=None):
    mode, root = w.run_root(mode, root)
    out = root / '00_inputs'
    w.verify_assets()
    print(f'Step 00: scanning local inputs in {s.DATA_ROOT}', flush=True)
    scan = scan_inputs(s.DATA_ROOT)
    signature = w.stage_signature(__file__, [s.PACKAGE / 'SOURCE_MANIFEST.json'],
        dict(mode=mode, data_root=str(s.DATA_ROOT), input_stats=scan['input_stats'],
             mask_bundle_sha256=w.digest_json(science.config('desi')['line_mask']),
             survey=s.SURVEY, program=s.PROGRAM, lrg_selection=s.LRG_SELECTION[s.SURVEY]))
    saved = w.completed(out, signature)
    if saved:
        print(f'Step 00 already completed with the same input inventory: {out}', flush=True)

        return saved
    w.write_csv(out / 'duplicate_files.csv', scan['duplicates'],
                ['path', 'canonical_path', 'status', 'sha256'])
    w.write_json(out / 'input_discovery_errors.json', dict(
        duplicate_errors=scan['errors'], unsupported=scan['unsupported'],
        orphan_redrock=scan['orphan_redrock']))
    (out / 'partial_files_not_used.txt').write_text(''.join(p+'\n' for p in scan['partial_files']))
    if scan['errors'] or scan['unsupported'] or scan['orphan_redrock']:
        raise RuntimeError('Ambiguous input pairs or duplicate files. Check input_discovery_errors.json before processing spectra.')
    if not scan['pairs']:
        raise RuntimeError('No local coadd matched the expected filename pattern. Check DATA_ROOT.')
    records = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=s.WORKERS) as pool:
        futures = {pool.submit(check_pair, p, rr): p
                   for p, rr in scan['pairs']}
        for future in as_completed(futures):
            records.append(future.result())
            if len(records) % 100 == 0 or len(records) == len(futures):
                print(f'Step 00: {len(records)}/{len(futures)}, '
                      f'READY {sum(r["status"] == "READY" for r in records)}, '
                      f'{time.monotonic()-started:.1f}s', flush=True)
    records.sort(key=lambda r: r['healpix'])
    ready = [r for r in records if r['status'] == 'READY']
    table_keys = ['coadd_key', 'healpix', 'task_id', 'attempt', 'coadd_path', 'redrock_path',
                  'original_status', 'status', 'reason', 'n_targets', 'n_sky',
                  'entry_galaxies', 'redrock_reference_status', 'survey', 'program', 'n_input_spectra', 'n_input_tgt']
    w.write_csv(out / 'file_inventory.csv', [{k: r.get(k, '') for k in table_keys} for r in records], table_keys)
    plan = dict(mode=mode, data_root=str(s.DATA_ROOT), entries=ready,
        excluded=[r for r in records if r['status'] != 'READY'],
        input_stats=scan['input_stats'], duplicate_files=scan['duplicates'],
        template_sha256=w.sha(s.TEMPLATE),
        mask_bundle_sha256=w.digest_json(science.config('desi')['line_mask']),
        source_manifest_sha256=w.sha(s.PACKAGE / 'SOURCE_MANIFEST.json'),
        original_db_reference=None, skyrenorm=False,
        hash_policy='RR SHA256; coadd structure/stat and per-parent used-array SHA256; duplicate copies SHA256',
        frozen_at_unix=time.time())
    w.write_json(out / 'input_plan.json', plan)
    w.write_json(out / 'environment.json', dict(python=sys.version, executable=sys.executable,
        packages={k: importlib.metadata.version(k) for k in ('numpy', 'scipy', 'astropy', 'matplotlib', 'PyYAML')},
        thread_environment={k: os.environ.get(k, '') for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}))
    unavailable = [r for r in records if r['status'] == 'UNAVAILABLE']
    summary = dict(status='PASS' if not unavailable else 'REVIEW_REQUIRED', mode=mode,
        survey=s.SURVEY, program=s.PROGRAM,
        input_spectra=sum(r['n_input_spectra'] for r in records), input_tgt=sum(r['n_input_tgt'] for r in records),
        ready_files=len(ready), discovered_unique_coadds=len(scan['pairs']),
        inventory_statuses=dict(Counter(r['status'] for r in records)),
        targets=sum(r['n_targets'] for r in ready), sky=sum(r['n_sky'] for r in ready),
        step01_uncompressed_array_GiB=sum(r['uncompressed_step01_array_bytes'] for r in ready)/1024**3,
        identical_duplicate_files=len(scan['duplicates']), partial_files=len(scan['partial_files']),
        elapsed_seconds=time.monotonic()-started)
    w.write_json(out / 'summary.json', summary)
    if summary['status'] != 'PASS':
        print(f'Step 00 failed: {summary["inventory_statuses"]}. See file_inventory.csv for details.', flush=True)
        raise RuntimeError('Unavailable coadds must be resolved before step 01 can start.')
    print(f'Froze the inventory of {len(ready)} coadd/Redrock pairs: TARGET {summary["targets"]}, SKY {summary["sky"]}. '
          f'Estimated size of uncompressed residual arrays: {summary["step01_uncompressed_array_GiB"]:.1f} GiB', flush=True)
    result = w.seal(out, summary)

    return result


if __name__ == '__main__':
    run()
