"""Local paths, immutable input plans, typed tables, and resume checks."""
from pathlib import Path
import csv
import hashlib
import json
import os

import numpy as np
from astropy.table import Table

import settings as s
import science

HIT_FIELDS = ['HIT_ID','SURVEY','PROGRAM','MASK_VARIANT','COADD_KEY','TASK_ID','ATTEMPT','HEALPIX','SOURCE',
    'TARGETID','ROW','FIBER','FOREGROUND_Z','CAMERA','WAVE','SN','LINE_FLUX','LINE_FLUX_ERR',
    'BLOCK_ID','N_BLOCKS_IN_SPECTRUM','FIRST','STOP','PEAK_INDEX','SPECSCALE',
    'MASK_FRACTION_IN_KERNEL','SCIENCE_CONFIG_SHA256','ORIGINAL_CONFIG_SHA256','COADD_PATH_ORIGINAL',
    'COADD_PATH_NEW','REDROCK_PATH_NEW','UNMASKED_PATH','UNMASKED_INDEX',
    'SUPPORT_PATH','SUPPORT_SHA256','INPUT_ARRAYS_SHA256']
INT_FIELDS = {'TASK_ID','ATTEMPT','HEALPIX','TARGETID','ROW','FIBER','BLOCK_ID',
    'N_BLOCKS_IN_SPECTRUM','FIRST','STOP','PEAK_INDEX','UNMASKED_INDEX'}
FLOAT_FIELDS = {'FOREGROUND_Z','WAVE','SN','LINE_FLUX','LINE_FLUX_ERR','SPECSCALE',
                'MASK_FRACTION_IN_KERNEL'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def digest_json(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(',',':')).encode()).hexdigest()


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='raise')
        writer.writeheader(); writer.writerows(rows)


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_tables(stem, rows, fields):
    """Never infer a large identity column via a float array."""
    write_csv(str(stem)+'.csv', rows, fields)
    table = Table()
    for key in fields:
        values = [r.get(key, '') for r in rows]
        if key in INT_FIELDS:
            table[key] = np.asarray([int(v) for v in values], np.int64)
        elif key in FLOAT_FIELDS or key.endswith(('_SN','_WAVE','_COVERAGE','_QUADRATURE')):
            table[key] = np.asarray([float(v) if v not in ('',None) else np.nan for v in values], float)
        elif key.startswith(('REJECT_','PASS_')) or key in ('OII_VETO','OII_ALL_AVAILABLE'):
            table[key] = np.asarray([v if isinstance(v,(bool,np.bool_)) else str(v).lower() in ('true','1') for v in values], bool)
        else:
            table[key] = np.asarray([str(v) for v in values], dtype='U'+str(max([1]+[len(str(v)) for v in values])))
    table.write(str(stem)+'.fits', overwrite=True)


def save_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name+'.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def load_npz(path, expected_sha=None):
    if expected_sha and sha(path) != expected_sha:
        raise ValueError(f'NPZ checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}


def stat_key(path):
    v = Path(path).stat()
    return [v.st_ino, v.st_size, v.st_mtime_ns]


def variants():
    if s.MASK_MODE != 'desi':
        raise ValueError('This version requires MASK_MODE=desi')
    return ('desi',)


def run_root(mode=None, root=None):
    mode = mode or s.RUN_MODE
    if mode not in ('validation','full'):
        raise ValueError('RUN_MODE must be validation or full')
    root = Path(root) if root is not None else s.OUTPUT_ROOT / s.RUN_NAME / mode
    # Do not let an accidental path edit write into downloaded inputs or baselines.
    forbidden = [s.DR1_ROOT, s.ROOT / 'data', s.ROOT / 'script']
    for path in forbidden:
        if root.resolve() == path.resolve() or path.resolve() in root.resolve().parents:
            raise ValueError(f'Output root overlaps read-only data: {path}')
    root.mkdir(parents=True, exist_ok=True)
    return mode, root


def begin(directory, signature):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'run_signature.json'
    if path.exists():
        previous = read_json(path)
        # Source hashes document provenance. Check inputs and settings before resuming.
        for key in ('input_sha256', 'config'):
            if previous.get(key) != clean(signature.get(key)):
                raise RuntimeError(f'Inputs or analysis settings have changed for {directory}. Set a new RUN_NAME.')
    else:
        write_json(path, signature)


def completed(directory, signature):
    begin(directory, signature)
    path = directory/'completion.json'
    if not path.exists():
        write_json(directory/'run_signature.json', signature)
        return None
    old = read_json(path)
    if old['status'] != 'PASS':
        # Record the current source hashes when retrying a failed job.
        write_json(directory/'run_signature.json', signature)
        return None
    for name, digest in old['output_sha256'].items():
        if sha(directory/name) != digest:
            raise ValueError(f'Completed output checksum mismatch: {directory/name}')
    return old


def seal(directory, value):
    value = dict(value)
    value['output_sha256'] = {str(p.relative_to(directory)): sha(p)
        for p in sorted(directory.rglob('*')) if p.is_file()
        and 'visuals' not in p.relative_to(directory).parts
        and p.name not in ('completion.json',) and not p.name.endswith('.partial')}
    write_json(directory/'completion.json', value)
    return value


def stage_signature(script, inputs, config=None):
    return dict(script_sha256=sha(script), science_sha256=sha(s.PACKAGE/'science.py'),
        workflow_sha256=sha(__file__), input_sha256={str(p):sha(p) for p in inputs}, config=config)


def plan(root):
    path = root/'00_inputs/input_plan.json'
    value = read_json(path)
    if value['template_sha256'] != sha(s.TEMPLATE):
        raise ValueError('Frozen template changed since Step00')
    if value['mask_bundle_sha256'] != digest_json(science.config('desi')['line_mask']):
        raise ValueError('Frozen mask bundle changed since Step00')
    return value


def parents(a):
    """One row of a lossless Step01 chunk, including full overlapping arms."""
    for i in range(len(a['TARGETID'])):
        meta = {k: a[k][i].item() for k in ('TARGETID','ROW','SOURCE','FOREGROUND_Z','FIBER','INPUT_ARRAYS_SHA256')}
        arrays = {k: a[k][i] for k in ('flux','ivar','raw_mask','model','residual')}
        arrays.update(wave=a['wave'], camera=a['camera'])
        yield i, meta, arrays


def verify_assets():
    manifest = read_json(s.PACKAGE/'SOURCE_MANIFEST.json')
    for row in manifest['files']:
        if sha(s.ROOT/row['path']) != row['sha256']:
            raise ValueError(f'Package input asset changed: {row["path"]}')
    return manifest


def status_totals(results):
    return dict(planned=len(results), passed=sum(r['status']=='PASS' for r in results),
                failed=sum(r['status']!='PASS' for r in results))


def require_complete_jobs(root, stage, entries):
    jobs = []
    for e in entries:
        path = root/stage/e['coadd_key']/'completion.json'
        if not path.is_file() or read_json(path)['status'] != 'PASS':
            raise RuntimeError(f'{stage} is incomplete for {e["coadd_key"]}. Check the errors and progress logs for this stage.')
        jobs.append((e, read_json(path)))
    return jobs
