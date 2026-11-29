"""Test the four alternative line identities and write peak-level annotations."""
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import traceback
import numpy as np
from astropy.io import fits
import settings as s
import workflow as w
import contaminants as c


def job_result(job, directory, config):
    (coadd, tid), rows = job
    path = directory / f'{coadd}-{tid}.json'
    signature = w.digest_json(dict(rows=rows, config=config))
    if path.exists():
        saved = w.read_json(path)
        if saved.get('signature') == signature and saved['status'] == 'PASS':
            return saved
    try:
        items = [dict(row=r, samples={'dr1_sn_gt5': r}, key='-'.join(map(str,c.physical_key(r)))) for r in rows]
        p, b, l, ref, checked = c.process_target((tid, items))
        result = dict(status='PASS', signature=signature, peaks=p, branches=b,
                      lines=l, reference=ref, support_hashes=checked, coadd=coadd, targetid=tid)
    except Exception as exc:
        result = dict(status='ERROR', signature=signature, coadd=coadd, targetid=tid,
                      reason=repr(exc), traceback=traceback.format_exc())
    w.write_json(path, result)
    return result


def run(mode=None, root=None):
    _, root = w.run_root(mode, root)
    out = root/'07_contaminants'
    source = root/'04_oii/desi/target_retained.csv'
    if w.read_json(source.parent/'summary.json')['source_errors']:
        raise RuntimeError('Step04 contains support/source errors; repair and resume Step04')
    config = dict(method='existing-fixed-centroid-companions', core_sha256=w.sha(s.PACKAGE/'contaminants.py'),
        rest=c.REST, components=c.COMPONENTS, sn=c.COMPANION_SN_THRESHOLD,
        sigma_v=c.SIGMA_V_KMS, coverage=c.MIN_KERNEL_COVERAGE, lesser5577=c.LESSER_5577_MASK_A)
    signature = w.stage_signature(__file__, [source], config)
    old = w.completed(out, signature)
    if old:
        return old
    jobs = defaultdict(list)
    rows = w.read_csv(source)
    for r in rows:
        if not float(r['SN']) > 5.:
            raise ValueError('Peak S/N must be strictly >5')
        jobs[r['COADD_KEY'], r['TARGETID']].append(r)
    (out/'objects').mkdir(exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=s.WORKERS) as pool:
        futures = {pool.submit(job_result, job, out/'objects', config):job[0] for job in sorted(jobs.items())}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            if result['status'] != 'PASS':
                print('CONTAMINANT ERROR:', result, flush=True)
            print(f'Companions {s.SURVEY}/{s.PROGRAM} {i}/{len(jobs)} {futures[future]} {result["status"]}', flush=True)
            w.write_json(out/'progress.json', dict(done=i, total=len(jobs), failed=sum(r['status']!='PASS' for r in results)))
    errors = [r for r in results if r['status'] != 'PASS']
    w.write_json(out/'errors.json', errors)
    if errors:
        raise RuntimeError('Incomplete companion diagnostics; completed objects retained for resume')
    peaks = sorted([p for r in results for p in r['peaks']], key=lambda p:p['PEAK_KEY'])
    branches = [b for r in results for b in r['branches']]
    lines = [l for r in results for l in r['lines']]
    references = [v for r in results for v in r['reference']]
    for name, rr, default in [('peak_diagnostics',peaks,['PEAK_KEY','TARGETID']),
                              ('identity_branches',branches,['PEAK_KEY','IDENTITY']),
                              ('companion_measurements',lines,['PEAK_KEY','IDENTITY','EXPECTED_A','SN']),
                              ('oii_reference_measurements',references,['PEAK_KEY','LINE','SN'])]:
        c.write_csv(out/(name+'.csv'), rr) if rr else w.write_csv(out/(name+'.csv'), [], default)
    diagnostics = {p['PEAK_KEY']:p for p in peaks}
    annotated = []
    # Read FIBERMAP once per coadd and retain full precision for TARGETID and coordinates.
    for coadd in sorted({r['COADD_KEY'] for r in rows}):
        part = [r for r in rows if r['COADD_KEY']==coadd]
        with fits.open(part[0]['COADD_PATH_NEW'], memmap=True) as h:
            fm = h['FIBERMAP'].data
            for r in part:
                fiber = fm[int(r['ROW'])]
                if int(fiber['TARGETID']) != int(r['TARGETID']):
                    raise ValueError('Coordinate/row identity mismatch')
                key = '-'.join(map(str,c.physical_key(r)))
                p = diagnostics[key]
                identities = p['POSSIBLE_IDENTITIES_CENTROID']
                rec = dict(r, PEAK_KEY=key, RA_DEG=float(fiber['TARGET_RA']), DEC_DEG=float(fiber['TARGET_DEC']),
                    Z_FOREGROUND=float(r['FOREGROUND_Z']), Z_LYA_ASSUMED=p['LYA_Z'],
                    PEAK_WAVELENGTH_A=float(r['WAVE']), SEARCH_SN=float(r['SN']),
                    KEEP_LYA_BY_RULE=not bool(identities),
                    POSSIBLE_CONTAMINANTS=';'.join(identities),
                    SUPPLEMENTARY_COMPONENT_IDENTITIES=';'.join(h for h in p['POSSIBLE_IDENTITIES_EXPANDED'] if h not in identities),
                    RULE_STATUS='FLAGGED_POSSIBLE_CONTAMINATION' if identities else 'RETAINED_FOR_LYA_REVIEW')
                for identity in c.IDENTITIES:
                    rec.update({identity+'_POSSIBLE':p[identity+'_POSSIBLE_CENTROID'],
                        'Z_IF_'+identity:p[identity+'_CENTROID_Z'],
                        identity+'_TRIGGER_COMPANIONS':';'.join(p[identity+'_CENTROID_TRIGGER_LINES']),
                        identity+'_MAX_COMPANION_SN':p[identity+'_CENTROID_MAX_SN']})
                bs = [b for b in branches if b['PEAK_KEY']==key and b['ANCHOR_BRANCH']=='CENTROID']
                rec['UNMEASURABLE_COMPANIONS'] = json.dumps({b['IDENTITY']:b['UNMEASURABLE_CENTROID_FAMILIES'] for b in bs},ensure_ascii=False)
                annotated.append(rec)
    fields = list(annotated[0]) if annotated else w.HIT_FIELDS+['PEAK_KEY','RA_DEG','DEC_DEG','SEARCH_SN','KEEP_LYA_BY_RULE','OII_STATUS','POSSIBLE_CONTAMINANTS']
    for name, rr in [('all_candidates_annotated',annotated),
                     ('flagged_contaminants',[r for r in annotated if not r['KEEP_LYA_BY_RULE']]),
                     ('final_candidates',[r for r in annotated if r['KEEP_LYA_BY_RULE']])]:
        w.write_csv(out/(name+'.csv'), rr, fields)
    kept = [r for r in annotated if r['KEEP_LYA_BY_RULE']]
    result = dict(status='PASS', survey=s.SURVEY, program=s.PROGRAM, input=len(rows),
        contamination_flagged=len(annotated)-len(kept), final_peaks=len(kept),
        final_targetids=len({r['TARGETID'] for r in kept}),
        oii_review_required_kept=sum(r['OII_STATUS']=='REVIEW_REQUIRED' for r in kept),
        flagged_by_identity={h:sum(p[h+'_POSSIBLE_CENTROID'] for p in peaks) for h in c.IDENTITIES},
        policy='Same centroid any-companion SN>=2.5 rule; component-only identities are annotations', config=config)
    w.write_json(out/'summary.json', result)
    return w.seal(out, result)


if __name__ == '__main__':
    run()
