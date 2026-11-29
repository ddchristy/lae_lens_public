"""Subtract the resolution-convolved fixed foreground model on native pixels."""
from pathlib import Path

import settings as s

import time
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from astropy.io import fits
import science
import workflow as w


def residual_metrics(a):
    good=(np.isfinite(a['wave'])&np.isfinite(a['flux'])&np.isfinite(a['residual'])
          &np.isfinite(a['ivar'])&(a['ivar']>0)&(a['raw_mask']==0))
    for c in science.CAMERAS:
        ix=np.flatnonzero(a['camera']==c)
        if s.NATIVE_EDGE_PIXELS and len(ix):
            good[ix[:s.NATIVE_EDGE_PIXELS]]=False;good[ix[-s.NATIVE_EDGE_PIXELS:]]=False
    normalized=a['residual'][good]*np.sqrt(a['ivar'][good])
    return dict(NATIVE_VALID_FRACTION=float(good.mean()),
                NATIVE_RESIDUAL_RMS=float(np.sqrt(np.mean(normalized**2))) if len(normalized) else np.nan)


def process(entry,root,basis_wave,basis):
    out=root/'01_residuals'/entry['coadd_key']
    sig=w.stage_signature(__file__,[root/'00_inputs/input_plan.json',s.TEMPLATE],
        dict(coadd_stat=entry['coadd_stat'],redrock_sha256=entry['redrock_sha256'],chunk_spectra=s.CHUNK_SPECTRA))
    for label in ('coadd','redrock'):
        if w.stat_key(entry[label+'_path'])!=entry[label+'_stat']:
            raise ValueError('Input changed after Step00; use a new RUN_NAME')
    saved=w.completed(out,sig)
    if saved:
        return saved
    records,errors,chunks,diagnostic_rows=[],[],[],[]
    try:
        if w.stat_key(entry['coadd_path'])!=entry['coadd_stat'] or w.stat_key(entry['redrock_path'])!=entry['redrock_stat']:
            raise ValueError('Input changed after Step00; choose a new run and inventory')
        with fits.open(entry['coadd_path'],memmap=True) as co, fits.open(entry['redrock_path'],memmap=True) as rr:
            targets,sky,index,ngal=science.eligible_rows(co,rr)
            if not ngal or targets!=entry['target_rows'] or sky!=entry['sky_rows']:
                raise ValueError('Frozen parent selection changed')
            selected=[('TARGET',r) for r in targets]+[('SKY',r) for r in sky]
            if 'EXP_FIBERMAP' in co:
                ids=co['FIBERMAP'].data['TARGETID'][[r for _,r in selected]]
                exposure=co['EXP_FIBERMAP'].data
                selected_exposure=exposure[np.isin(exposure['TARGETID'],ids)]
                fits.HDUList([fits.PrimaryHDU(),fits.BinTableHDU(data=selected_exposure,name='EXP_FIBERMAP')]).writeto(
                    out/'exposure_membership.fits',overwrite=True)
            for first in range(0,len(selected),s.CHUNK_SPECTRA):
                arrays,meta=[],[]
                for source,row in selected[first:first+s.CHUNK_SPECTRA]:
                    targetid=int(co['FIBERMAP'].data['TARGETID'][row])
                    try:
                        fit=rr['REDSHIFTS'].data[index[targetid]] if source=='TARGET' else None
                        a=science.reconstruct(co,row,fit,basis_wave,basis)
                        z=float(fit['Z']) if fit is not None else np.nan
                        fiber=science.exposure_fiber(co,targetid)
                        meta.append(dict(TARGETID=targetid,ROW=row,SOURCE=source,FOREGROUND_Z=z,
                            FIBER=fiber,INPUT_ARRAYS_SHA256=a['input_arrays_sha256']))
                        diagnostic_rows.append(dict(COADD_KEY=entry['coadd_key'],SOURCE=source,TARGETID=targetid,
                            FOREGROUND_Z=z,**residual_metrics(a)))
                        arrays.append(a)
                    except Exception as exc:
                        errors.append(dict(coadd_key=entry['coadd_key'],source=source,targetid=targetid,row=row,reason=repr(exc)))
                if not arrays:
                    continue
                path=out/f'chunk-{first//s.CHUNK_SPECTRA:05d}.npz'
                data={k:np.stack([a[k] for a in arrays]) for k in ('flux','ivar','raw_mask','model','residual')}
                data.update(wave=arrays[0]['wave'],camera=arrays[0]['camera'])
                for a in arrays:
                    if not np.array_equal(a['wave'],data['wave']) or not np.array_equal(a['camera'],data['camera']):
                        raise ValueError('Chunk native grids disagree')
                for k in meta[0]:
                    data[k]=np.asarray([r[k] for r in meta],np.int64 if k in ('TARGETID','ROW','FIBER') else None)
                w.save_npz(path,**data)
                digest=w.sha(path)
                chunks.append(dict(path=str(path),sha256=digest,n_spectra=len(meta)))
                for i,r in enumerate(meta):
                    records.append(dict(**r,COADD_KEY=entry['coadd_key'],TASK_ID=entry['task_id'],ATTEMPT=entry['attempt'],
                        HEALPIX=entry['healpix'],CHUNK_PATH=str(path),CHUNK_INDEX=i,CHUNK_SHA256=digest))
        if len(records)!=entry['n_targets']+entry['n_sky']:
            errors.append(dict(coadd_key=entry['coadd_key'],reason='Incomplete parent residuals'))
        for label in ('coadd','redrock'):
            if w.stat_key(entry[label+'_path'])!=entry[label+'_stat']:
                raise ValueError('Input changed during Step01')
    except Exception as exc:
        errors.append(dict(coadd_key=entry['coadd_key'],reason=repr(exc)))
    fields=['TARGETID','ROW','SOURCE','FOREGROUND_Z','FIBER','INPUT_ARRAYS_SHA256','COADD_KEY',
            'TASK_ID','ATTEMPT','HEALPIX','CHUNK_PATH','CHUNK_INDEX','CHUNK_SHA256']
    w.write_csv(out/'parent_index.csv',records,fields)
    w.write_json(out/'chunks.json',chunks)
    w.write_json(out/'errors.json',errors)
    w.write_csv(out/'residual_diagnostics.csv',diagnostic_rows,
        ['COADD_KEY','SOURCE','TARGETID','FOREGROUND_Z','NATIVE_VALID_FRACTION','NATIVE_RESIDUAL_RMS'])
    return w.seal(out,dict(status='PASS' if not errors else 'REVIEW_REQUIRED',
        coadd_key=entry['coadd_key'],n_spectra=len(records),n_target=entry['n_targets'],n_sky=entry['n_sky'],errors=errors))


def run(mode=None,root=None):
    mode,root=w.run_root(mode,root)
    if not s.SAVE_ALL_UNMASKED_RESIDUALS:
        raise ValueError('This reproducible workflow requires all unmasked parent residuals')
    entries=w.plan(root)['entries'];bw,basis=science.load_basis()
    out=root/'01_residuals';out.mkdir(exist_ok=True)
    results=[];started=time.monotonic()
    with ThreadPoolExecutor(max_workers=s.WORKERS) as pool:
        futures={pool.submit(process,e,root,bw,basis):e for e in entries}
        for f in as_completed(futures):
            result=f.result();results.append(result)
            print(f'Step 01 {len(results)}/{len(entries)} {result["coadd_key"]} {result["status"]}, '
                  f'{sum(r["n_spectra"] for r in results)} full spectra saved, {time.monotonic()-started:.1f}s elapsed',flush=True)
            w.write_json(out/'progress.json',dict(**w.status_totals(results),completed=results))
    summary=dict(status='PASS' if all(r['status']=='PASS' for r in results) else 'REVIEW_REQUIRED',
                 **w.status_totals(results),elapsed_seconds=time.monotonic()-started)
    w.write_json(out/'summary.json',summary)

    if summary['failed']:
        raise RuntimeError('Some Step 01 tasks failed. Review the saved errors, fix the cause and rerun the same '
                           'command to resume. Failed tasks must not be counted as zero hits.')
    return summary


if __name__=='__main__':
    run()
