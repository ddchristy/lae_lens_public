"""Apply masks, residual-noise correction and the integrated Gaussian matched filter."""
from pathlib import Path

import settings as s

import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import numpy as np
import science
import workflow as w


def save_support(ctx,a,meta,prepared,result):
    path=ctx['out']/f'candidate_support/{meta["SOURCE"].lower()}-{int(meta["TARGETID"])}.npz'
    w.save_npz(path,**a,**{k:v for k,v in prepared.items() if k!='specscale'},
        mf_sn=result['mf_sn'],coverage=result['coverage'],
        TARGETID=np.int64(meta['TARGETID']),ROW=np.int64(meta['ROW']),SOURCE=np.asarray(meta['SOURCE']),
        SPECSCALE=np.asarray(prepared['specscale']),SCIENCE_CONFIG_SHA256=np.asarray(w.digest_json(ctx['cfg'])))
    return path,w.sha(path)


def process(entry,root):
    source=root/'01_residuals'/entry['coadd_key']
    w.require_complete_jobs(root,'01_residuals',[entry])
    chunks=w.read_json(source/'chunks.json')
    contexts={};saved={}
    for variant in w.variants():
        out=root/'02_search'/variant/entry['coadd_key'];cfg=science.config(variant)
        sig=w.stage_signature(__file__,[source/'completion.json',source/'chunks.json'],cfg)
        old=w.completed(out,sig)
        if old:
            saved[variant]=old
        else:
            (out/'candidate_support').mkdir(exist_ok=True)
            contexts[variant]=dict(out=out,cfg=cfg,hits=[],peaks=[],spectra=[],errors=[])
            w.write_json(out/'science_config.json',cfg)
    if not contexts:
        return saved
    try:
        for chunk in chunks:
            arrays=w.load_npz(chunk['path'],chunk['sha256'])
            for i,meta,a in w.parents(arrays):
                pending={}
                for variant,ctx in contexts.items():
                    try:
                        cfg=ctx['cfg'];cfg_sha=w.digest_json(cfg)
                        prepared=science.prepare(a,meta['SOURCE'],float(meta['FOREGROUND_Z']),cfg)
                        result=science.search(a,prepared,cfg)
                        pending[variant]=(prepared,result)
                        base=dict(SURVEY=s.SURVEY,PROGRAM=s.PROGRAM,MASK_VARIANT=variant,COADD_KEY=entry['coadd_key'],TASK_ID=entry['task_id'],
                            ATTEMPT=entry['attempt'],HEALPIX=entry['healpix'],SOURCE=meta['SOURCE'],
                            TARGETID=int(meta['TARGETID']),ROW=int(meta['ROW']),FIBER=int(meta['FIBER']),
                            FOREGROUND_Z=float(meta['FOREGROUND_Z']),SPECSCALE=prepared['specscale'],
                            SCIENCE_CONFIG_SHA256=cfg_sha,ORIGINAL_CONFIG_SHA256=entry['original_config_hash'],
                            COADD_PATH_ORIGINAL=entry['coadd_path_original'],COADD_PATH_NEW=entry['coadd_path'],
                            REDROCK_PATH_NEW=entry['redrock_path'],UNMASKED_PATH=chunk['path'],UNMASKED_INDEX=i,
                            INPUT_ARRAYS_SHA256=meta['INPUT_ARRAYS_SHA256'])
                        submitted=result['peaks'] if result['accepted'] else []
                        support_path='';support_sha=''
                        if submitted:
                            support_path,support_sha=save_support(ctx,a,meta,prepared,result)
                        for peak in result['peaks']:
                            rec=dict(base,**peak,MASK_FRACTION_IN_KERNEL=float(1-result['coverage'][peak['PEAK_INDEX']]),
                                SUPPORT_PATH=str(support_path),SUPPORT_SHA256=support_sha,
                                HIT_ID=f'{variant}/{entry["coadd_key"]}/{meta["SOURCE"]}/{int(meta["TARGETID"])}/{peak["BLOCK_ID"]:04d}')
                            ctx['peaks'].append(rec)
                            if peak['SUBMITTED']:
                                ctx['hits'].append({k:rec[k] for k in w.HIT_FIELDS})
                        ctx['spectra'].append(dict(COADD_KEY=entry['coadd_key'],SOURCE=meta['SOURCE'],TARGETID=int(meta['TARGETID']),
                            ROW=int(meta['ROW']),FOREGROUND_Z=float(meta['FOREGROUND_Z']),SPECSCALE=prepared['specscale'],
                            N_BLOCKS=len(result['peaks']),MAXHITS_ACCEPTED=result['accepted'],N_HITS=len(submitted),
                            FULL_MASK_FRACTION=float(1-prepared['search_good'].mean()),
                            INPUT_ARRAYS_SHA256=meta['INPUT_ARRAYS_SHA256'],UNMASKED_PATH=chunk['path'],UNMASKED_INDEX=i))
                    except Exception as exc:
                        ctx['errors'].append(dict(coadd_key=entry['coadd_key'],source=meta['SOURCE'],targetid=int(meta['TARGETID']),reason=repr(exc)))
                # Keep both already-computed curves for any parent with a hit
                # in either arm. This adds diagnostic storage, not a new search.
                if any(result['accepted'] and result['peaks'] for _,result in pending.values()):
                    for variant,(prepared,result) in pending.items():
                        if not (result['accepted'] and result['peaks']):
                            save_support(contexts[variant],a,meta,prepared,result)
    except Exception as exc:
        for ctx in contexts.values():
            ctx['errors'].append(dict(coadd_key=entry['coadd_key'],reason=repr(exc)))
    for variant,ctx in contexts.items():
        baseline='NEW_DESI_MASK_NOT_AN_OLD_HIT_REPRODUCTION'
        try:
            if len(ctx['spectra'])!=entry['n_targets']+entry['n_sky']:
                raise ValueError('Incomplete parent search')
        except Exception as exc:
            ctx['errors'].append(dict(coadd_key=entry['coadd_key'],reason=repr(exc)))
        out=ctx['out']
        w.write_csv(out/'hits.csv',ctx['hits'],w.HIT_FIELDS)
        w.write_csv(out/'all_peak_blocks.csv',ctx['peaks'],w.HIT_FIELDS+['SUBMITTED'])
        fields=['COADD_KEY','SOURCE','TARGETID','ROW','FOREGROUND_Z','SPECSCALE','N_BLOCKS','MAXHITS_ACCEPTED',
                'N_HITS','FULL_MASK_FRACTION','INPUT_ARRAYS_SHA256','UNMASKED_PATH','UNMASKED_INDEX']
        w.write_csv(out/'spectrum_search_summary.csv',ctx['spectra'],fields)
        w.write_json(out/'errors.json',ctx['errors'])
        saved[variant]=w.seal(out,dict(status='PASS' if not ctx['errors'] else 'REVIEW_REQUIRED',variant=variant,
            coadd_key=entry['coadd_key'],n_parents=len(ctx['spectra']),n_hits=len(ctx['hits']),
            n_target_hits=sum(r['SOURCE']=='TARGET' for r in ctx['hits']),n_sky_hits=sum(r['SOURCE']=='SKY' for r in ctx['hits']),
            maxhits_rejected_spectra=sum(not r['MAXHITS_ACCEPTED'] for r in ctx['spectra']),
            original_baseline=baseline,errors=ctx['errors']))
    return saved


def aggregate(root,entries,variant):
    jobs=w.require_complete_jobs(root,f'02_search/{variant}',entries)
    hits=[];summaries=[]
    for entry,complete in jobs:
        directory=root/'02_search'/variant/entry['coadd_key']
        for name in ('hits.csv','spectrum_search_summary.csv'):
            if w.sha(directory/name)!=complete['output_sha256'][name]:
                raise ValueError(f'Step02 completed table checksum mismatch: {directory/name}')
        hits.extend(w.read_csv(directory/'hits.csv'))
        summaries.extend(w.read_csv(directory/'spectrum_search_summary.csv'))
    if len({r['HIT_ID'] for r in hits})!=len(hits):
        raise ValueError('Duplicate HIT_ID in selected, completed coadds')
    out=root/'02_search'/variant
    out.mkdir(parents=True,exist_ok=True)
    w.write_tables(out/'hits',hits,w.HIT_FIELDS)
    for source in ('TARGET','SKY'):
        w.write_tables(out/f'{source.lower()}_hits',[r for r in hits if r['SOURCE']==source],w.HIT_FIELDS)
    w.write_csv(out/'all_parent_search_summary.csv',summaries,list(summaries[0]) if summaries else ['COADD_KEY','TARGETID'])
    summary=dict(status='PASS',variant=variant,coadds=len(entries),parents=len(summaries),hits=len(hits),
                 branches=dict(Counter(r['SOURCE'] for r in hits)),
                 table_sha256={n:w.sha(out/n) for n in ('hits.csv','hits.fits','target_hits.csv','sky_hits.csv')})
    w.write_json(out/'summary.json',summary)
    return summary


def run(mode=None,root=None):
    mode,root=w.run_root(mode,root)
    entries=w.plan(root)['entries'];w.require_complete_jobs(root,'01_residuals',entries)
    results=[];started=time.monotonic()
    out=root/'02_search';out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=s.WORKERS) as pool:
        futures={pool.submit(process,e,root):e for e in entries}
        for f in as_completed(futures):
            result=f.result();results.extend(result.values())
            entry=futures[f]
            print(f'Step 02 {len(results)//len(w.variants())}/{len(entries)} {entry["coadd_key"]}: '
                  +', '.join(f'{v}: {r["n_hits"]} hit ({r["status"]})' for v,r in result.items()),flush=True)
            w.write_json(out/'progress.json',dict(results=results,elapsed_seconds=time.monotonic()-started))
    if any(r['status']!='PASS' for r in results):
        raise RuntimeError('Some Step 02 tasks failed. Check errors.json for each coadd. '
                           'Missing data were not counted as zero hits.')
    summaries={v:aggregate(root,entries,v) for v in w.variants()}

    print(f'Step 02 summary: {summaries}',flush=True)
    return summaries


if __name__=='__main__':
    run()
