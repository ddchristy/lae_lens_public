"""Test the [O II] interpretation using native, noise-corrected companion-line measurements."""
from pathlib import Path

import settings as s

from collections import Counter
import numpy as np
import science
import workflow as w


OII_FIELDS=['OII_STATUS','OII_REASON','OII_METHOD','OII_VETO','OII_ALL_AVAILABLE',
            'OII_QUADRATURE','OII_PAPER_DIAGNOSTIC_VETO']
for name in s.COMPANIONS:
    OII_FIELDS += [f'OII_{name}_{key}' for key in ('WAVE','SN','CAMERA','STATUS','REASON','COVERAGE')]


def support(row,cfg):
    a=w.load_npz(row['SUPPORT_PATH'],row['SUPPORT_SHA256'])
    if int(a['TARGETID'])!=int(row['TARGETID']) or str(a['SOURCE'])!=row['SOURCE']:
        raise ValueError('Support identity mismatch')
    if str(a['SCIENCE_CONFIG_SHA256'])!=row['SCIENCE_CONFIG_SHA256'] or row['SCIENCE_CONFIG_SHA256']!=w.digest_json(cfg):
        raise ValueError('Support science configuration mismatch')
    if not np.isclose(float(a['SPECSCALE']),float(row['SPECSCALE']),rtol=1e-10,atol=1e-10):
        raise ValueError('Frozen SPECSCALE mismatch')
    j=int(row['PEAK_INDEX'])
    if (not np.isclose(a['wave'][j],float(row['WAVE']),rtol=0,atol=1e-8)
            or not np.isclose(a['mf_sn'][j],float(row['SN']),rtol=1e-10,atol=1e-10)):
        raise ValueError('Frozen hit peak mismatch')
    bad=(~a['native_good'])|(~a['search_good'])|(a['raw_mask']!=0)
    if np.any(a['res_ivar']<0) or np.any((a['res_ivar']>0)&bad):
        raise ValueError('Frozen residual weights/masks inconsistent')
    for c in science.CAMERAS:
        wave=a['wave'][a['camera']==c]
        if len(wave)<2 or not np.all(np.isfinite(wave)) or np.any(np.diff(wave)<=0):
            raise ValueError(f'Missing or corrupt full-wave camera: {c}')
    return a


def run(mode=None,root=None):
    mode,root=w.run_root(mode,root)
    results={}
    for variant in w.variants():
        src=root/'03_histogram'/variant
        if w.read_json(src/'completion.json')['status']!='PASS':
            raise RuntimeError('Histogram not complete')
        out=root/'04_oii'/variant;cfg=science.config(variant)
        method_cfg=science.companion_config(cfg)
        signature=w.stage_signature(__file__,[src/'target_passed.csv',src/'sky_passed.csv'],
            dict(search_config_sha256=w.digest_json(cfg),companion=method_cfg))
        old=w.completed(out,signature)
        if old:
            results[variant]=old;continue
        (out/'objects').mkdir(exist_ok=True)
        branch_summaries={};errors=[];line_rows=[]
        for source in ('target','sky'):
            rows=w.read_csv(src/f'{source}_passed.csv');audit=[]
            cached_path='';cached_arrays=None
            for i,row in enumerate(rows,1):
                try:
                    if row['SUPPORT_PATH']!=cached_path:
                        cached_arrays=support(row,cfg);cached_path=row['SUPPORT_PATH']
                    else:
                        # A second peak in the same spectrum still needs its own
                        # identity check; the large arrays/checksum were read once.
                        j=int(row['PEAK_INDEX'])
                        if not np.isclose(cached_arrays['mf_sn'][j],float(row['SN']),rtol=1e-10,atol=1e-10):
                            raise ValueError('Second frozen peak mismatch')
                    result=science.oii_test(float(row['WAVE']),cached_arrays,cfg)
                    result.update(hit_id=row['HIT_ID'],targetid=int(row['TARGETID']),
                        support_path=row['SUPPORT_PATH'],support_sha256=row['SUPPORT_SHA256'],error='')
                except Exception as exc:
                    result=dict(status='REVIEW_REQUIRED',veto=False,all_lines_available=False,
                        quadrature_diagnostic=None,paper_diagnostic_veto=None,lines={},
                        method=science.OII_METHOD,hit_id=row['HIT_ID'],targetid=int(row['TARGETID']),
                        error=repr(exc),support_path=row['SUPPORT_PATH'],support_sha256=row['SUPPORT_SHA256'])
                    errors.append(dict(hit_id=row['HIT_ID'],targetid=int(row['TARGETID']),reason=repr(exc)))
                    cached_path='';cached_arrays=None
                stem=f'{row["COADD_KEY"]}-{source}-{row["TARGETID"]}-{int(row["BLOCK_ID"]):04d}'
                object_path=out/'objects'/f'{stem}.json'
                w.write_json(object_path,result)
                reason=result['error'] or ('NATIVE_UNMEASURABLE' if result['status']=='REVIEW_REQUIRED' else '')
                rec=dict(row,OII_STATUS=result['status'],OII_REASON=reason,OII_METHOD=result['method'],
                    OII_VETO=result['veto'],OII_ALL_AVAILABLE=result['all_lines_available'],
                    OII_QUADRATURE=result['quadrature_diagnostic'],OII_PAPER_DIAGNOSTIC_VETO=result['paper_diagnostic_veto'])
                for name,rest in cfg['companions'].items():
                    line=result['lines'].get(name,{})
                    rec.update({f'OII_{name}_WAVE':float(row['WAVE'])*rest/cfg['oii_rest_A'],
                        f'OII_{name}_SN':line.get('sn'),f'OII_{name}_CAMERA':line.get('camera',''),
                        f'OII_{name}_STATUS':line.get('status','UNAVAILABLE'),
                        f'OII_{name}_REASON':line.get('reason',result['error']),f'OII_{name}_COVERAGE':line.get('coverage')})
                    for camera,arm in (line.get('arms') or {'':line}).items():
                        line_rows.append(dict(HIT_ID=row['HIT_ID'],TARGETID=row['TARGETID'],SOURCE=row['SOURCE'],LINE=name,
                            WAVE=rec[f'OII_{name}_WAVE'],CAMERA=camera,SELECTED_CAMERA=camera==line.get('camera',''),
                            STATUS=arm.get('status','UNAVAILABLE'),REASON=arm.get('reason',result['error']),
                            SN=arm.get('sn'),COVERAGE=arm.get('coverage'),DETAIL_JSON=str(object_path)))
                audit.append(rec)
                if i%100==0 or i==len(rows):
                    print(f'Step 04 {variant}/{source} {i}/{len(rows)}: {dict(Counter(r["OII_STATUS"] for r in audit))}',flush=True)
            fields=list(rows[0]) if rows else w.HIT_FIELDS+['REJECT_REST_HIST','REJECT_OBS_HIST','PASS_OBS_EVALUATED','PASS_HIST','HISTOGRAM_REASON']
            fields += OII_FIELDS
            w.write_tables(out/f'{source}_audit',audit,fields)
            for status,label in (('OII_TEST_PASSED','passed'),('REVIEW_REQUIRED','review_required'),('REJECTED_OII','rejected')):
                w.write_tables(out/f'{source}_{label}',[r for r in audit if r['OII_STATUS']==status],fields)
            w.write_tables(out/f'{source}_retained',[r for r in audit if r['OII_STATUS']!='REJECTED_OII'],fields)
            branch_summaries[source]=dict(input=len(rows),statuses=dict(Counter(r['OII_STATUS'] for r in audit)))
        w.write_csv(out/'companion_measurements.csv',line_rows,['HIT_ID','TARGETID','SOURCE','LINE','WAVE','CAMERA',
            'SELECTED_CAMERA','STATUS','REASON','SN','COVERAGE','DETAIL_JSON'])
        w.write_json(out/'errors.json',errors)
        summary=dict(status='PASS' if not errors else 'REVIEW_REQUIRED',variant=variant,summary=branch_summaries,source_errors=len(errors),
            companion_config=method_cfg,
            decision='Any available signed SN >= 2.5 veto; pass requires all three reliable',
            paper_diagnostic='quadrature >2.5 saved separately, never used to change classification')
        w.write_json(out/'summary.json',summary)
        results[variant]=w.seal(out,summary)

    return results


if __name__=='__main__':
    run()
