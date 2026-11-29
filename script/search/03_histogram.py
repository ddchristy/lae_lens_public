"""Learn group-specific rest- and observed-frame anomalous wavelength bins."""
from pathlib import Path

import settings as s

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import science
import workflow as w


AUDIT_FIELDS=['REJECT_REST_HIST','REJECT_OBS_HIST','PASS_OBS_EVALUATED','PASS_HIST','HISTOGRAM_REASON']


def histogram(target,sky,cfg):
    def values(rows,name):
        return np.array([float(r[name]) for r in rows])
    rest=science.histogram_cut(values(target,'WAVE'),values(target,'FOREGROUND_Z'),
        values(sky,'WAVE'),values(sky,'FOREGROUND_Z'),'rest',cfg)
    kept_t=[r for r,cut in zip(target,rest['target_cut']) if not cut]
    kept_s=[r for r,cut in zip(sky,rest['sky_cut']) if not cut]
    observed=science.histogram_cut(values(kept_t,'WAVE'),values(kept_t,'FOREGROUND_Z'),
        values(kept_s,'WAVE'),values(kept_s,'FOREGROUND_Z'),'observed',cfg)
    result={}
    for source,rows,restcut,remaining,obscut in (
            ('target',target,rest['target_cut'],kept_t,observed['target_cut']),
            ('sky',sky,rest['sky_cut'],kept_s,observed['sky_cut'])):
        obs_by_id={r['HIT_ID']:bool(cut) for r,cut in zip(remaining,obscut)}
        audit=[]
        for r,cut in zip(rows,restcut):
            obs=obs_by_id.get(r['HIT_ID'],False)
            reason='REST_FRAME_CONCENTRATION' if cut else 'OBSERVED_FRAME_CONCENTRATION' if obs else 'PASSED_HISTOGRAM'
            audit.append(dict(r,REJECT_REST_HIST=bool(cut),REJECT_OBS_HIST=obs,
                PASS_OBS_EVALUATED=not bool(cut),PASS_HIST=not bool(cut) and not obs,HISTOGRAM_REASON=reason))
        result[source]=audit
    return result,rest,observed


def run(mode=None,root=None):
    mode,root=w.run_root(mode,root)
    entries=w.plan(root)['entries'];results={}
    for variant in w.variants():
        w.require_complete_jobs(root,f'02_search/{variant}',entries)
        src=root/'02_search'/variant;out=root/'03_histogram'/variant
        cfg=science.config(variant)['histogram']
        signature=w.stage_signature(__file__,[src/'target_hits.csv',src/'sky_hits.csv'],cfg)
        old=w.completed(out,signature)
        if old:
            results[variant]=old;continue
        target=w.read_csv(src/'target_hits.csv');sky=w.read_csv(src/'sky_hits.csv')
        if any(not np.isfinite(float(r['FOREGROUND_Z'])) or float(r['FOREGROUND_Z'])<=-1 for r in target):
            raise ValueError('TARGET histogram requires measured foreground redshift')
        data,rest,observed=histogram(target,sky,cfg)
        summary={}
        for source,audit in data.items():
            w.write_tables(out/f'{source}_audit',audit,w.HIT_FIELDS+AUDIT_FIELDS)
            passed=[r for r in audit if r['PASS_HIST']]
            w.write_tables(out/f'{source}_passed',passed,w.HIT_FIELDS+AUDIT_FIELDS)
            summary[source]=dict(input=len(audit),rest_rejected=sum(r['REJECT_REST_HIST'] for r in audit),
                observed_rejected=sum(r['REJECT_OBS_HIST'] for r in audit),passed=len(passed))
        for frame,part in (('rest',rest),('observed',observed)):
            bins=[dict(LOG10_WAVE_CENTER=float(x),COUNT=int(n),MEDIAN_BASELINE=float(b),THRESHOLD=float(t),
                       SEED_MASK=bool(seed),GROWN_MASK=bool(grown))
                for x,n,b,t,seed,grown in zip(part['base'],part['counts'],part['baseline'],part['threshold'],part['seed'],part['grown'])]
            w.write_csv(out/f'{frame}_bins.csv',bins,['LOG10_WAVE_CENTER','COUNT','MEDIAN_BASELINE','THRESHOLD','SEED_MASK','GROWN_MASK'])
        w.write_json(out/'histogram_parameters.json',cfg)
        plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
        fig,axes=plt.subplots(2,1,figsize=(10,6),constrained_layout=True)
        for ax,frame,part in zip(axes,('Foreground rest frame','Observed frame after rest cut'),(rest,observed)):
            wave=10**part['base']
            ax.step(wave,part['counts'],where='mid',color='#3468a0',label='TARGET hit counts')
            ax.plot(wave,part['baseline'],color='#477b53',lw=.8,label='Local median baseline')
            ax.plot(wave,part['threshold'],color='#c27b25',label='Median + 4 sqrt(median)')
            ax.fill_between(wave,0,part['counts'],where=part['grown'],color='#c54444',alpha=.35,label='Excluded windows')
            ax.set_xlabel(r'Vacuum wavelength ($\AA$)');ax.set_ylabel('Hits per bin');ax.set_title(frame)
            ax.legend(fontsize=8);ax.spines[['top','right']].set_visible(False)
        fig.suptitle(f'{variant}: TARGET-derived histogram masks applied to TARGET and SKY')
        for suffix in ('png','pdf'):
            fig.savefig(out/f'histogram.{suffix}',dpi=180)
        plt.close(fig)
        result=dict(status='PASS',variant=variant,summary=summary,
            note='Same frozen parameters; masks learned separately in each experimental catalog; not the full archived sample')
        w.write_json(out/'summary.json',result)
        results[variant]=w.seal(out,result)
        print(f'Step 03 {variant}: {summary}',flush=True)

    return results


if __name__=='__main__':
    run()
