"""Test Mg II, C III], C IV and He II using frozen residuals and native weights."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
IDENTITIES = ('MGII','CIII','CIV','HEII')
COMPONENTS = {'LYA':(1215.67,), 'CIV':(1548.204,1550.781), 'HEII':(1640.42,),
    'CIII':(1906.683,1908.734), 'MGII':(2796.352,2803.531),
    'OII':(3727.092,3729.875), 'HBETA':(4862.683,), 'OIII':(5008.239,), 'HALPHA':(6564.614,)}
SIGMA_V_KMS = 150.
KERNEL_LENGTH, KERNEL_SIGMA_PIXELS = 15, 2.2
COMPANION_SN_THRESHOLD = 2.5
MIN_KERNEL_COVERAGE = .80
MAX_GAP_FACTOR = 1.5
APPLY_LESSER_5577_MASK = True
LESSER_5577_MASK_A = (5575.,5584.)
NATIVE_EDGE_PIXELS = 1
WORKERS = 8
PROGRESS_EVERY = 100
N_TYPICAL_PLOTS = 18
FIGURE_DPI = 160
C_KMS = 299792.458

import csv
import hashlib
import json
import time
import traceback
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone,timedelta
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ndtr

REST = {k:float(np.exp(np.mean(np.log(v)))) for k,v in COMPONENTS.items()}
CAMERAS = ('B','R','Z')


def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
    if isinstance(v,Path):return str(v)
    if isinstance(v,float) and not np.isfinite(v):return None
    return v


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for row in rows:
            r=clean(row);w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def write_json(path,data):
    Path(path).write_text(json.dumps(clean(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def physical_key(r):return (r['COADD_KEY'],r['TARGETID'],r['CAMERA'],r['PEAK_INDEX'])


def pixel_edges(wave):
    return np.r_[wave[0]-(wave[1]-wave[0])/2,(wave[:-1]+wave[1:])/2,wave[-1]+(wave[-1]-wave[-2])/2]


def kernel_at(wave,centre):
    """Use the same native-pixel kernel as the DESI companion-line calculation (sigma = 150 km/s)."""
    edge=pixel_edges(wave);sigma=centre*SIGMA_V_KMS/C_KMS
    support=KERNEL_LENGTH/2/KERNEL_SIGMA_PIXELS
    lo,hi=centre-support*sigma,centre+support*sigma
    first=max(np.searchsorted(edge,lo,side='right')-1,0)
    last=min(np.searchsorted(edge,hi,side='left'),len(wave)-1)
    ix=np.arange(first,last+1)
    kernel=(ndtr((np.minimum(edge[ix+1],hi)-centre)/sigma)-ndtr((np.maximum(edge[ix],lo)-centre)/sigma))/(ndtr(support)-ndtr(-support))
    return ix,kernel,lo,hi,edge


@lru_cache(maxsize=9)
def filter_matrix(wave_bytes):
    wave=np.frombuffer(wave_bytes,dtype=np.float64);rows=[];cols=[];values=[];full=np.zeros(len(wave),bool)
    for j,centre in enumerate(wave):
        ix,kernel,lo,hi,edge=kernel_at(wave,centre)
        rows.extend([j]*len(ix));cols.extend(ix);values.extend(kernel)
        full[j]=lo>=edge[0] and hi<=edge[-1]
    matrix=csr_matrix((values,(rows,cols)),shape=(len(wave),len(wave)))
    return matrix,matrix.multiply(matrix),full


def filtered_arms(d):
    scale=float(d['SPECSCALE'])
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid frozen SPECSCALE')
    result={}
    for c in CAMERAS:
        take=d['camera']==c;wave=np.asarray(d['wave'][take],float)
        if len(wave)<2 or np.any(np.diff(wave)<=0):raise ValueError('Invalid camera grid '+c)
        residual=d['residual'][take];ivar=d['ivar'][take];raw=d['raw_mask'][take]
        native=np.isfinite(residual)&np.isfinite(ivar)&(ivar>0)&(raw==0)&np.isfinite(d['flux'][take])
        if NATIVE_EDGE_PIXELS:native[:NATIVE_EDGE_PIXELS]=False;native[-NATIVE_EDGE_PIXELS:]=False
        lesser=np.ones(len(wave),bool)
        if APPLY_LESSER_5577_MASK:lesser=(wave<LESSER_5577_MASK_A[0])|(wave>LESSER_5577_MASK_A[1])
        good=native&lesser;weight=np.where(good,ivar/scale**2,0.)
        dlam=np.gradient(wave);f=np.where(good,residual*dlam,0.);w=weight/dlam**2
        matrix,square,full=filter_matrix(np.asarray(wave,np.float64).tobytes())
        numerator=matrix@(f*w);denominator=square@w;coverage=matrix@good.astype(float)
        measurable=full&good&(coverage>=MIN_KERNEL_COVERAGE)&(denominator>0)
        sn=np.full(len(wave),np.nan);sn[measurable]=numerator[measurable]/np.sqrt(denominator[measurable])
        result[c]=dict(wave=wave,residual=residual,weight=weight,native=native,lesser=lesser,good=good,
            sn=sn,coverage=coverage,full=full,spacing=float(np.median(np.diff(wave))),
            foreground_good=d['foreground_emission_good'][take]&d['foreground_residual_good'][take],sky_good=d['sky_good'][take])
    return result


def interpolate_sn(predicted,arms):
    available={c:a for c,a in arms.items() if a['wave'][0]<predicted<a['wave'][-1]}
    if not available:return dict(STATUS='OUT_OF_RANGE',SN=None,CAMERA='',COVERAGE=None,REASON='NO_CAMERA_COVERAGE')
    # Choose the camera with the finest sampling before checking S/N or masked pixels.
    camera=min(available,key=lambda c:available[c]['spacing']);a=available[camera];wave=a['wave']
    right=int(np.searchsorted(wave,predicted));left=right-1
    if np.isclose(wave[right],predicted,rtol=0,atol=1e-10):left=right
    elif np.isclose(wave[left],predicted,rtol=0,atol=1e-10):right=left
    ids=np.array([left,right]);reason=''
    if not a['full'][ids].all():reason='ARM_BOUNDARY'
    elif not a['native'][ids].all():reason='NATIVE_INVALID_CENTRE'
    elif not a['lesser'][ids].all():reason='LESSER_5577_MASK'
    elif np.min(a['coverage'][ids])<MIN_KERNEL_COVERAGE:reason='INSUFFICIENT_KERNEL_COVERAGE'
    elif wave[right]-wave[left]>MAX_GAP_FACTOR*a['spacing']:reason='INTERPOLATION_GAP'
    elif not np.isfinite(a['sn'][ids]).all():reason='ZERO_INFORMATION'
    sn=None if reason else float(np.interp(predicted,wave[ids],a['sn'][ids]))
    nearest=left if abs(wave[left]-predicted)<=abs(wave[right]-predicted) else right
    return dict(STATUS='UNMEASURABLE' if reason else 'MEASURED',SN=sn,CAMERA=camera,
        COVERAGE=float(np.min(a['coverage'][ids])),REASON=reason,
        LEFT_WAVE=float(wave[left]),RIGHT_WAVE=float(wave[right]),
        LEFT_SN=float(a['sn'][left]),RIGHT_SN=float(a['sn'][right]),
        FOREGROUND_MASK_RISK=not bool(a['foreground_good'][nearest]),OBSERVED_MASK_RISK=not bool(a['sky_good'][nearest]))


def branches(identity):
    result=[('CENTROID',REST[identity])]
    if len(COMPONENTS[identity])==2:result += [('BLUE_COMPONENT',COMPONENTS[identity][0]),('RED_COMPONENT',COMPONENTS[identity][1])]
    return result


def diagnose_peak(item,arms):
    r=item['row'];wave=float(r['WAVE']);branch_rows=[];line_rows=[]
    for identity in IDENTITIES:
        for branch,rest_identity in branches(identity):
            z=wave/rest_identity-1;groups=[]
            for line,rest_centre in REST.items():
                centre=wave*rest_centre/rest_identity
                measurement=interpolate_sn(centre,arms)
                same=line==identity;measurements=[('CENTROID',rest_centre,measurement)]
                if len(COMPONENTS[line])==2:
                    measurements += [(name,rest,interpolate_sn(wave*rest/rest_identity,arms))
                                     for name,rest in zip(('BLUE_COMPONENT','RED_COMPONENT'),COMPONENTS[line])]
                for location,rest,m in measurements:
                    line_rows.append(dict(PEAK_KEY=item['key'],TARGETID=r['TARGETID'],IDENTITY=identity,ANCHOR_BRANCH=branch,
                        IDENTITY_REST_A=rest_identity,HYPOTHESIS_Z=z,LINE_GROUP=line,LINE_LOCATION=location,
                        REST_A=rest,EXPECTED_A=wave*rest/rest_identity,IS_PRIMARY_FAMILY=same,
                        TRIGGER_GE2P5=(m['SN'] is not None and m['SN']>=COMPANION_SN_THRESHOLD),**m))
                central_trigger=measurement['SN'] is not None and measurement['SN']>=COMPANION_SN_THRESHOLD
                positive=[m['SN'] for _,_,m in measurements if m['SN'] is not None]
                component_trigger=bool(positive and max(positive)>=COMPANION_SN_THRESHOLD)
                if not same:groups.append(dict(name=line,central=measurement,central_trigger=central_trigger,
                                                component_trigger=component_trigger,max_sn=max(positive) if positive else None))
            central=[g['name'] for g in groups if g['central_trigger']]
            expanded=[g['name'] for g in groups if g['component_trigger']]
            measured=[g for g in groups if g['central']['STATUS']=='MEASURED']
            missing=[g['name'] for g in groups if g['central']['STATUS']=='UNMEASURABLE']
            snvalues=[g['central']['SN'] for g in measured]
            branch_rows.append(dict(PEAK_KEY=item['key'],TARGETID=r['TARGETID'],IDENTITY=identity,ANCHOR_BRANCH=branch,
                IDENTITY_REST_A=rest_identity,HYPOTHESIS_Z=z,FOREGROUND_Z=float(r['FOREGROUND_Z']),
                SOURCE_BEHIND_FOREGROUND=z>float(r['FOREGROUND_Z']),
                POSSIBLE_CENTROID_COMPANION=bool(central),POSSIBLE_ANY_COMPONENT_COMPANION=bool(expanded),
                N_CENTROID_TRIGGER_FAMILIES=len(central),CENTROID_TRIGGER_FAMILIES=central,
                N_COMPONENT_TRIGGER_FAMILIES=len(expanded),COMPONENT_TRIGGER_FAMILIES=expanded,
                MAX_CENTROID_COMPANION_SN=max(snvalues) if snvalues else None,
                N_MEASURED_CENTROID_COMPANIONS=len(measured),UNMEASURABLE_CENTROID_FAMILIES=missing,
                STATUS='POSSIBLE_ALTERNATIVE' if central else 'NO_COMPANION_GE2P5' if measured and not missing else 'INCOMPLETE_NO_TRIGGER'))
    summary=dict(PEAK_KEY=item['key'],TARGETID=r['TARGETID'],COADD_KEY=r['COADD_KEY'],CAMERA=r['CAMERA'],PEAK_INDEX=r['PEAK_INDEX'],
        WAVE_A=wave,ORIGINAL_SEARCH_SN=float(r['SN']),FOREGROUND_Z=float(r['FOREGROUND_Z']),LYA_Z=wave/REST['LYA']-1,
        IN_LEGACY_SN_GE5='legacy_sn_ge5' in item['samples'],IN_CURRENT_SN_GT6='current_sn_gt6' in item['samples'],
        HIT_ID_LEGACY=item['samples'].get('legacy_sn_ge5',{}).get('HIT_ID',''),HIT_ID_CURRENT=item['samples'].get('current_sn_gt6',{}).get('HIT_ID',''),
        COADD_PATH=r['COADD_PATH_NEW'],SUPPORT_PATH=r['SUPPORT_PATH'])
    for identity in IDENTITIES:
        sub=[b for b in branch_rows if b['IDENTITY']==identity];centre=next(b for b in sub if b['ANCHOR_BRANCH']=='CENTROID')
        summary.update({identity+'_CENTROID_Z':centre['HYPOTHESIS_Z'],identity+'_POSSIBLE_CENTROID':centre['POSSIBLE_CENTROID_COMPANION'],
            identity+'_CENTROID_TRIGGER_LINES':centre['CENTROID_TRIGGER_FAMILIES'],identity+'_CENTROID_MAX_SN':centre['MAX_CENTROID_COMPANION_SN'],
            identity+'_POSSIBLE_ANY_BRANCH':any(b['POSSIBLE_ANY_COMPONENT_COMPANION'] for b in sub)})
    flagged=[h for h in IDENTITIES if summary[h+'_POSSIBLE_CENTROID']]
    expanded=[h for h in IDENTITIES if summary[h+'_POSSIBLE_ANY_BRANCH']]
    summary.update(POSSIBLE_IDENTITIES_CENTROID=flagged,N_POSSIBLE_IDENTITIES_CENTROID=len(flagged),
        POSSIBLE_IDENTITIES_EXPANDED=expanded,N_POSSIBLE_IDENTITIES_EXPANDED=len(expanded),
        STATUS='POSSIBLE_ALTERNATIVE' if flagged else 'NO_CENTROID_COMPANION_GE2P5')
    return summary,branch_rows,line_rows


def process_target(job):
    tid,items=job;row=items[0]['row'];checked={};arrays={}
    for item in items:
        for source in item['samples'].values():
            path=source['SUPPORT_PATH']
            if path in arrays:continue
            digest=sha(path)
            if digest!=source['SUPPORT_SHA256']:raise ValueError('Frozen support SHA256: '+path)
            with np.load(path,allow_pickle=False) as a:arrays[path]={k:a[k].copy() for k in a.files}
            checked[path]=digest
    d=arrays[row['SUPPORT_PATH']]
    if int(d['TARGETID'])!=int(tid):raise ValueError('Support TARGETID mismatch')
    for a in arrays.values():
        for field in ('wave','camera','flux','residual','ivar','raw_mask'):
            equal=np.array_equal(a[field],d[field]) if field=='camera' else np.array_equal(a[field],d[field],equal_nan=True)
            if not equal:raise ValueError('Different native arrays across samples: '+field)
        if float(a['SPECSCALE'])!=float(d['SPECSCALE']):raise ValueError('Different frozen SPECSCALE')
    if not np.allclose(d['residual'],d['flux']-d['model'],rtol=0,atol=1e-12,equal_nan=True):raise ValueError('Residual identity')
    arms=filtered_arms(d);peak_rows=[];branch_rows=[];line_rows=[];reference=[]
    for item in items:
        r=item['row'];i=int(r['PEAK_INDEX'])
        if float(d['wave'][i])!=float(r['WAVE']):raise ValueError('Peak pixel identity')
        p,b,l=diagnose_peak(item,arms);peak_rows.append(p);branch_rows+=b;line_rows+=l
        for name in ('HBETA','OIII','HALPHA'):
            m=interpolate_sn(float(r['WAVE'])*REST[name]/REST['OII'],arms)
            ref=r.get('TEST_'+('OIII5008' if name=='OIII' else name)+'_SN','')
            reference.append(dict(PEAK_KEY=item['key'],LINE=name,EXPECTED_A=float(r['WAVE'])*REST[name]/REST['OII'],
                FROZEN_REFERENCE_SN=float(ref) if ref else None,**m))
    return peak_rows,branch_rows,line_rows,reference,checked
