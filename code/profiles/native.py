import hashlib
import numpy as np
from scipy.optimize import least_squares, minimize, brentq
from scipy.special import erf, ndtr, owens_t
from scipy.stats import skewnorm

LS_MAX_NFEV = 2000

LS_TOLERANCE = 1.e-7

LS_MAX_STARTS = {'skew': 20, 'double': 26, 'double_skew': 26}

SLSQP_MAX_ITER = 500

SLSQP_FTOL = 1.e-8

SLSQP_EPS = 1.e-6

SUPPORT_TOLERANCE = 1.e-6

BASELINE_REFERENCE_A = 25.

SIGMA_MAX_KMS = 600.

SINGLE_LOCATION_KMS = 750.

DOUBLE_LOCATION_KMS = 1000.

DOUBLE_SEPARATION_KMS = 1000.

ALPHA_LIMIT = 25.

DS_AMPLITUDE_MAX = 100.

DS_OMEGA_MAX_PIXELS = 20.

DS_SEPARATION_MAX_PIXELS = 30.

DS_S_LIMIT = 10.

DS_MIN_OMEGA_PIXELS = 1.e-6

DS_START_DIVERSITY_FRACTION = .4

NEAR_BEST_DELTA_CHI2 = 1.

BOUNDARY_FRACTION = .01

RANK_TOLERANCE = 1.e-6

WEAK_COMPONENT_SN = 3.

GAP_PEAK_RATIO = 3.

MODE_ROOT_TOLERANCE = 1.e-12

C_KMS = 299792.458

REGIONS = {'core': (0., 6.), 'inner_wings': (6., 12.), 'outer_wings': (12., 25.), 'sidebands': (25., 40.)}

def skew_density(x, area, xi, omega, alpha):
    t = (np.asarray(x) - xi) / omega
    return area * (2. / np.sqrt(2. * np.pi) / omega) * np.exp(-.5 * t * t) * ndtr(alpha * t)


def model(x, p, kind, step):
    if kind == 'skew': return skew_density(x, *p[:4])
    if kind == 'double':
        return skew_density(x, *p[:3], 0.) + skew_density(x, *p[3:6], 0.)
    # A1/A2 retain the original LESSER per-pixel-flux normalization.
    a1, gap, w1, s1, a2, mid, w2, s2 = p[:8]
    curves = []
    for a, xi, w, s in ((a1, mid-gap/2., w1, s1), (a2, mid+gap/2., w2, s2)):
        t = (np.asarray(x)-xi)/w
        curves.append(a/step*np.sqrt(np.pi)/2.*np.exp(-.5*t*t)*(1.+erf(s*t)))
    return curves[0] + curves[1]


def baseline_initial(data):
    x=(data['wave']-float(data['wave0']))/BASELINE_REFERENCE_A
    side=data['good']&(abs(x*BASELINE_REFERENCE_A)>=max(6.,.6*float(data['half_window_A'])))
    if side.sum()<4: side=data['good'].copy()
    # Robust initialization only; every likelihood later retains the frozen good mask.
    design=np.column_stack((np.ones(len(x)),x)); keep=side.copy()
    beta=np.array([np.median(data['residual'][keep]),0.])
    for _ in range(3):
        beta=np.linalg.lstsq(design[keep]*np.sqrt(data['weight'][keep,None]),
                             data['residual'][keep]*np.sqrt(data['weight'][keep]),rcond=None)[0]
        z=(data['residual']-design@beta)*np.sqrt(data['weight'])
        trial=side&(abs(z)<3.)
        if trial.sum()<4: break
        keep=trial
    limit=float(data['baseline_limit'])
    return np.clip(beta,-.99*limit,.99*limit)


def profile_metrics(data,prediction):
    z=(data['residual']-prediction)*np.sqrt(data['weight']);x=data['wave']-float(data['wave0'])
    result={}
    for region,(lo,hi) in REGIONS.items():
        use=data['good']&(abs(x)>=lo)&(abs(x)<hi+1.e-8)
        if lo:use&=abs(x)>lo+1.e-8
        n=int(use.sum());zz=z[use]
        result[region+'_n']=n;result[region+'_chi2']=float(zz@zz)
        result[region+'_mean_z']=float(np.mean(zz)) if n else None
        result[region+'_rms_z']=float(np.sqrt(np.mean(zz**2))) if n else None
        longest=run=0;last=0
        for j in range(len(z)):
            sign=int(np.sign(z[j])) if use[j] and abs(z[j])>1 else 0
            run=run+1 if sign and sign==last else int(bool(sign))
            longest=max(longest,run);last=sign
        result[region+'_longest_same_sign_gt1sigma']=longest
    return result


def mask_digest(data):
    h=hashlib.sha256()
    for k in ('wave','residual','weight','good'):
        h.update(k.encode());h.update(np.ascontiguousarray(data[k]).tobytes())
    return h.hexdigest()


def interval_mass(lower,upper,alpha):
    """Analytic skew-normal probability; reflect positive tails before subtracting.

    F(z)=Phi(z)-2*T(z,alpha). Owen T avoids SciPy's slow quadrature fallback.
    Clipping only removes floating roundoff, never changes data weights.
    """
    lo=np.asarray(lower,float);hi=np.asarray(upper,float)
    reflected=lo>=0
    a=np.where(reflected,-hi,lo);b=np.where(reflected,-lo,hi)
    shape=np.where(reflected,-alpha,alpha)
    if alpha==0:
        result=ndtr(b)-ndtr(a)
    else:
        result=ndtr(b)-ndtr(a)-2.*(owens_t(b,shape)-owens_t(a,shape))
    return np.clip(result,0.,1.)


def components(p,kind,step):
    if kind=='skew':return [(p[0],p[1],p[2],p[3])]
    if kind=='double':return [(p[0],p[1],p[2],0.),(p[3],p[4],p[5],0.)]
    factor=np.pi/(np.sqrt(2.)*step)
    return [(p[0]*p[2]*factor,p[5]-p[1]/2,p[2],np.sqrt(2.)*p[3]),
            (p[4]*p[6]*factor,p[5]+p[1]/2,p[6],np.sqrt(2.)*p[7])]


def pixel_parts(data,p,kind):
    lo=data['lower_edges']-float(data['wave0']);hi=data['upper_edges']-float(data['wave0'])
    parts=components(p,kind,float(data['step']))
    masses=np.asarray([interval_mass((lo-xi)/width,(hi-xi)/width,alpha) for _,xi,width,alpha in parts])
    prediction=np.asarray([v[0] for v in parts])@masses/data['dlam']
    centre=(lo+hi)/2.
    prediction+=p[-2]+p[-1]*centre/BASELINE_REFERENCE_A
    return prediction,masses


def pixel_model(data,p,kind):
    return pixel_parts(data,p,kind)[0]


def geometry(data,kind):
    conversion=float(data['wave0'])/C_KMS;scale=float(data['optimizer_scale']);step=float(data['step'])
    centre=(SINGLE_LOCATION_KMS if kind=='skew' else DOUBLE_LOCATION_KMS)*conversion
    floor=float(data['legacy_sigma_floor_A']);top=SIGMA_MAX_KMS*conversion
    gap=min(DOUBLE_SEPARATION_KMS*conversion,2*centre)
    base=float(data['baseline_limit'])/scale
    if kind=='skew':
        lo=[0.,-centre,floor,-ALPHA_LIMIT,-base,-base];hi=[np.inf,centre,top,ALPHA_LIMIT,base,base]
        names=['area','xi_A','std_A','alpha','baseline','slope']
    elif kind=='double':
        lo=[0.,-1.,floor,0.,0.,floor,-base,-base];hi=[np.inf,1.,top,np.inf,gap,top,base,base]
        names=['blue_area','midpoint_fraction','blue_sigma','red_area','separation','red_sigma','baseline','slope']
    else:
        gap=min(DS_SEPARATION_MAX_PIXELS*step,2*centre)
        lo=[0.,-1.,DS_MIN_OMEGA_PIXELS*step,-DS_S_LIMIT,0.,0.,DS_MIN_OMEGA_PIXELS*step,-DS_S_LIMIT,-base,-base]
        hi=[DS_AMPLITUDE_MAX/(scale*step),1.,DS_OMEGA_MAX_PIXELS*step,DS_S_LIMIT,
            DS_AMPLITUDE_MAX/(scale*step),gap,DS_OMEGA_MAX_PIXELS*step,DS_S_LIMIT,base,base]
        names=['A1','midpoint_fraction','omega1','s1','A2','separation','omega2','s2','baseline','slope']
    return dict(lower=np.asarray(lo),upper=np.asarray(hi),names=names,centre=centre,gap=gap,
                floor=floor,top=top,scale=scale,step=step)


def to_physical(q,kind,g):
    p=np.asarray(q,float).copy();scale=g['scale']
    if kind=='skew':
        delta=p[3]/np.sqrt(1+p[3]**2);p[2]/=np.sqrt(1-2*delta**2/np.pi);p[0]*=scale
    elif kind=='double':
        mid=(g['centre']-p[4]/2)*p[1];p[1],p[4]=mid-p[4]/2,mid+p[4]/2
        p[[0,3]]*=scale
    else:
        gap=p[5];mid=(g['centre']-gap/2)*p[1]
        p[1],p[5]=gap,mid;p[[0,4]]*=scale*g['step']
    p[-2:]*=scale
    return p


def from_physical(p,kind,g):
    q=np.asarray(p,float).copy();q[-2:]/=g['scale']
    if kind=='skew':
        delta=q[3]/np.sqrt(1+q[3]**2);q[2]*=np.sqrt(1-2*delta**2/np.pi);q[0]/=g['scale']
    elif kind=='double':
        if q[1]>q[4]:q[:6]=np.r_[q[3:6],q[:3]]
        gap=np.clip(q[4]-q[1],0,g['gap']);mid=(q[1]+q[4])/2
        q[1],q[4]=mid/max(g['centre']-gap/2,1.e-12),gap;q[[0,3]]/=g['scale']
    else:
        gap=np.clip(q[1],0,g['gap']);mid=q[5]
        q[1],q[5]=mid/max(g['centre']-gap/2,1.e-12),gap;q[[0,4]]/=g['scale']*g['step']
    return np.clip(q,np.where(np.isfinite(g['lower']),g['lower']+1.e-10,g['lower']),
                     np.where(np.isfinite(g['upper']),g['upper']-1.e-10,g['upper']))


def component_mode(xi, width, alpha):
    if abs(alpha) < 1.e-12:
        return xi
    a = abs(alpha)
    root = brentq(lambda z: z-a*np.exp(-.5*(a*z)**2)/(np.sqrt(2*np.pi)*ndtr(a*z)),
                  0., 1., xtol=MODE_ROOT_TOLERANCE)
    return xi + np.sign(alpha)*width*root


def decorate(data, result):
    result.update(data_signature=mask_digest(data), n_good=int(data['good'].sum()))
    if result['status'] != 'COMPLETED':
        return result, None
    p = np.asarray(result['parameters']); kind = result['model']
    pred, masses = pixel_parts(data, p, kind)
    chi = float(np.sum((data['residual'][data['good']]-pred[data['good']])**2*data['weight'][data['good']]))
    assert abs(chi-result['chi2']) < 1.e-6
    pieces = components(p, kind, float(data['step'])); audits = []
    for i, ((area, xi, width, alpha), mass) in enumerate(zip(pieces, masses), 1):
        mode = float(data['wave0'])+component_mode(xi, width, alpha)
        j = int(np.searchsorted(data['upper_edges'], mode, side='right'))
        inside = data['lower_edges'][0] <= mode < data['upper_edges'][-1]
        weighted = bool(inside and j < len(pred) and data['good'][j])
        cp = area*mass/data['dlam']; maximum = float(np.max(cp[data['good']]))
        peak = float(area*skewnorm.pdf(mode-float(data['wave0']), alpha, loc=xi, scale=width))
        ratio = peak/maximum if maximum > 0 else 0.
        sn = float(np.linalg.norm(cp[data['good']]*np.sqrt(data['weight'][data['good']])))
        delta = alpha/np.sqrt(1+alpha*alpha)
        audits.append(dict(component=i, area=area, xi_offset_A=xi, omega_A=width, alpha=alpha,
            std_A=width*np.sqrt(1-2*delta*delta/np.pi), mean_offset_A=xi+width*delta*np.sqrt(2/np.pi),
            coverage=float(mass[data['good']].sum()), window_fraction=float(mass.sum()),
            mode_wavelength_A=mode, mode_in_weighted_pixel=weighted, valid_model_sn=sn,
            continuous_peak_density=peak, peak_over_largest_valid_pixel=ratio,
            high_peak_in_gap=bool(not weighted and ratio > GAP_PEAK_RATIO),
            peak_reportable=bool(weighted and sn >= WEAK_COMPONENT_SN)))
    areas = np.asarray([a['area'] for a in audits]); total = float(areas.sum())
    mean = float(np.dot(areas, [a['mean_offset_A'] for a in audits])/total) if total else 0.
    variance = float(np.dot(areas, [a['std_A']**2+(a['mean_offset_A']-mean)**2 for a in audits])/total) if total else 0.
    flags = []
    if any(a['high_peak_in_gap'] for a in audits): flags.append('HIGH_COMPONENT_PEAK_IN_NATIVE_GAP')
    if any(not a['mode_in_weighted_pixel'] for a in audits): flags.append('COMPONENT_MODE_UNMEASURED')
    if any(a['valid_model_sn'] < WEAK_COMPONENT_SN for a in audits): flags.append('WEAK_COMPONENT')
    if result['scaled_jacobian_rank'] < len(p): flags.append('LOCAL_PARAMETER_RANK_DEFICIENT')
    if not result['optimizer_converged']: flags.append('BEST_POINT_NOT_CONVERGED')
    if result['near_bounds']: flags.append('PARAMETER_NEAR_BOUND')
    result.update(chi2=chi, dof=int(data['good'].sum())-len(p), integrated_line_area=total,
                  mixture_mean_offset_A=mean, mixture_std_A=np.sqrt(max(variance,0.)),
                  component_audit=audits, quality_flags=flags, baseline=float(p[-2]),
                  slope_per_25A=float(p[-1]), regional=profile_metrics(data,pred))
    return result, pred
