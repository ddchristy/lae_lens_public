"""Foreground sightline matching and spherical mosaic geometry from the paper workflow."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
RA_CENTRE_DEG = 180.
EDGE_SAMPLES = 6
MATCH_RADIUS_ARCSEC = 2.
MAX_FOREGROUND_DZ_OVER_1PLUS_Z = .01
def unit_vectors(ra, dec):
    ra,dec = np.deg2rad(ra),np.deg2rad(dec)
    return np.stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)],axis=-1)


def parse_polygon(text):
    tokens = text.replace(',',' ').split()
    if tokens.pop(0).lower() != 'polygon':
        raise ValueError('Expected STC-S Polygon')
    try:
        float(tokens[0])
    except ValueError:
        frame=tokens.pop(0)
        if frame.upper() not in ['J2000','ICRS']:
            raise ValueError('Unsupported STC-S frame: '+frame)
    coords=np.array([float(v) for v in tokens]).reshape(-1,2)
    if coords.shape!=(4,2) or not np.isfinite(coords).all():
        raise ValueError('Expected four finite mosaic vertices')
    return coords


def load_mosaics(rows):
    unique={}
    for row in rows:
        if 'BGSUB-MOSAIC-VIS_' not in row['file_name']:
            raise ValueError('Non-VIS mosaic in frozen metadata')
        mode=row['processing_mode']
        if mode not in ['WIDE','DEEP']:raise ValueError('Unexpected processing mode')
        coords=parse_polygon(row['stc_s'])
        key=mode,row['tile_index']
        if key in unique:
            if not np.allclose(coords,unique[key]['coords'],rtol=0,atol=1.e-9):
                raise ValueError('Versions of one tile disagree in geometry')
            continue
        vertices=unit_vectors(coords[:,0],coords[:,1])
        centre=unit_vectors(float(row['ra']),float(row['dec']))
        normals=np.cross(vertices,np.roll(vertices,-1,axis=0))
        normals/=np.linalg.norm(normals,axis=1)[:,None]
        radius=np.max(np.arccos(np.clip(vertices@centre,-1,1)))+1.e-7
        if not 0<radius<np.deg2rad(2):raise ValueError('Unreasonable mosaic angular radius')
        unique[key]=dict(tile=row['tile_index'],mode=mode,coords=coords,
            vertices=vertices,centre=centre,normals=normals,cos_radius=np.cos(radius))
    return list(unique.values())


def match_sources(sources, mosaics):
    centres=np.array([m['centre'] for m in mosaics])
    radii=np.array([m['cos_radius'] for m in mosaics])
    normals=np.array([m['normals'] for m in mosaics])
    result=[]
    for i,s in enumerate(sources,1):
        point=unit_vectors(float(s['RA_DEG']),float(s['DEC_DEG']))
        possible=np.flatnonzero(centres@point>=radii)
        signs=np.einsum('ijk,k->ij',normals[possible],point)
        inside=np.all(signs>=-1.e-11,axis=1)|np.all(signs<=1.e-11,axis=1)
        selected=possible[inside]
        result.append(dict(TARGETID=s['TARGETID'],RA_DEG=s['RA_DEG'],DEC_DEG=s['DEC_DEG'],
            SURVEY=s['SURVEY'],PROGRAM=s['PROGRAM'],
            IN_DR1_VIS_MOSAIC=bool(len(selected)),
            IN_WIDE=any(mosaics[j]['mode']=='WIDE' for j in selected),
            IN_DEEP=any(mosaics[j]['mode']=='DEEP' for j in selected),
            N_MATCHING_UNIQUE_TILES=len(selected),
            MATCHING_TILES='|'.join(mosaics[j]['tile'] for j in selected)))
        if i%500==0:print(f'Coverage {i}/{len(sources)}',flush=True)
    return result


def sample_edges(vertices):
    result=[]
    for first,last in zip(vertices,np.roll(vertices,-1,axis=0)):
        omega=np.arccos(np.clip(first@last,-1,1))
        t=np.linspace(0,1,EDGE_SAMPLES,endpoint=False)
        value=(np.sin((1-t)*omega)[:,None]*first+np.sin(t*omega)[:,None]*last)/np.sin(omega)
        result.extend(value)
    v=np.array(result)
    return np.rad2deg(np.arctan2(v[:,1],v[:,0]))%360,np.arcsin(np.clip(v[:,2],-1,1))


def clip_longitude(vertices,boundary,keep_greater):
    if not len(vertices):return vertices
    result=[]
    previous=vertices[-1]
    prev_inside=previous[0]>=boundary if keep_greater else previous[0]<=boundary
    for current in vertices:
        inside=current[0]>=boundary if keep_greater else current[0]<=boundary
        if inside!=prev_inside:
            fraction=(boundary-previous[0])/(current[0]-previous[0])
            result.append(previous+fraction*(current-previous))
        if inside:result.append(current)
        previous=current;prev_inside=inside
    return np.array(result)


def projected_polygons(mosaics):
    groups={'WIDE':[],'DEEP':[]};seam_crossings=0
    for m in mosaics:
        ra,latitude=sample_edges(m['vertices'])
        longitude=np.deg2rad((RA_CENTRE_DEG-ra+180)%360-180)
        longitude=np.unwrap(longitude)
        if np.ptp(longitude)>np.deg2rad(15):raise ValueError('Unexpected large polygon')
        poly=np.column_stack([longitude,latitude])
        fragments=0
        for shift in [-2*np.pi,0,2*np.pi]:
            shifted=poly+np.array([shift,0.])
            clipped=clip_longitude(shifted,-np.pi,True)
            clipped=clip_longitude(clipped,np.pi,False)
            if len(clipped)>=3:
                if np.ptp(clipped[:,0])>np.deg2rad(15):raise ValueError('RA seam was not split')
                groups[m['mode']].append(clipped);fragments+=1
        if fragments>1:seam_crossings+=1
    return groups,seam_crossings


def match_lesser(desi,lesser):
    a=unit_vectors([float(r['RA_DEG']) for r in desi],[float(r['DEC_DEG']) for r in desi])
    b=unit_vectors([float(r['RA_DEG']) for r in lesser],[float(r['DEC_DEG']) for r in lesser])
    radius=2*np.sin(np.deg2rad(MATCH_RADIUS_ARCSEC/3600)/2)
    if cKDTree(b).query_pairs(radius):
        raise ValueError('Formal LESSER internal close pairs need explicit grouping')
    nearby=cKDTree(a).query_ball_point(b,radius)
    accepted={};pairs=[]
    for i,ids in enumerate(nearby):
        good=[]
        for j in ids:
            dz=(float(desi[j]['Z_FOREGROUND'])-float(lesser[i]['Z_FOREGROUND']))/(1+float(lesser[i]['Z_FOREGROUND']))
            sep=float(np.rad2deg(2*np.arcsin(np.linalg.norm(b[i]-a[j])/2))*3600)
            valid=abs(dz)<=MAX_FOREGROUND_DZ_OVER_1PLUS_Z
            pairs.append(dict(LESSER_ID=lesser[i]['LESSER_ID'],DESI_TARGETID=desi[j]['TARGETID'],
                LESSER_RA_DEG=lesser[i]['RA_DEG'],LESSER_DEC_DEG=lesser[i]['DEC_DEG'],
                DESI_RA_DEG=desi[j]['RA_DEG'],DESI_DEC_DEG=desi[j]['DEC_DEG'],
                LESSER_Z_FOREGROUND=lesser[i]['Z_FOREGROUND'],DESI_Z_FOREGROUND=desi[j]['Z_FOREGROUND'],
                SEPARATION_ARCSEC=sep,FOREGROUND_DZ_OVER_1PLUS_Z=dz,FOREGROUND_ASSOCIATION_VALID=valid,
                MATCHED_OLD_DESI_CATALOGUE=bool(lesser[i]['MATCHED_DESI_SN_GT5_TARGETIDS'].strip()),
                LESSER_WAVE_A=lesser[i]['PEAK_WAVELENGTH_A'],DESI_WAVE_A=desi[j]['PEAK_WAVELENGTH_A'],
                DESI_MINUS_LESSER_WAVE_A=float(desi[j]['PEAK_WAVELENGTH_A'])-float(lesser[i]['PEAK_WAVELENGTH_A']),
                INTERPRETATION='Foreground sightline grouping only; does not identify the same background emission source'))
            if valid:good.append(j)
        if len(good)>1:raise ValueError('Ambiguous multiple DESI matches: '+lesser[i]['LESSER_ID'])
        if good:accepted[i]=good[0]
    # Independent, all-pairs haversine calculation checks the spatial search.
    dra=np.deg2rad([float(r['RA_DEG']) for r in desi])[None,:]
    ddec=np.deg2rad([float(r['DEC_DEG']) for r in desi])[None,:]
    lra=np.deg2rad([float(r['RA_DEG']) for r in lesser])[:,None]
    ldec=np.deg2rad([float(r['DEC_DEG']) for r in lesser])[:,None]
    hav=np.sin((ddec-ldec)/2)**2+np.cos(ddec)*np.cos(ldec)*np.sin((dra-lra)/2)**2
    separation=np.rad2deg(2*np.arcsin(np.sqrt(np.clip(hav,0,1))))*3600
    dz=np.abs(np.array([float(r['Z_FOREGROUND']) for r in desi])[None,:]-
        np.array([float(r['Z_FOREGROUND']) for r in lesser])[:,None])/(1+np.array([float(r['Z_FOREGROUND']) for r in lesser])[:,None])
    independent=set(zip(*np.where((separation<=MATCH_RADIUS_ARCSEC)&(dz<=MAX_FOREGROUND_DZ_OVER_1PLUS_Z))))
    assert independent==set(accepted.items())
    return accepted,pairs


def merge_catalogues(desi,lesser,matches):
    by_desi=defaultdict(list)
    for i,j in matches.items():by_desi[j].append(i)
    def metadata(sky_id,has_desi,has_lesser,targetids,lesser_ids):
        return dict(UNION_SKY_ID=sky_id,UNION_HAS_DESI=has_desi,UNION_HAS_LESSER=has_lesser,
            UNION_DESI_TARGETIDS='|'.join(targetids),UNION_LESSER_IDS='|'.join(lesser_ids))
    plotted=[];records=[]
    for j,row in enumerate(desi):
        meta=metadata('DESI:'+row['TARGETID'],True,bool(by_desi[j]),[row['TARGETID']],
            [lesser[i]['LESSER_ID'] for i in by_desi[j]])
        plotted.append(dict(row,**meta))
        records.append(dict(row,**meta,UNION_RECORD_ID='DESI:'+row['TARGETID'],UNION_CATALOGUE_SOURCE='DESI_PIPELINE'))
    for i,row in enumerate(lesser):
        if i in matches:
            j=matches[i]
            meta=metadata('DESI:'+desi[j]['TARGETID'],True,True,[desi[j]['TARGETID']],[row['LESSER_ID']])
        else:
            meta=metadata('LESSER:'+row['LESSER_ID'],False,True,[],[row['LESSER_ID']])
            plotted.append(dict(row,**meta))
        records.append(dict(row,**meta,UNION_RECORD_ID='LESSER:'+row['LESSER_ID'],UNION_CATALOGUE_SOURCE='LESSER_PAPER_361'))
    assert len(plotted)==len(desi)+len(lesser)-len(matches)
    assert len({r['UNION_SKY_ID'] for r in plotted})==len(plotted)
    assert len({r['UNION_RECORD_ID'] for r in records})==len(records)
    return plotted,records
