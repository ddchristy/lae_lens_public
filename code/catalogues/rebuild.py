"""Rebuild the DESI–LESSER union and the paper map using the archived matching criteria."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict
from astropy import units as u
from astropy.coordinates import SkyCoord, search_around_sky
import geometry
from render_map import draw_map

DATA = Path(__file__).resolve().parents[2] / 'data'
RADIUS_ARCSEC = 2.
MAX_RELATIVE_DZ = .01

def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def match_sightlines(desi, published):
    def coordinates(rows, ra_key, dec_key):
        return SkyCoord([float(r[ra_key]) for r in rows], [float(r[dec_key]) for r in rows], unit="deg")

    i_pub, i_desi, angular_distance, _ = search_around_sky(
        coordinates(published, "ra_deg", "dec_deg"), coordinates(desi, "RA_DEG", "DEC_DEG"),
        RADIUS_ARCSEC * u.arcsec,
    )
    matches = {}
    matched_systems = set()
    for i, j, distance in zip(i_pub, i_desi, angular_distance.arcsec):
        system = published[i]
        target = desi[j]
        z_lens = float(system["z_lens"])
        dz = abs(float(target["Z_FOREGROUND"]) - z_lens) / (1 + z_lens)
        if dz <= MAX_RELATIVE_DZ:
            tid, sid = target["TARGETID"], system["system_id"]
            if tid in matches or sid in matched_systems:
                raise ValueError(f"Ambiguous foreground sightline for {tid}, {sid}")
            matches[tid] = system, distance, dz
            matched_systems.add(sid)
    return matches, matched_systems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cat = DATA / 'catalogues'
    desi = read(cat / 'desi_targets_3262.csv')
    lesser = read(cat / 'lesser_matching_input.csv')
    matches, pairs = geometry.match_lesser(desi, lesser)
    merged, _ = geometry.merge_catalogues(desi, lesser, matches)
    union = []
    for i, r in enumerate(merged, 1):
        origins = [name for name in ('DESI','LESSER') if r['UNION_HAS_' + name]]
        union.append(dict(source_label=f'r{i:04d}', CATALOG_ORIGIN='+'.join(origins),
                          DESI_TARGETIDS=r['UNION_DESI_TARGETIDS'], LESSER_IDS=r['UNION_LESSER_IDS'],
                          **{k:r[k] for k in ('RA_DEG','DEC_DEG','Z_FOREGROUND','Z_LYA_ASSUMED',
                                               'PEAK_WAVELENGTH_A','SEARCH_SN')}))
    archived = read(cat / 'desi_lesser_3591.csv')
    if len(union) != len(archived) or any(any(a[k] != v for k,v in r.items())
                                          for r,a in zip(union, archived)):
        raise ValueError('DESI–LESSER reconstruction differs from the reference')
    write(args.output / 'desi_lesser.csv', union)
    write(args.output / 'lesser_pairs.csv', pairs)
    by_desi = {r['DESI_TARGETIDS']:r['source_label'] for r in union if r['DESI_TARGETIDS']}
    by_lesser = {r['LESSER_IDS']:r['source_label'] for r in union if r['LESSER_IDS']}
    published = read(cat / 'published_systems_419.csv')
    matches, used = match_sightlines(desi, published)
    points = []
    for d in desi:
        tid = d['TARGETID']
        p, sep, dz = matches.get(tid, ({}, '', ''))
        points.append(dict(PLOT_SOURCE_LABEL=by_desi[tid], DESI_TARGETID=tid,
                           PUBLISHED_SYSTEM_ID=p.get('system_id', ''), RA_DEG=d['RA_DEG'], DEC_DEG=d['DEC_DEG'],
                           MATCH_SEPARATION_ARCSEC=sep, MATCH_ABS_DZ_OVER_1PLUS_Z=dz,
                           PLOT_CATEGORY='PUBLISHED' if p else ('DESI_POSSIBLE' if d['background_alt_flag']=='True' else 'DESI_NO_FLAG')))
    new_number = len(union)
    for p in published:
        if p['system_id'] in used:
            continue
        label = by_lesser.get(p['lesser_pmf'])
        if label is None:
            new_number += 1
            label = f'r{new_number:04d}'
        points.append(dict(PLOT_SOURCE_LABEL=label, DESI_TARGETID='', PUBLISHED_SYSTEM_ID=p['system_id'],
                           RA_DEG=p['ra_deg'], DEC_DEG=p['dec_deg'], MATCH_SEPARATION_ARCSEC='',
                           MATCH_ABS_DZ_OVER_1PLUS_Z='', PLOT_CATEGORY='PUBLISHED'))
    points.sort(key=lambda r:r['PLOT_SOURCE_LABEL'])
    mosaics = geometry.load_mosaics(read(DATA / 'imaging/vis_footprints.csv'))
    queries = [dict(r,TARGETID=r['PLOT_SOURCE_LABEL'],SURVEY='',PROGRAM='') for r in points]
    covered = geometry.match_sources(queries,mosaics)
    for p,c in zip(points,covered):
        for k in ('IN_DR1_VIS_MOSAIC','IN_WIDE','IN_DEEP','N_MATCHING_UNIQUE_TILES','MATCHING_TILES'):
            p[k] = c[k]
    reference = read(cat / 'paper_sightlines_3646.csv')
    if len(reference) != len(points) or any(any(str(v) != ref[k] for k,v in p.items())
                                             for p,ref in zip(points,reference)):
        raise ValueError('Paper sightlines or coverage differ from the reference')
    write(args.output / 'paper_positions.csv', points)
    if args.plot:
        polygons, _ = geometry.projected_polygons(mosaics)
        draw_map(points, polygons, args.output)
    print(f'{len(union)} DESI–LESSER positions, {len(points)} paper sightlines, '
          f'{sum(r["IN_DR1_VIS_MOSAIC"] for r in points)} inside the footprint')

if __name__ == '__main__':
    main()
