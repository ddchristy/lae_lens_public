"""Verify released file digests, scientific joins, mask subsets and native residuals offline."""
from collections import Counter
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
sys.path.insert(0, str(ROOT/'script/profiles'))
from fit import fit_one

def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def require(ok, message):
    if not ok:
        raise ValueError(message)

def check_table_one(eight, manuscript):
    """Compare the printed table, including trailing decimal places, with the full-precision catalogue."""
    contents = subprocess.check_output(
        ['pdftotext', '-layout', str(manuscript.resolve()), '-'], encoding='utf-8'
    )
    printed = {}
    for line in contents.splitlines():
        match = re.match(r'^\s*\(([a-h])\)\s+(EUCL J\S+)\s+(DESI|SDSS/BOSS)\s+(.+?)\s*$', line)
        if match:
            panel, name, instrument, numbers = match.groups()
            require(panel not in printed, f'Duplicate Table 1 panel {panel}')
            printed[panel] = [name, instrument, *numbers.split()]
    require(set(printed)=={r['panel'] for r in eight}, 'Could not identify the eight Table 1 rows in this PDF')
    formats = [('ra_deg',5), ('dec_deg',5), ('z_foreground',4), ('z_if_Lya',4),
               ('candidate_wave_A',1), ('catalogue_SN',2)]
    for r in eight:
        expected = [r['euclid_coordinate_name'], r['instrument']]
        expected.extend(f"{float(r[key]):.{digits}f}" for key, digits in formats)
        actual = printed[r['panel']]
        require(actual==expected, f"Table 1 panel {r['panel']} differs: PDF {actual}, catalogue {expected}")
    print('Table 1 matches all eight names, instruments and 48 printed measurements.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript', type=Path, help='Check Table 1 in the supplied manuscript PDF using pdftotext')
    args = parser.parse_args()
    listed = read(ROOT/'MANIFEST.csv')
    for item in listed:
        path = ROOT/item['file']
        require(path.is_file() and path.stat().st_size == int(item['bytes']), str(path))
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], str(path))

    cat = DATA/'catalogues'
    old = read(cat/'desi_lesser_3591.csv')
    sky = read(cat/'paper_sightlines_3646.csv')
    peaks = read(cat/'desi_peaks_3710.csv')
    targets = read(cat/'desi_targets_3262.csv')
    counts = Counter(p['TARGETID'] for p in peaks)
    require(len(counts)==3262 and len(peaks)==len({p['PEAK_KEY'] for p in peaks})==3710, 'DESI counts')
    require(all(p['TARGETID'].isdigit() and float(p['SEARCH_SN'])>5 for p in peaks), 'DESI identity or S/N')
    require(counts=={r['TARGETID']:int(r['MERGED_N_PEAK_RECORDS']) for r in targets}, 'TARGETID multiplicity')
    exclusive = read(cat/'desi_only_3230.csv')
    require(exclusive==[r for r in targets if r['catalog_origin']=='DESI'], 'DESI subset')
    raw_flagged = {r['TARGETID'] for r in read(DATA/'selection/companion_diagnostics.csv')
                   if r['in_peak_catalogue']=='True' and r['KEEP_LYA_BY_RULE']=='False'}
    require(raw_flagged=={r['TARGETID'] for r in targets if r['raw_alt_flag']=='True'}, 'UV flags from retained peaks')
    require(sum(r['raw_alt_flag']=='True' for r in exclusive)==1046 and
            sum(r['background_alt_flag']=='True' for r in exclusive)==833, 'Section 3.1 and map flag counts')
    parents = read(DATA/'selection/group_counts.csv')
    require(len(parents)==18 and sum(int(r['TARGET_PARENTS']) for r in parents)==3292471 and
            sum(int(r['SKY_PARENTS']) for r in parents)==935966, 'parent sample')
    require(Counter(r['CATALOG_ORIGIN'] for r in old)=={'DESI':3230,'LESSER':329,'DESI+LESSER':32}, 'LESSER union')
    require(Counter(r['CATALOG_ORIGIN'] for r in sky)=={'DESI':3227,'PUBLISHED':384,'DESI+PUBLISHED':35}, 'paper union')
    audit = read(DATA/'imaging/coverage_59.csv')
    covered = {r['PLOT_SOURCE_LABEL'] for r in sky if r['IN_DR1_VIS_MOSAIC']=='True'}
    require(covered=={r['source_label'] for r in audit}=={r['source_label'] for r in old if r['IN_EUCLID_DR1_VIS']=='True'}
            and len(covered)==59, 'footprint membership')
    valid = [r for r in audit if r['usable_VIS']=='True']
    require(len(valid)==45 and valid==read(cat/'usable_vis_45.csv'), 'VIS membership')
    require(Counter(r['vis_processing_mode'] for r in valid)=={'WIDE':40,'DEEP':5}, 'selected VIS parent modes')
    eight = read(cat/'final_eight.csv')
    require(len(eight)==8 and {r['source_label'] for r in eight} < {r['source_label'] for r in valid}, 'final sample')
    if args.manuscript:
        check_table_one(eight, args.manuscript)
    blue = read(DATA/'profiles/blue_peak_check.csv')
    fits_by_panel = read(DATA/'profiles/adopted_fits.csv')
    members = [(r['panel'], r['source_label']) for r in eight]
    require(members==[(r['panel'], r['source_label']) for r in blue]==
            [(r['panel'],r['source']) for r in fits_by_panel], 'Table 1 and Figure 2 source labels')
    require({r['panel'] for r in blue if int(r['blue_count'])>0}=={'a','c','e'} and
            {r['panel'] for r in fits_by_panel if r['profile']=='double_skew'}=={'a','c','e'} and
            {r['panel'] for r in fits_by_panel if r['profile']=='skew'}=={'b','d','f','g','h'}, 'Revised Figure 2 profiles')
    np.testing.assert_allclose([float(r['z_from_candidate_wave']) for r in eight],
                               [float(r['candidate_wave_A'])/1215.67-1 for r in eight], rtol=0, atol=1e-14)
    full = read(DATA/'masks/histogram_bins.csv')
    require([r for r in full if r['GROWN_MASK']=='True']==read(DATA/'masks/anomalous_bins.csv'), 'histogram bins')
    for r, fit_row in zip(eight, fits_by_panel):
        label=r['source_label']
        with fits.open(DATA/f'spectra/{label}.fits', checksum=True) as h:
            require(all(v.verify_checksum()==1 and v.verify_datasum()==1 for v in h),label)
            require(h[0].header['SOURCEID']==label and h[0].header['TARGETID']==(r['target_id'] or r['lesser_id']),label)
            spec=h['SPECTRUM'].data
            np.testing.assert_allclose(spec['RESIDUAL'],spec['FLUX']-spec['MODEL'],atol=1e-12,rtol=0)
        model = fit_one(label)
        require(model['model']==fit_row['profile'] and model['n_pixels']==int(fit_row['n_native_fit_pixels']),
                f'{label} fit model or pixel count')
        np.testing.assert_allclose(model['chi2'], float(fit_row['chi2']), atol=1e-8, rtol=0)
        count = 1 if model['model']=='skew' else 2
        require(int(fit_row['dof'])==model['n_pixels']-(4*count+1), f'{label} fit degrees of freedom')
        require(all(bool(value)==(count==2) for col,value in fit_row.items() if col.startswith('component2_')),
                f'{label} second-component fields')
    print(f'{len(listed)} file checksums verified. 3710 peaks, 3262 targets, 3230 DESI-only, '
          '1046 raw UV flags, 833 redshift-ordered flags in the DESI-only sample, '
          '3591 and 3646 sightlines, 59 inside, 45 usable (40 WIDE, 5 DEEP), 8 residuals and fits verified.')

if __name__ == '__main__':
    main()
