"""Apply the published old/new-group policy and select each foreground's imaging peak."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / 'data'
FIELDS = 'PEAK_KEY TARGETID SURVEY PROGRAM HEALPIX CAMERA RA_DEG DEC_DEG Z_FOREGROUND Z_LYA_ASSUMED PEAK_WAVELENGTH_A SEARCH_SN MF_LINE_FLUX MF_LINE_FLUX_ERR'.split()
IDENTITIES = ('MGII', 'CIII', 'CIV', 'HEII')

def read(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def write(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def main_dark(r):
    return (r['SURVEY'],r['PROGRAM']) == ('main','dark')

def select(rows):
    peaks = [r for r in rows if main_dark(r) or r['KEEP_LYA_BY_RULE'] == 'True']
    if len({r['PEAK_KEY'] for r in peaks}) != len(peaks):
        raise ValueError('Duplicate observation/peak identity')
    by_target = defaultdict(list)
    for r in peaks:
        by_target[r['TARGETID']].append(r)
    targets = []
    for group in by_target.values():
        # Preserve every observation, including repeat observations in another program.
        representative = max(group, key=lambda r:(main_dark(r),float(r['SEARCH_SN'])))
        alternatives = [i for i in IDENTITIES if any(
            r[i+'_POSSIBLE']=='True' and float(r['Z_IF_'+i]) > float(r['Z_FOREGROUND']) for r in group)]
        targets.append(dict(representative, MERGED_N_PEAK_RECORDS=len(group),
                            raw_alt_flag=any(r['KEEP_LYA_BY_RULE']=='False' for r in group),
                            background_alt_flag=bool(alternatives), background_alt_identities='|'.join(alternatives)))
    return peaks, targets

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--search-root', type=Path, help='Use fresh survey/program/07_contaminants outputs')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.search_root:
        paths = sorted(args.search_root.glob('*/*/07_contaminants/all_candidates_annotated.csv'))
        if not paths:
            raise FileNotFoundError('No finished survey/program catalogues')
        inputs = []
        for path in paths:
            for r in read(path):
                inputs.append(dict(r,MF_LINE_FLUX=r['LINE_FLUX'],MF_LINE_FLUX_ERR=r['LINE_FLUX_ERR']))
    else:
        inputs = read(DATA/'selection/companion_diagnostics.csv')
    peaks, targets = select(inputs)
    if args.search_root is None:
        ref = {r['TARGETID']:r for r in read(DATA/'catalogues/desi_targets_3262.csv')}
        if {r['PEAK_KEY'] for r in peaks} != {r['PEAK_KEY'] for r in read(DATA/'catalogues/desi_peaks_3710.csv')}:
            raise ValueError('Peak membership differs from the archived release')
        if set(ref) != {r['TARGETID'] for r in targets}:
            raise ValueError('Target membership differs from the archived release')
        for r in targets:
            old = ref[r['TARGETID']]
            if (any(old[k] != str(r[k]) for k in FIELDS + ['MERGED_N_PEAK_RECORDS','background_alt_flag','raw_alt_flag'])
                or set(r['background_alt_identities'].split('|')) != set(old['background_alt_identities'].replace(';','|').split('|'))):
                raise ValueError(f"Representative or background flag differs for {r['TARGETID']}")
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output/'retained_peaks.csv',peaks,FIELDS)
    write(args.output/'imaging_targets.csv',targets,FIELDS + ['MERGED_N_PEAK_RECORDS','background_alt_flag','background_alt_identities','raw_alt_flag'])
    print(f'{len(peaks)} retained peaks, {len(targets)} representative targets')

if __name__ == '__main__':
    main()
