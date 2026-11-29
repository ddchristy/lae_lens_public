"""Run the scientific stages for one complete survey/program or one HEALPix smoke test."""
import argparse
import importlib
import fcntl
import workflow
from pathlib import Path
import settings as s

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--healpix-root', type=Path, default=s.DR1_ROOT)
    parser.add_argument('--survey', required=True, choices=s.LRG_SELECTION)
    parser.add_argument('--program', required=True, choices=['dark','bright','backup','other'])
    parser.add_argument('--healpix', type=int, help='Use one nested HEALPix directory. Histogram statistics will be local.')
    parser.add_argument('--paper-inputs', action='store_true', help='Require the original group HEALPix roster')
    parser.add_argument('--output', type=Path, required=True, help='Base directory for run products')
    args = parser.parse_args()
    s.DR1_ROOT = args.healpix_root.expanduser().resolve()
    s.SURVEY, s.PROGRAM = args.survey, args.program
    s.PAPER_INPUTS = args.paper_inputs
    s.DATA_ROOT = s.DR1_ROOT / s.SURVEY / s.PROGRAM
    root = args.output.expanduser().resolve() / s.SURVEY / s.PROGRAM
    if args.healpix is not None:
        s.DATA_ROOT = s.DATA_ROOT / str(args.healpix // 100) / str(args.healpix)
        root = root / f'hp-{args.healpix}'
    _, root = workflow.run_root(root=root)
    with (root / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in ('00_check_inputs','01_subtract_foreground','02_matched_filter',
                      '03_histogram','04_oii_veto','07_contaminants'):
            importlib.import_module(stage).run(root=root)

if __name__ == '__main__':
    main()
