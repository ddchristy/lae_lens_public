# Lenses in the Lines

Code and data for *Lenses in the Lines: Eight Strongly Lensed Lyα Emitter Candidates from Spectroscopic Searches and Euclid Imaging*. The final sample pairs Euclid VIS imaging with spectra from DESI (six candidates) and SDSS/BOSS (two).

- [Table 1: the eight candidates](data/catalogues/final_eight.csv) lists coordinates, redshifts and candidate line measurements.
- [Figure 2: images and line profiles (PDF)](figures/selected8_vis_and_line_profiles.pdf) shows the revised single-component fit for r3174 in panel (g).
- [DESI peak catalogue](data/catalogues/desi_peaks_3710.csv) contains 3,710 detections across [3,262 distinct targets](data/catalogues/desi_targets_3262.csv). The [data dictionary](DATA_DICTIONARY.md) describes the columns, units and sample selection.

## Quick start

From the repository root, use Python 3.10 to verify the released files and reproduce the sky map (Figure 1):

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python code/verify_release.py
OPENBLAS_NUM_THREADS=1 python code/catalogues/rebuild.py --output outputs/sky --plot
```

[Citation](CITATION.cff) · [Data sources and credits](docs/SOURCES.md)
