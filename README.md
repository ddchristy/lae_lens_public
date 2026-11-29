# Candidate lensed Lyman-alpha emitters in DESI and Euclid

This repository accompanies the 28 November 2026 manuscript *Lenses in the Lines: Eight Strongly Lensed Lyα Emitter Candidates from Spectroscopic Searches and Euclid Imaging* by Dingfeng Huang and coauthors. It connects the DESI DR1 search to published spectroscopic candidates, Euclid imaging and the native-pixel line profiles of eight visually selected candidate systems.

| Product or operation | Count | Counting unit |
|---|---:|---|
| DESI search catalogue | 3,710 | Peaks in individual coadds, including repeat detections |
| Imaging input from DESI | 3,262 | Distinct integer TARGETIDs |
| DESI × LESSER | 3,591 | 3,230 DESI only + 32 shared + 329 LESSER only |
| Paper sky map including BELLS GALLERY and Li et al. | 3,646 | 3,262 DESI + 419 literature systems − 35 shared |
| Inside the Euclid VIS mosaic footprint | 59 | Sightlines in either union |
| Usable VIS images | 45 | 39 from the DESI input and 6 additional LESSER positions |
| Final visual sample | 8 | Six DESI spectra and two SDSS/BOSS spectra |

**Sample definitions in the manuscript.** Section 3.1 counts 3,230 DESI sightlines exclusive to DESI in the LESSER match. Of these, 1,046 have `raw_alt_flag=True` from the four UV-line tests. With the additional requirement that an alternative lies behind the foreground galaxy at the same observation, 833 have `background_alt_flag=True`. The 3,591 positions quoted in Section 3.2 include LESSER. Figure 1 actually uses all three literature catalogues, with 3,227 DESI circles and 419 literature triangles for 3,646 positions. Both unions give the same 59 sightlines within the footprint, including 14 with blank VIS data. The 45 usable cutouts use 40 WIDE and five COSMOS DEEP products. Forty-four have usable colour data.

**Table 1 and Figure 2.** All eight coordinate names, instruments and all 48 printed measurements match `final_eight.csv` at the precision of Table 1. For the two BOSS targets, the table adopts the LESSER fitted main-line redshift. The catalogue also gives the redshift computed directly from the detection wavelength. In Section 4.2, panels (a), (c) and (e) pass the blue-peak test at 75 km/s. The revised Figure 2 adopts double-skew-Gaussian fits for (a), (c) and (e) and single-skew-Gaussian fits for the other five systems. Panel (g), r3174, has a blue-side maximum of S/N 2.351 at 4508.8 Å. Its revised single-component fit gives χ² = 72.367 for 96 degrees of freedom. The 28 November draft shows the earlier double-component curve in (g). [Revised Figure 2 (PDF)](figures/selected8_vis_and_line_profiles.pdf) · [PNG](figures/selected8_vis_and_line_profiles.png)

## Contents

| Directory | Contents |
|---|---|
| `figures/` | Revised eight-system VIS and residual-spectrum figure, in PDF and PNG |
| `code/search/` | DESI FITS input, Redrock reconstruction, residual-noise scaling, blind search and line vetting |
| `code/catalogues/` | Target selection, foreground-sightline merging, footprint and external-catalogue matching, paper sky map |
| `code/imaging/` | Native cutout retrieval, tile selection, pixel validity, VIS and three colour representations |
| `code/profiles/` | Pixel-integrated single/double skew-Gaussian fits and the eight-panel spectrum figure |
| `data/catalogues/` | Peak and target tables, matching inputs, merged catalogues, VIS sample and final eight |
| `data/selection/`, `data/masks/` | Search inventory, stage counts, fixed and empirical masks, companion lines and Redrock template |
| `data/imaging/` | Footprint geometry, coverage audit, catalogue associations, parent band products and display parameters |
| `data/spectra/`, `data/profiles/` | Eight primary native spectra, the r3045 repeat observation, parent archive links, fit windows, optimizer inputs and adopted fits |
| `docs/` | Source provenance, third-party credits and template redistribution notice |

The data dictionary describes join keys, units, missing values and the selection history. The manifest lists individual files, byte sizes, record counts where applicable and SHA-256 checksums. [Data dictionary](DATA_DICTIONARY.md) · [File manifest](MANIFEST.csv) · [Data sources and credits](docs/SOURCES.md)

## Install and reproduce the released products

From the repository root, use Python 3.10 in an isolated environment on Linux or macOS. The recorded environment used CPython 3.10.20. All commands below write generated products under a caller-selected output directory.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python code/verify_release.py
python code/catalogues/select_targets.py --output outputs/selection
OPENBLAS_NUM_THREADS=1 python code/catalogues/rebuild.py --output outputs/sky --plot
python code/search/review_eight.py --output outputs/eight_companion_measurements.csv
python code/profiles/fit.py
OPENBLAS_NUM_THREADS=1 python code/profiles/check_blue_peaks.py
python code/profiles/plot_profiles.py --output outputs/profiles
```

With a local copy of the manuscript PDF and Poppler’s `pdftotext` installed, `python code/verify_release.py --manuscript /path/to/article.pdf` also compares every row of Table 1 against the catalogue at the printed precision.

The first catalogue command applies the recorded inclusion rule and chooses an imaging peak for every TARGETID. The second repeats the DESI–LESSER match, groups DESI with the published 419-system input, recomputes the WIDE/DEEP geometry and checks the results against the released tables. It writes the paper sky map in PDF, PNG and SVG. The fit command evaluates the archived parameters against the frozen native residuals and weights. To rerun the original bounded multistart optimizer, run the following command. Omit `--source` to refit all eight.

```sh
OPENBLAS_NUM_THREADS=1 python code/profiles/fit.py --source r3046 --refit --output outputs/r3046_fit.json
```

The 75 km/s check recomputes six DESI rows from the released residual spectra. The two BOSS measurements use the original LESSER narrow-filter curves. Their derived peaks are included in `data/profiles/blue_peak_check.csv`. If the original digitized curves are available, pass `--lesser-curves-dir DIRECTORY` to check all eight. The directory must contain `r3581_original_LESSER_PDF_arrays.npz` and `r3408_original_LESSER_PDF_arrays.npz`, with arrays `filtered_wave` (observed Å) and `filtered_flux` (matched-filter S/N).

## Imaging and cross-matches

The eight-source paper figure uses 100 × 100 native VIS thumbnails and an observed-frame ±40 Å profile window. Fetch the recorded Euclid MER products by small verified HTTP byte ranges and recreate the stretches. The two commands below generate the paper layout. To process another of the 45 sources, pass its `--source rNNNN` label. For offline use, supply `--raw-dir` with native FITS cutouts arranged as `rNNNN/VIS.fits`, `Y.fits`, `J.fits` and `H.fits`, and omit `--fetch`. The individual archive keys and native crop sizes are in `data/imaging/bands.csv`.

```sh
python code/imaging/compose.py --fetch --output outputs/images
python code/profiles/plot_profiles.py --vis-dir outputs/images --output outputs/paper
```

To query live mosaic metadata and assess new positions, run `python code/imaging/cutouts.py --input targets.csv --outdir outputs/vis` with ICRS columns `RA_DEG`, `DEC_DEG`. The frozen footprint table drives the offline sky map. For catalogue associations, use the upstream Q1 reference CSVs and the original 10 arcsec radius, for example with the Walmsley et al. columns. [Q1 catalogue](https://zenodo.org/records/15025832)

```sh
python code/catalogues/match_catalogue.py external/q1.csv --ra right_ascension --dec declination --id id_str --output outputs/q1.csv
```

## DESI search from survey inputs

The supplied catalogues can be analysed offline. To rerun a search, obtain paired Iron coadd and Redrock files for a survey/program under `external/healpix/SURVEY/PROGRAM/HPDIV100/HEALPIX/`. Use the archived HEALPix inventory for the paper sample. The examples show a single-parent smoke test and a whole-group run. A complete run is compute- and storage-intensive because it saves native residuals for the full parent sample. [DESI DR1 archive](https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix/)

```sh
python code/search/run_group.py --healpix-root external/healpix --survey main --program bright --healpix 4771 --output outputs/smoke
python code/search/run_group.py --healpix-root external/healpix --survey main --program bright --paper-inputs --output outputs/search
python code/catalogues/select_targets.py --search-root outputs/search --output outputs/from_search
```

The `--paper-inputs` option requires each archived file pair for the selected group and ignores extra tiles in a larger mirror. Run each complete survey/program separately before assembling a survey-wide catalogue. The subgroup histograms depend on all TARGET hits in that group. A one-HEALPix run exercises the code and produces local histogram statistics. The historical main/dark run used its archived set of 13,494 file pairs. The later analysis imported its 2,741 post-[O II] peaks and added 969 retained peaks from 17 other groups. For main/dark the four-identity flag is an annotation. For the other groups the catalogue includes peaks passing that rule. All 3,710 archived peaks have search S/N strictly greater than 5. For imaging, main/dark has priority, then the highest original S/N within the preferred group set. Section 3.3 reports visual screening from 45 to 11 and then to eight. The released records identify the 45 systems and final eight. Individual ballots and an 11-object roster were unavailable for this audit.

The search uses the fixed GALAXY v2.6 template and native resolution matrices, per-spectrum SPECSCALE, a 3700–4800 Å search band, a 150 km/s Gaussian filter and at least 80% kernel coverage. Spectra with more than five peak blocks are excluded. Rest-frame histogram rejection precedes observed-frame rejection. The [O II] test retains unmeasurable cases for review. The Mg II, C III], C IV and He II alternatives use independent companion-family centroids at S/N ≥ 2.5. Map shading additionally requires a supported alternative behind the foreground galaxy in the individual observation. A candidate label does not establish the physical line identity.

## Citation

Use the companion paper and this repository version when citing these products. Complete publisher metadata will be added at release. Third-party source acknowledgements and the Redrock template notice are provided separately. [Citation metadata](CITATION.cff) · [Credits](docs/SOURCES.md)
