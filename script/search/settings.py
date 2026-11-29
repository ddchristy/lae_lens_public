"""File locations and frozen DESI search parameters; use run_group.py to select inputs."""
from pathlib import Path
import os

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
DR1_ROOT = Path(os.environ.get('DESI_HEALPIX', ROOT / 'external/healpix')).expanduser().resolve()
SURVEY, PROGRAM = 'main', 'dark'
DATA_ROOT = DR1_ROOT / SURVEY / PROGRAM
OUTPUT_ROOT = ROOT / 'outputs'
RUN_NAME = 'search'
TEMPLATE = ROOT / 'data/selection/rrtemplate-GALAXY-None-v2.6.fits'
MASK_BUNDLE = ROOT / 'data/masks'
ALLOWED_DESISPEC_VERSIONS = ('0.56.4', '0.56.5')
LRG_SELECTION = {'main': ('DESI_TARGET', 1), 'special': ('DESI_TARGET', 1),
                 'sv1': ('SV1_DESI_TARGET', 1), 'sv2': ('SV2_DESI_TARGET', 1),
                 'sv3': ('SV3_DESI_TARGET', 1), 'cmx': ('CMX_TARGET', (1 << 10) | (1 << 53))}
PAPER_INPUTS = False
RUN_MODE = 'full'
MASK_MODE = 'desi'
WORKERS = 2
CHUNK_SPECTRA = 64
SAVE_ALL_UNMASKED_RESIDUALS = True
WAVE_MIN_A, WAVE_MAX_A = 3700., 4800.
SN_THRESHOLD = 5.
SIGMA_V_KMS = 150.
MAX_HITS = 5
MIN_KERNEL_COVERAGE = .80
KERNEL_LENGTH, KERNEL_SIGMA_PIXELS = 15, 2.2
USE_SKYRENORM = False
NATIVE_EDGE_PIXELS = 1
HISTOGRAM = dict(dlog10lambda=.0003, median_half_width_bins=50,
                 baseline_floor=1., sigma_threshold=4., grow_bins=1,
                 sky_restframe_z_when_missing=0.)
OII_REST_A = 3728.4832403405007
COMPANIONS = dict(HBETA=4862.683, OIII5008=5008.239, HALPHA=6564.614)
OII_VETO_SN = 2.5
MAX_NATIVE_GAP_FACTOR = 1.5
