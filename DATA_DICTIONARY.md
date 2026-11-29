# Data dictionary

CSV files are UTF-8 with a header. A blank cell denotes an unavailable or inapplicable value. Keep DESI TARGETIDs as decimal strings or signed 64-bit integers from the first read. They exceed the exact-integer range of a double. A LESSER spectroscopic identifier is a plate–MJD–fiber string. Boolean columns use `True` and `False`. Coordinates use ICRS decimal degrees. Wavelengths use vacuum Å. F denotes 10⁻¹⁷ erg s⁻¹ cm⁻² and D denotes F Å⁻¹. Redshifts, S/N, weights normalized to fractions and flags are dimensionless except where specified.

## Product index

| File under `data/` | One record represents | Purpose |
|---|---|---|
| `catalogues/desi_peaks_3710.csv` | Spectral peak | All 2,741 original main/dark peaks and 969 new-group peaks |
| `catalogues/desi_targets_3262.csv`, `desi_only_3230.csv` | DESI TARGETID | Representative imaging peak, all groups and the subset exclusive to DESI in the LESSER join |
| `catalogues/lesser_matching_input.csv`, `lesser_matches.csv` | Formal LESSER system, or positional pair | 361 published matching inputs and 32 DESI associations |
| `catalogues/desi_lesser_3591.csv` | Foreground sightline | DESI–LESSER union and geometric Euclid coverage |
| `catalogues/published_systems_419.csv`, `paper_sightlines_3646.csv` | Published system, or merged map position | Three-literature-catalogue input and final paper-map join |
| `catalogues/usable_vis_45.csv`, `final_eight.csv` | System | Pixel-audited imaging sample and visually selected paper sample |
| `selection/input_healpix.csv`, `group_counts.csv` | Coadd pair, or survey/program | Input membership and stage counts for the 18 groups |
| `selection/oii_veto.csv` | TARGET peak after histogram cuts | 5,545 measurements including rejected and unmeasurable cases |
| `selection/companion_diagnostics.csv` | TARGET peak after the [O II] decision | 4,305 peaks tested for four alternative identities, including the flagged new-group peaks |
| `selection/alternative_identities.csv` | Supported alternative for an official peak | Redshift-order audit. A peak may have more than one supported identity |
| `selection/eight_companion_measurements.csv` | Predicted line position in an observation | Dedicated review of the eight systems, including the r3045 repeat and alternate wavelength references for BOSS. The eleven rows in `selection/review_anchors.csv` specify source label, observation, wavelength-reference label, observed wave0 (Å) and foreground redshift |
| `selection/rrtemplate-GALAXY-None-v2.6.fits` | Redrock template basis | Frozen foreground reconstruction input, under its own notice |
| `masks/config.json`, `masks/tables/*.txt` | Mask group, or spectral feature | Fixed observed and foreground-rest masks |
| `masks/histogram_bins.csv`, `anomalous_bins.csv` | Group, frame and histogram bin | Full grids and grown-mask subset |
| `imaging/vis_footprints.csv`, `coverage_59.csv` | Unique mode/tile, or covered sightline | Spherical map geometry and pixel-status audit |
| `imaging/q1_matches_3591.csv`, `eight_literature_matches.csv` | Sightline | Q1 catalogue matches and final-eight Q1/DR1 associations |
| `imaging/bands.csv`, `vis_stretch.csv`, `colour_stretch.csv` | Source/band, source, or source/recipe | Public mosaic identifiers, crop sizes and frozen image-display parameters |
| `spectra/rNNNN.fits`, `parent_products.csv` | Native spectrum, or parent archive product set | Six DESI spectra and two SDSS/BOSS spectra |
| `profiles/blue_peak_check.csv` | Final system | Archived 75 km/s blue-side peak test in Section 4.2 |
| `profiles/adopted_fits.csv`, `rNNNN_pixels.csv`, `rNNNN.json` | Adopted fit, fit pixel, or optimizer configuration | Line parameters, native weights, numerical starting conditions and display grid |

Specific filenames, sizes, row counts and checksums appear in the [manifest](MANIFEST.csv). Stable source labels join the imaging and profile products. `PEAK_KEY` joins the search, [O II] and alternative-line tables. The release has one representative per exact TARGETID even when separate observations supply multiple peaks. The eight-spectrum extraction records identify the actual parent exposures independently of the imaging choice.

## Catalogue and association columns

| Column or equivalent names across tables | Unit | Meaning |
|---|---|---|
| `source_label`, `PLOT_SOURCE_LABEL`, profile `source`, review `SOURCE` | ID | Stable r-number. The later map preserved all 3,591 previous labels. |
| `TARGETID`, `target_id`, `DESI_TARGETID(S)` | ID | DESI foreground target. Blank for a literature-only position. |
| `LESSER_ID(S)`, `lesser_id`, `lesser_pmf`, `LESSER_PMF` | ID | LESSER plate–MJD–fiber. `MATCHED_DESI_SN_GT5_TARGETIDS` is the earlier main/dark association annotation. |
| `system_id`, `PUBLISHED_SYSTEM_ID` | ID | Identifier assigned in the union of the three literature catalogues. |
| `catalog_origin`, `catalogue_origin`, `CATALOG_ORIGIN` | category | Membership in the named union. Shared positions carry both origins. |
| `catalogues`, `PUBLISHED_CATALOGUES` | labels | Constituent literature catalogues. |
| `RA_DEG`, `DEC_DEG`, `ra_deg`, `dec_deg`, `PUBLISHED_RA_DEG`, `PUBLISHED_DEC_DEG` | deg | Representative sky coordinates. Prefixed fields retain the literature position. |
| `SURVEY`, `PROGRAM`, `HEALPIX`, `CAMERA`, `primary_camera` | labels, integer | DESI observing survey, program, HEALPix and arm. S denotes SDSS/BOSS in the follow-up records. |
| `PEAK_KEY`, `peak_key`, `DESI_PEAK_KEY` | ID | Observation-specific coadd, TARGETID, camera and peak-pixel index. |
| `Z_FOREGROUND`, `z_foreground`, `FOREGROUND_Z`, `z_fg`, `DESI_Z_FOREGROUND`, `PUBLISHED_Z_LENS`, `z_lens` | 1 | Foreground spectroscopic redshift from the indicated catalogue or observation. |
| `Z_LYA_ASSUMED`, `DESI_Z_LYA_ASSUMED`, `z_if_Lya` | 1 | Adopted redshift under the Lyα interpretation. Table 1 takes the LESSER main-profile redshift for the two SDSS/BOSS rows. The six DESI rows use the detection wavelength. |
| `PUBLISHED_Z_SOURCE`, `z_source` | 1 | Source redshift reported in the representative literature record. |
| `PEAK_WAVELENGTH_A`, `candidate_wave_A` | Å | Observed candidate wavelength. |
| `SEARCH_SN`, `DESI_SEARCH_SN`, `catalogue_SN` | 1 | Peak significance in the originating catalogue. For LESSER rows the catalogue value comes from the published reduction. |
| `MF_LINE_FLUX`, `MF_LINE_FLUX_ERR` | F | Matched-filter line flux and formal uncertainty. The new-group columns named LINE_FLUX and LINE_FLUX_ERR were mapped to these same units. |
| `MERGED_N_PEAK_RECORDS`, `MERGED_IS_PRIMARY_TARGET_RECORD` | count, flag | Number of archived peaks for this TARGETID and marker for its imaging representative. |
| `SEPARATION_ARCSEC`, `MATCH_SEPARATION_ARCSEC` | arcsec | Angular distance of paired coordinates. |
| `FOREGROUND_DZ_OVER_1PLUS_Z`, `MATCH_ABS_DZ_OVER_1PLUS_Z` | 1 | DESI minus literature foreground redshift, divided by 1 + literature foreground redshift. The second field stores its absolute value. |
| `FOREGROUND_ASSOCIATION_VALID` | flag | Pair passed the foreground redshift consistency test. |
| `PLOT_CATEGORY` | label | PUBLISHED triangle, DESI_NO_FLAG circle or DESI_POSSIBLE circle. |
| `z_from_candidate_wave` | 1 | In the final-eight table, candidate_wave_A / 1215.67 − 1 for both instruments. |
| `raw_alt_flag` | flag | Any retained peak at this TARGETID has a triggered UV identity before imposing a redshift ordering. This is the Section 3.1 flag, with 1,046 positives among 3,230 DESI-only systems. |
| `background_alt_flag`, `DESI_BACKGROUND_ALT_FLAG`, corresponding `*_identities` | flag, names | At least one official peak for this TARGETID supports a listed alternative with z_alt > z_fg in that observation. Literature-only map rows have empty DESI results. |
| `panel`, `euclid_coordinate_name`, `instrument`, `spectrum_identifier` | labels | Final figure letter a–h, coordinate designation, DESI or SDSS/BOSS, and the target/PMF used for spectroscopy. |

## Search and masks

`input_healpix.STATUS` records whether a pair contained eligible galaxies and entered the residual stage. `N_TARGETS`, `N_SKY` count eligible target and sky parent spectra. Group counts are numbers of pairs (`COADD_PAIRS`), spectra (`TARGET_PARENTS`, `SKY_PARENTS`), or TARGET peaks. `INITIAL_TARGET_PEAKS` is after the spectrum-level maximum-hit cut. `REST_REJECTED` and `OBSERVED_REJECTED` count successive histogram rejections, and `HISTOGRAM_PASSED` is the remainder. `OII_REJECTED`, `OII_PASSED` and `OII_REVIEW_REQUIRED` partition that remainder. `CONTAMINATION_FLAGGED` counts post-[O II] peaks with a centroid trigger. `RELEASE_PEAKS` applies the different archived inclusion policies of main/dark and the other groups.

The three whitespace-delimited tables in `masks/tables/` preserve the input order. Table 01 has feature name, lower and upper observed vacuum wavelengths (Å) and frame (OBS). Table 02 has name, foreground rest wavelength (Å) and **full** velocity width (km/s). Its bounds are λ_rest(1+z_fg)(1±width/2c). Table 03 has name, foreground rest wavelength (Å) and **half** width in log velocity (km/s). Its bounds use exp(±width/c). Endpoints are masked. The JSON configuration names each group, its frame and width convention, and cites the source.

In the histogram tables `frame` is rest or observed. `LOG10_WAVE_CENTER` is log₁₀(λ/Å) in that frame. `COUNT` is the number of target hits, `MEDIAN_BASELINE` is the locally smoothed count with floor 1, and `THRESHOLD` is baseline + 4√baseline. `SEED_MASK` marks a strict excess and `GROWN_MASK` expands seeds by one adjacent bin. The full table has 21,283 bins and the subset has 340. To replay a wavelength veto, interpolate the full 0/1 grown mask at log wavelength and compare strictly to 0.5, with zero outside the grid. Groups with at most one finite TARGET peak in a frame have an empty grid.

| Selection columns | Unit | Meaning |
|---|---|---|
| `oii_veto.status` | category | Old main/dark uses TEST_PASSED, TEST_REJECTED_OII and TEST_UNMEASURABLE_NATIVE. The later groups use OII_TEST_PASSED, REJECTED_OII and REVIEW_REQUIRED. |
| `HBETA_*`, `OIII5008_*`, `HALPHA_*` | mixed | SN is signed matched-filter significance, STATUS is measurability, COVERAGE is valid kernel fraction. The rejection boundary is ≥2.5 for any reliable line. |
| `KEEP_LYA_BY_RULE`, `in_peak_catalogue` | flags | Four-family centroid rule outcome, and actual membership of the released 3,710-peak set. |
| `POSSIBLE_CONTAMINANTS`, `SUPPLEMENTARY_COMPONENT_IDENTITIES`, `UNMEASURABLE_COMPANIONS` | labels | Triggered centroid identities, additional component-only identities, and unmeasurable companion-family annotations. Empty values may reflect unavailable measurements. |
| `X_POSSIBLE`, `Z_IF_X`, `X_TRIGGER_COMPANIONS`, `X_MAX_COMPANION_SN` | flag, 1, labels, 1 | For X = MGII, CIII, CIV or HEII, the centroid decision, corresponding redshift, independent triggering families and largest measured signed companion S/N. |
| `identity`, `rest_A`, `z_alt`, `trigger_companions`, `max_companion_sn` | label, Å, 1, labels, 1 | Supported alternative-line identity, rest wavelength, implied redshift, companions and maximum S/N. Here `background_alt_flag` applies to this individual identity. |
| `OBSERVATION`, `WAVE_REFERENCE`, `PRIMARY_WAVE_A` | labels, Å | Observation identifier, origin of candidate wavelength and its observed value. |
| `IDENTITY`, `ANCHOR_BRANCH`, `IDENTITY_REST_A`, `HYPOTHESIS_Z`, `SOURCE_BEHIND_FOREGROUND` | labels, Å, 1, flag | Assumed alternative, centre/component designation, anchor rest wavelength, implied redshift and background-order test. |
| `LINE_GROUP`, `LINE_LOCATION`, `REST_A`, `EXPECTED_A` | labels, Å | Tested family and centre/component, rest and predicted observed wavelength. |
| `IS_PRIMARY_FAMILY`, `TRIGGER_GE2P5`, `STATUS`, `SN`, `COVERAGE`, `REASON` | flags, label, 1, fraction, label | Same-family marker, threshold result, measurement status, signed filter S/N, usable kernel weight fraction and explanation. Consult measurability before interpreting a blank. |

## Euclid

| Columns | Unit | Meaning |
|---|---|---|
| `IN_DR1_VIS_MOSAIC`, `IN_EUCLID_DR1_VIS`, `IN_WIDE`, `IN_DEEP`, `IN_EUCLID_WIDE`, `IN_EUCLID_DEEP` | flags | Point inside the spherical footprint of any tile of the specified type. |
| `N_MATCHING_UNIQUE_TILES`, `MATCHING_TILES` | count, IDs | Number and list of intersecting unique mode/tile entries. |
| `vis_processing_mode` | label | Mode of the specific VIS parent used for the usable image, matched by its exact archive filename. Blank for failed cutouts. Some source coordinates fall inside both nominal footprint modes. |
| `processing_mode`, `tile_index`, `ra`, `dec`, `stc_s`, `file_name` | label, ID, deg, deg, polygon, filename | WIDE/DEEP product, tile, centre, ordered STC-S polygon corners in degrees and representative public mosaic filename. |
| `VIS_status`, `usable_VIS`, `colour_generated`, `colour_status` | categories, flags | Pixel audit outcome, usable VIS flag, production of colour display, and colour-image quality. |
| `max_VIS_valid_fraction`, `max_VIS_centre_valid_fraction` | fraction | Valid field/central pixel fractions reported by the coverage audit. For blank systems the audit checks available products. |
| `match_radius_arcsec`, `match_within_1arcsec`, `match_within_3arcsec`, `in_checked_Q1_lens_lists` | arcsec, flags | Adopted angular radius and whether a Q1 catalogue has a counterpart at each radius. |
| `SLDE_A_id`, `SLDE_B_name`, `Q1_SLDE_A_id`, `Q1_SLDE_B_name`, corresponding `*_separation_arcsec` | identifiers, arcsec | Walmsley et al. and Rojas et al. matched entries, and distance to that entry. |
| `SLDE_imaging_epoch` | label | Observing epoch attributed in Section 4.1 for the matched SLDE system. The historical Q1-prefixed columns identify the comparison lists. SLDE-B includes pre-Q1 COSMOS (r3408) as well as Q1 observations. |
| `catalogue_group`, `DR1_match`, `Q1_match`, `DR1_catalogue_id`, `DR1_nearest_id`, `DR1_nearest_separation_arcsec` | labels, flags, IDs, arcsec | Positional literature grouping, membership, in-radius DR1 counterpart, nearest DR1 object and distance even when outside the radius. “New” is relative to the checked catalogues. |
| `band`, `size_pix`, `zero_point`, `product_key` | filter, pixels, AB mag, key | VIS/Y/J/H, square native crop size before registration, AB zero point and exact path in the public IRSA S3 bucket. |
| `low`, `high`, `shadows`, `highlights`, `midtones`, `lower`, `upper` | mixed | VIS input normalization bounds in native count rate, then dimensionless clipping, midtones and expansion parameters. |
| `recipe`, `black`, `white`, `midtones`, `{R,G,B}_gain`, `{R,G,B}_sky` | mixed | Ordered bands mapped to RGB. Black, white and per-channel sky offsets are in count rate at common AB zeropoint 25. Gains and midtones are dimensionless. The J/Y/VIS HSL recipe instead uses native rates and VIS lightness. |

## Spectra and line profiles

The PRIMARY header gives SOURCEID, TARGETID (DESI ID or BOSS PMF), RA, DEC, ZFG and MODELREF. In the SPECTRUM binary table, WAVELENGTH is native observed wavelength (Å), FLUX is observed flux density (D), MODEL is foreground model (D), RESIDUAL = FLUX − MODEL (D), IVAR and RES_IVAR are original and search inverse variances (D⁻²), RAW_MASK is the integer input bit mask, CAMERA denotes the arm, NATIVE_GOOD marks native quality and SEARCH_GOOD marks accepted search pixels. Keep rows from overlapping DESI arms distinct. For BOSS, CAMERA is S and RES_IVAR is the original IVAR. The additional `spectra/repeat/r3045_sv3_repeat.fits` supplies the independent SV3 observation used in the companion-line review. The adopted r3045 fit uses SV1. In `parent_products.csv`, `observation` distinguishes these two observations, `spectrum_url` and `redrock_url` identify the parent files, `coadd_row` is zero-based and `specscale` is the dimensionless noise factor.

| Profile columns | Unit | Meaning |
|---|---|---|
| `wave`, `lower_edges`, `upper_edges`, `dlam` | Å | Native pixel centre, boundaries and width in the observed frame. |
| `residual`, `weight`, `good`, `search_good` | D, D⁻², flags | Native residual, actual fit inverse variance, final fit inclusion and original search inclusion. |
| `profile`, `baseline_model`, `n_native_fit_pixels`, `fit_pixels_flagged_in_search` | labels, counts | Adopted single/double skew Gaussian, fitted continuum, accepted pixel count and count restored for fitting. |
| `baseline_in_1e_minus17_erg_s_cm2_A`, `line_flux_in_1e_minus17_erg_s_cm2` | D, F | Fitted constant and integrated profile flux. |
| `chi2`, `dof`, `quality_flags`, `near_bounds`, `component_note` | 1, count, text | Native weighted sum of squared residuals, degrees of freedom, fit diagnostics, near-bound parameters and exclusion note. |
| `component{1,2}_flux_in_1e_minus17_erg_s_cm2`, `*_mode_wave_A`, `*_xi_offset_A`, `*_omega_A`, `*_alpha`, `*_observed_std_A` | F, Å, Å, Å, 1, Å | Integrated component flux, observed mode, location relative to candidate, skew-normal scale, shape, and second-moment width of the fitted profile. Single profiles have blank component 2 fields. |

The released fits use two components for panels (a), (c) and (e) and one component for (b), (d), (f), (g) and (h). The r3174 row in `adopted_fits.csv` and the parameters in `r3174.json` give the revised single-component, free-constant fit shown in Figure 2. Its second-component fields are empty.

The fit JSONs carry the archived linear-baseline initializer (`parameters`), ordered `parameter_names`, optional two-Gaussian initializer, final `adopted_parameters`, chi-square, minimum retained component area fraction (`coverage_floor`) and the native-input hash (`data_signature`). The adopted slope is fixed at zero. The single-component parameters are area F, offset Å, scale Å, dimensionless skew, baseline D and slope D per 25 Å. In the double-skew vector, A1/A2 are pixel-flux coefficients, the gap is the component separation in Å, midpoint is relative to wave0 in Å, omega values are scale widths in Å, and s1/s2 multiply the argument of erf (α = √2 s). The code converts pixel-flux coefficients to physical component areas using the native step.

`scalars` gives wave0, native step, half-window and inherited single-profile width floor in Å, plus optimizer_scale and baseline_limit in D. `display_grid_A` gives start, end and point count of the continuous plot curve. `excluded_bounds_A` gives the open interval masked in the adopted fit, and `retained_seed_waves_A`, where present, supplies additional peak starting positions. For r3046 the 3724.365433–3734.670466 Å interval removes 13 pixels (88 retained). For r3107 the fit includes 44 native pixels flagged during the search. These choices reproduce the paper panels. Profile widths here describe the adopted observed profiles.

In `blue_peak_check.csv`, `main_wave_A` and `main_mf75_sn` give the narrow-filter primary. `blue_count` counts blue-side local maxima with S/N > 2.5. The aligned pipe-separated fields `blue_waves_A` and `blue_mf75_sn` list their observed wavelengths (Å) and significances. `blue_max_wave_A` and `blue_max_sn` identify the most significant blue local maximum even below threshold. `blue_count_outside_hist_veto` counts qualifying peaks outside the original DESI anomalous-wavelength veto and is blank for BOSS. Panel (c) has qualifying peaks at 3732.8 and 3742.4 Å. Only the latter survives the histogram veto. The S/N in Table 1 is the originating catalogue significance.
