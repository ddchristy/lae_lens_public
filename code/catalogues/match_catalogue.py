"""Recheck positional matches to a user-supplied Euclid catalogue in ICRS degrees."""
import argparse
import csv
from pathlib import Path
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

MATCH_RADIUS_ARCSEC = 10.
CHECK_RADII_ARCSEC = (1., 3., 10.)
HAVERSINE_CHUNK_SIZE = 128
def sky_match(source_ra, source_dec, catalogue_ra, catalogue_dec):
    sources = SkyCoord(source_ra * u.deg, source_dec * u.deg)
    catalogue = SkyCoord(catalogue_ra * u.deg, catalogue_dec * u.deg)
    nearest, separation, _ = sources.match_to_catalog_sky(catalogue)
    # Independent brute-force haversine comparison checks coordinates, match index
    # and radius decisions without using Astropy's spatial index.
    cr, cd = np.deg2rad(catalogue_ra)[None, :], np.deg2rad(catalogue_dec)[None, :]
    max_error = 0.
    for start in range(0, len(source_ra), HAVERSINE_CHUNK_SIZE):
        stop = min(start + HAVERSINE_CHUNK_SIZE, len(source_ra))
        sr = np.deg2rad(source_ra[start:stop])[:, None]
        sd = np.deg2rad(source_dec[start:stop])[:, None]
        hav = np.sin((sd - cd) / 2) ** 2 + np.cos(sd) * np.cos(cd) * np.sin((sr - cr) / 2) ** 2
        angles = 2 * np.arctan2(np.sqrt(np.clip(hav, 0, 1)), np.sqrt(np.clip(1 - hav, 0, 1)))
        distances = np.rad2deg(angles) * 3600
        reference_index = np.argmin(distances, axis=1)
        reference_distance = distances[np.arange(stop - start), reference_index]
        np.testing.assert_array_equal(nearest[start:stop], reference_index)
        np.testing.assert_allclose(separation.arcsec[start:stop], reference_distance, rtol=0, atol=1e-6)
        assert np.all(np.sum(distances <= MATCH_RADIUS_ARCSEC, axis=1) <= 1), "Ambiguous catalogue association"
        for radius in CHECK_RADII_ARCSEC:
            np.testing.assert_array_equal(separation.arcsec[start:stop] <= radius, reference_distance <= radius)
        max_error = max(max_error, float(np.max(np.abs(separation.arcsec[start:stop] - reference_distance))))
    return nearest, separation.arcsec, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help='CSV with identifier, RA and Dec')
    parser.add_argument('--ra', required=True)
    parser.add_argument('--dec', required=True)
    parser.add_argument('--id', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with args.reference.open(encoding='utf-8-sig') as stream:
        catalogue = list(csv.DictReader(stream))
    with (Path(__file__).resolve().parents[2]/'data/catalogues/desi_lesser_3591.csv').open() as stream:
        targets = list(csv.DictReader(stream))
    def col(rows,key):
        return np.array([float(r[key]) for r in rows])
    index, sep, _ = sky_match(col(targets,'RA_DEG'), col(targets,'DEC_DEG'),
                              col(catalogue,args.ra), col(catalogue,args.dec))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source_label','nearest_id','separation_arcsec','match_10arcsec'])
        for r,i,s in zip(targets,index,sep):
            writer.writerow([r['source_label'],catalogue[i][args.id],s,s<=MATCH_RADIUS_ARCSEC])
if __name__ == '__main__':
    main()
