"""Replay the archived fit or repeat its multistart optimization."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import native
from optimizer import parameterization, refit

DATA = Path(__file__).resolve().parents[2] / 'data/profiles'

def load(source):
    with (DATA / (source + '_pixels.csv')).open() as stream:
        pixels = list(csv.DictReader(stream))
    data = {k: np.array([r[k] == 'True' for r in pixels]) if k in ('good', 'search_good')
            else np.array([float(r[k]) for r in pixels]) for k in pixels[0]}
    original = json.loads((DATA / (source + '.json')).read_text())
    data.update(original['scalars'])
    if native.mask_digest(data) != original['data_signature']:
        raise ValueError(f'Fit input checksum mismatch for {source}')
    return data, original

def fit_one(source, optimize=False):
    data, original = load(source)
    kind = original['model']
    parameters = original['adopted_parameters']
    if optimize:
        setup = parameterization(data, original)
        if original['excluded_bounds_A']:
            m1, m2 = np.asarray(original['retained_seed_waves_A']) - data['wave0']
            extra = []
            for width in (.7, 1.4, 2.4):
                for s1, s2 in ((0.,0.), (-2.,2.), (2.,-2.), (2.,2.), (-2.,-2.)):
                    extra.append((f'retained_{width}_{s1}_{s2}', setup[4](
                        [1., m2-m1, width, s1, 1., (m2+m1)/2, width, s2, 0., 0.])))
            setup = (*setup[:-1], extra + setup[-1])
            zero = None
        else:
            zero, _ = refit(data, original, setup, 'zero', None)
        result, _ = refit(data, original, setup, 'flat', zero)
        parameters = result['parameters']
    prediction = native.pixel_model(data, parameters, kind)
    good = data['good']
    chi2 = np.sum(data['weight'][good] * (data['residual'][good] - prediction[good])**2)
    if not optimize:
        np.testing.assert_allclose(chi2, original['chi2'], rtol=1e-10)
    return dict(source=source, chi2=float(chi2), delta_chi2=float(chi2-original['chi2']),
                n_pixels=int(good.sum()), model=kind, parameters=list(parameters),
                parameter_names=original['parameter_names'])

def main():
    with (DATA / 'adopted_fits.csv').open() as stream:
        sources = [r['source'] for r in csv.DictReader(stream)]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=sources)
    parser.add_argument('--refit', action='store_true', help='Repeat the original optimizer and seed portfolio')
    parser.add_argument('--output', type=Path, help='Write fitted parameters as JSON')
    args = parser.parse_args()
    results = [fit_one(s, args.refit) for s in ([args.source] if args.source else sources)]
    text = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + chr(10))
    for r in results:
        print(f"{r['source']}  {r['model']}  n={r['n_pixels']}  chi2={r['chi2']:.9f}  delta={r['delta_chi2']:.3g}")

if __name__ == '__main__':
    main()
