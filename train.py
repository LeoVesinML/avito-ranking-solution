"""Train the selected model, optionally reproduce temporal validation."""
import argparse
import json
from pathlib import Path

import pandas as pd

from features import features, log
from modeling import Metric, fit, predict, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.data_dir / 'train.csv.gz')
    d = d.sort_values(['search_id', 'item_id']).reset_index(drop=True)
    x = features(d)
    active = d.groupby('search_id').target.transform('max') > 0
    if args.validate:
        report = {}
        # Iteration counts were selected on day 4 in the original experiment.
        for day in [4, 3]:
            tr = ((d.day < day) & active).to_numpy()
            va = ((d.day == day) & active).to_numpy()
            metric = Metric(d.loc[va])
            predictions = {}
            for name, iterations in [('base31', 113), ('base63', 42), ('poisson', 677)]:
                model = fit(name, x, d, tr, iterations=iterations)
                predictions[name] = ranks(predict(model, name, x.loc[va], d.loc[va]), d.loc[va])
            baseline = (predictions['base31'] + predictions['base63']) / 2
            report[str(day)] = {'baseline': metric.score(baseline),
                                'poisson': metric.score(predictions['poisson'])}
            log(str(report[str(day)]))
        (args.output_dir / 'validation.json').write_text(json.dumps(report, indent=2))
    log('Training Poisson model on all training days')
    model = fit('poisson', x, d, active.to_numpy(), iterations=677)
    model.save_model(str(args.output_dir / 'model.txt'))
    log('Saved ' + str(args.output_dir / 'model.txt'))


if __name__ == '__main__':
    main()
