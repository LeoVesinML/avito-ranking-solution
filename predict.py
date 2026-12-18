"""Generate one score for every pair in sample_submission.csv."""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import features, log
from modeling import ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--model', type=Path, default=Path('artifacts/model.txt'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/submission.csv'))
    args = parser.parse_args()
    test = pd.read_csv(args.data_dir / 'test.csv.gz')
    model = lgb.Booster(model_file=str(args.model))
    x = features(test)
    if list(x.columns) != model.feature_name():
        raise ValueError('Feature names or order do not match the model')
    score = ranks(model.predict(x), test)
    keys = ['search_id', 'item_id']
    sample = pd.read_csv(args.data_dir / 'sample_submission.csv', usecols=keys)
    sub = sample.merge(test[keys].assign(score=score), on=keys,
                       how='left', validate='one_to_one')
    if len(sub) != len(test) or not np.isfinite(sub.score).all():
        raise ValueError('Submission pairs or scores are invalid')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.output, index=False)
    log('Saved ' + str(args.output))


if __name__ == '__main__':
    main()
