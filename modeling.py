"""Model configurations, training and exact ranking metric."""
import numpy as np
import pandas as pd
import lightgbm as lgb

class Metric:
    # Input rows are ordered by search_id and lexicographic item_id.
    def __init__(self, d):
        self.y = d.target.to_numpy()
        self.g = pd.factorize(d.search_id, sort=False)[0]
        self.sizes = np.bincount(self.g)
        self.starts = np.r_[0, np.cumsum(self.sizes)[:-1]]
        self.pos = np.arange(len(d)) - np.repeat(self.starts, self.sizes)
        self.discount = np.where(self.pos < 10, 1 / np.log2(self.pos + 2), 0)
        self.ideal = self.dcg(self.y)

    def dcg(self, p):
        order = np.lexsort((np.arange(len(p)), -p, self.g))
        return np.add.reduceat(self.y[order] * self.discount, self.starts)

    def values(self, p):
        return self.dcg(p) / self.ideal

    def score(self, p):
        return float(self.values(p).mean())

    def callback(self, y, p):
        return 'exact_ndcg10', self.score(p), True


CONFIGS = {
    'base31': dict(num_leaves=31),
    'base63': dict(num_leaves=63),
    'small': dict(num_leaves=15, min_child_samples=200, reg_lambda=30),
    'residual': dict(num_leaves=15, min_child_samples=200, reg_lambda=30),
    'xendcg': dict(objective='rank_xendcg', num_leaves=31),
    'poisson': dict(objective='poisson', num_leaves=15, min_child_samples=200),
}


def init_score(d):
    p = d.pctr.to_numpy().clip(1e-5, 1-1e-5)
    return np.log(p / (1-p))


def fit(name, x, d, tr, va=None, iterations=None):
    cfg = dict(objective='lambdarank', learning_rate=.035, num_leaves=31,
               min_child_samples=100, feature_fraction=.9, lambda_l2=10,
               verbosity=-1, num_threads=10, seed=42, label_gain=[0,1,2,3],
               lambdarank_truncation_level=13, metric='None')
    cfg.update(CONFIGS[name])
    # Use native LightGBM parameter names to avoid aliases overriding the experiment.
    if 'reg_lambda' in cfg: cfg['lambda_l2'] = cfg.pop('reg_lambda')
    ds = d.loc[tr]
    tm = Metric(ds)
    y = ds.target.to_numpy().copy()
    if name == 'xendcg':
        y[y == 3] = 2
        cfg['label_gain'] = [0,1,3]
    if name == 'poisson':
        y = y / np.repeat(tm.ideal, tm.sizes)
    kw = {} if name == 'poisson' else {'group': tm.sizes}
    if name == 'residual': kw['init_score'] = init_score(ds)
    train = lgb.Dataset(x.loc[tr], label=y, categorical_feature=['category','location_id'], **kw)
    evals, callbacks, feval = [], [], None
    if va is not None:
        dv = d.loc[va]
        vm = Metric(dv)
        vy = dv.target.to_numpy().copy()
        if name == 'xendcg': vy[vy == 3] = 2
        if name == 'poisson': vy = vy / np.repeat(vm.ideal, vm.sizes)
        vk = {} if name == 'poisson' else {'group':vm.sizes}
        if name == 'residual': vk['init_score'] = init_score(dv)
        evals = [lgb.Dataset(x.loc[va], label=vy, reference=train, **vk)]
        feval = lambda pred, dataset: vm.callback(None, pred)
        callbacks = [lgb.early_stopping(100), lgb.log_evaluation(100)]
    m = lgb.train(cfg, train, num_boost_round=iterations or 1000,
                  valid_sets=evals, feval=feval, callbacks=callbacks)
    return m


def predict(m, name, x, d):
    p = m.predict(x)
    if name == 'residual': p += init_score(d)
    return p


def ranks(p, d):
    return pd.Series(p).groupby(d.search_id.to_numpy()).rank(pct=True).to_numpy()
