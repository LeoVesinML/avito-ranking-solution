"""Feature engineering and reference NDCG@10 metric."""
import re
import time
import numpy as np
import pandas as pd

def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def features(d):
    x = d.drop(columns=['search_id', 'item_id', 'query', 'title', 'target'], errors='ignore').copy()
    # Category codes are identities, not numeric magnitudes.
    for c in ['category', 'location_id']:
        x[c] = x[c].fillna(-1).astype('int32')
    for c in ['price', 'item_age_days', 'user_views_7d', 'user_item_views_7d',
              'user_logcat_views_7d', 'user_logcat_median_view_price_7d']:
        x['log_' + c] = np.log1p(d[c].clip(lower=0))
    g = d.groupby('search_id', sort=False)
    x['group_size'] = g['pctr'].transform('size')
    for c in ['pctr', 'price', 'item_age_days']:
        x[c + '_rank'] = g[c].rank(pct=True)
        med = g[c].transform('median')
        x[c + '_relative'] = (d[c] - med) / (med.abs() + 0.01)
        x[c + '_max_ratio'] = d[c] / (g[c].transform('max').abs() + 0.01)
    x['item_view_share'] = d.user_item_views_7d / (d.user_views_7d + 1)
    x['category_item_view_share'] = d.user_item_views_7d / (d.user_logcat_views_7d + 1)
    x['location_share'] = d.groupby(['search_id', 'location_id'])['pctr'].transform('size') / x.group_size
    log('Extracting query/title matching features')
    token = re.compile(r'[a-zа-яё0-9]+')
    cache = {}
    rows = []
    for q, t in zip(d['query'].fillna(''), d['title'].fillna('')):
        q = q.lower().replace('ё', 'е')
        t = t.lower().replace('ё', 'е')
        if q not in cache:
            qs = set(token.findall(q))
            cache[q] = (qs, {w[:4] for w in qs}, {w for w in qs if any(ch.isdigit() for ch in w)})
        qs, qp, qn = cache[q]
        ts = set(token.findall(t))
        inter = len(qs & ts)
        rows.append((len(q), len(t), len(qs), len(ts), inter,
                     inter / max(len(qs), 1), inter / max(len(qs | ts), 1),
                     len(qp & {w[:4] for w in ts}) / max(len(qp), 1),
                     len(qn & ts) / max(len(qn), 1), int(bool(q) and q in t)))
    names = ['query_len', 'title_len', 'query_words', 'title_words', 'matched_words',
             'query_coverage', 'jaccard', 'prefix_coverage', 'number_coverage', 'phrase_match']
    a = np.asarray(rows, dtype='float32')
    for i, name in enumerate(names):
        x[name] = a[:, i]
    for c in x:
        if c not in ['category', 'location_id']:
            x[c] = x[c].astype('float32')
    return x.replace([np.inf, -np.inf], np.nan)


def ndcg(d, scores):
    r = d[['search_id', 'item_id', 'target']].copy()
    r['score'] = scores
    ideal = r.sort_values(['search_id', 'target', 'item_id'], ascending=[True, False, True])
    ranked = r.sort_values(['search_id', 'score', 'item_id'], ascending=[True, False, True])
    def dcg(z):
        pos = z.groupby('search_id', sort=False).cumcount().to_numpy()
        z = z.assign(gain=np.where(pos < 10, z.target.to_numpy() / np.log2(pos + 2), 0))
        return z.groupby('search_id').gain.sum()
    best = dcg(ideal)
    return float((dcg(ranked)[best > 0] / best[best > 0]).mean())
