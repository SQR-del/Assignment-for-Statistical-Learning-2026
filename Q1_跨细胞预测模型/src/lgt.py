"""Masked linear latent gated transfer, in the original response scale.

All training squared errors are divided by n_anchors * n_responses.
Validation truth is confined to evaluation_stats; fitting never receives it.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from sklearn.utils.extmath import randomized_svd


@dataclass
class Fold:
    target: int
    sources: np.ndarray
    anchors: np.ndarray
    mean: np.ndarray
    source_means: np.ndarray
    basis: np.ndarray
    full_gram: np.ndarray
    full_rhs: np.ndarray
    component_grams: np.ndarray
    component_rhs: np.ndarray
    normalizer: int


def prepare_fold(y, observed, target, sources, anchors, max_k=32, seed=2026, basis=None):
    """Fit statistics using an explicit mask, not NaN detection.

    Rows missing from any selected source are excluded from the matched anchors.
    Target rows outside the resulting anchors are never used, even if the caller
    accidentally leaves them visible. Other environments follow observed.
    """
    sources = np.asarray(sources, dtype=int)
    anchors = np.asarray(anchors, dtype=int)
    if target in sources or len(sources) == 0:
        raise ValueError('Target must be distinct from at least one source')
    observed = np.asarray(observed, dtype=bool).copy()
    ok = observed[target, anchors] & observed[sources[:, None], anchors].all(axis=0)
    anchors = anchors[ok]
    if len(anchors) < 2:
        raise ValueError('At least two jointly observed anchors are required')
    observed[target] = False
    observed[target, anchors] = True
    # Unselected environments cannot silently enter representation learning.
    active = np.zeros(len(observed), dtype=bool)
    active[sources] = True; active[target] = True
    observed[~active] = False
    target_rows = np.asarray(y[target, anchors], dtype=np.float64)
    source_rows = np.asarray(y[sources[:, None], anchors], dtype=np.float64)
    mean = target_rows.mean(axis=0)
    source_means = source_rows.mean(axis=1)
    xt = target_rows - mean
    xs = source_rows - source_means[:, None, :]
    if not (np.isfinite(xt).all() and np.isfinite(xs).all()):
        raise ValueError('Visible training responses must be finite')
    if basis is None:
        centered = []
        for env in np.flatnonzero(active):
            rows = np.asarray(y[env, observed[env]], dtype=np.float64)
            if len(rows):
                if not np.isfinite(rows).all():
                    raise ValueError('Visible PCA responses must be finite')
                centered.append(rows - rows.mean(axis=0))
        matrix = np.concatenate(centered)
        k = min(max_k, matrix.shape[1], len(matrix)-len(centered))
        if k < 1:
            raise ValueError('Insufficient rank for PCA')
        _, _, vt = randomized_svd(matrix, n_components=k, n_iter=5, random_state=seed)
        basis = vt.T.copy()
    else:
        basis = np.asarray(basis, dtype=float)
        if not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-8):
            raise ValueError('Basis must be orthonormal')
    zs = xs @ basis
    zt = xt @ basis
    flat = xs.reshape(len(sources), -1)
    normalizer = xt.size
    return Fold(target, sources, anchors, mean, source_means, basis,
                flat @ flat.T / normalizer, flat @ xt.ravel() / normalizer,
                np.einsum('snk,tnk->kst', zs, zs, optimize=True)/normalizer,
                np.einsum('snk,nk->ks', zs, zt, optimize=True)/normalizer,
                normalizer)


def _solve(gram, rhs, penalty):
    penalty = np.broadcast_to(np.asarray(penalty), (len(rhs),))
    if np.any(penalty <= 0):
        raise ValueError('Ridge penalties must be positive')
    return np.linalg.solve((gram + gram.T)*0.5 + np.diag(penalty), rhs)


def fit(fold, config):
    """Fit one ablation from fold sufficient statistics, without query labels."""
    variant = config['variant']
    s = len(fold.sources)
    if variant == 'L0':
        return Model.from_fold(fold, config, np.zeros((s, 0)), np.zeros(s))
    if variant == 'L1':
        b = _solve(fold.full_gram, fold.full_rhs, config['la'])
        return Model.from_fold(fold, config, np.zeros((s, 0)), b)
    if variant not in ('L2', 'L2prime', 'L3'):
        raise ValueError(f'Unknown variant: {variant}')
    k = int(config['k'])
    if not 1 <= k <= fold.basis.shape[1]:
        raise ValueError('Requested K exceeds available fold basis')
    grams = fold.component_grams[:k]
    rhs = fold.component_rhs[:k]
    inside_gram, inside_rhs = grams.sum(axis=0), rhs.sum(axis=0)
    if variant == 'L3':
        block_count = int(config['blocks'])
        if not 1 <= block_count <= k:
            raise ValueError('Blocks must lie between 1 and K')
        groups = np.array_split(np.arange(k), block_count)
        n = s*(1+block_count)
        gram = np.zeros((n, n)); response = np.zeros(n)
        gram[:s, :s] = inside_gram; response[:s] = inside_rhs
        for j, indices in enumerate(groups):
            sl = slice(s*(j+1), s*(j+2))
            g = grams[indices].sum(axis=0)
            gram[:s, sl] = g; gram[sl, :s] = g
            gram[sl, sl] = g; response[sl] = rhs[indices].sum(axis=0)
        penalty = np.r_[np.full(s, config['la']), np.full(s*block_count, config['ld'])]
        coefficients = _solve(gram, response, penalty)
        inside = np.empty((s, k))
        for j, indices in enumerate(groups):
            inside[:, indices] = (coefficients[:s] + coefficients[s*(j+1):s*(j+2)])[:, None]
    else:
        inside = np.repeat(_solve(inside_gram, inside_rhs, config['la'])[:, None], k, axis=1)
    outside = np.zeros(s) if variant == 'L2' else _solve(
        fold.full_gram-inside_gram, fold.full_rhs-inside_rhs, config['lb'])
    return Model.from_fold(fold, config, inside, outside)


def _source_query(y, observed, sources, source_means, queries):
    queries = np.asarray(queries, dtype=int)
    if not observed[np.asarray(sources)[:, None], queries].all():
        raise ValueError('Query has missing source responses; fit its available subset')
    xs = np.asarray(y[np.asarray(sources)[:, None], queries], dtype=float)-source_means[:, None]
    if not np.isfinite(xs).all():
        raise ValueError('Visible query responses must be finite')
    return xs


@dataclass
class Evaluation:
    source_gram: np.ndarray
    target_source: np.ndarray
    target_norm: np.ndarray
    source_scores: np.ndarray
    target_scores: np.ndarray
    n_responses: int


def evaluation_stats(fold, y, observed, queries, truth):
    """Labels are used only here, never to fit any model or preprocessing."""
    xs = _source_query(y, observed, fold.sources, fold.source_means, queries)
    residual = np.asarray(truth)-fold.mean
    return Evaluation(np.einsum('smg,tmg->mst', xs, xs, optimize=True),
                      np.einsum('mg,smg->ms', residual, xs, optimize=True),
                      np.einsum('mg,mg->m', residual, residual),
                      xs @ fold.basis, residual @ fold.basis, len(fold.mean))


@dataclass
class Model:
    target: int
    sources: np.ndarray
    anchors: np.ndarray
    mean: np.ndarray
    source_means: np.ndarray
    basis: np.ndarray
    inside: np.ndarray
    outside: np.ndarray
    config: dict

    @classmethod
    def from_fold(cls, fold, config, inside, outside):
        k = inside.shape[1]
        return cls(fold.target, fold.sources, fold.anchors, fold.mean,
                   fold.source_means, fold.basis[:, :k], inside, outside, dict(config))

    def predict(self, y, observed, queries):
        xs = _source_query(y, observed, self.sources, self.source_means, queries)
        result = self.mean + np.einsum('s,smg->mg', self.outside, xs, optimize=True)
        if self.inside.shape[1]:
            scores = xs @ self.basis
            correction = np.einsum('sk,smk->mk', self.inside-self.outside[:, None], scores, optimize=True)
            result += correction @ self.basis.T
        return result

    def row_rmse(self, query):
        """Exact full-space row RMSE via quadratic sufficient statistics."""
        b = self.outside
        squared = query.target_norm - 2*(query.target_source @ b)
        squared = squared + np.einsum('s,mst,t->m', b, query.source_gram, b, optimize=True)
        k = self.inside.shape[1]
        if k:
            zs = query.source_scores[:, :, :k]
            correction = np.einsum('sk,smk->mk', self.inside-b[:, None], zs, optimize=True)
            remaining = query.target_scores[:, :k]-np.einsum('s,smk->mk', b, zs, optimize=True)
            squared += np.sum(correction**2-2*correction*remaining, axis=1)
        tolerance = 1e-8*np.maximum(query.target_norm, 1)
        if np.any(squared < -tolerance):
            raise ArithmeticError('Negative squared error beyond floating-point tolerance')
        return np.sqrt(np.maximum(squared, 0)/query.n_responses)

    def save(self, path):
        np.savez_compressed(Path(path), target=self.target, sources=self.sources,
                            anchors=self.anchors, mean=self.mean,
                            source_means=self.source_means, basis=self.basis,
                            inside=self.inside, outside=self.outside,
                            config=np.array(json.dumps(self.config, sort_keys=True)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(int(f['target']), f['sources'], f['anchors'], f['mean'],
                       f['source_means'], f['basis'], f['inside'], f['outside'],
                       json.loads(str(f['config'])))
