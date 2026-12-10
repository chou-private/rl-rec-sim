"""All transformations are fitted without validation/test outcomes."""
import numpy as np
from experiments.yahoo_habits.rl import ARMS as OLD_ARMS, profile_inputs

NEW_ARMS = {
    'R7': ('E2_scaled', 'zero'),
    'R8': ('E2_scaled', 'own'),
    'R9': ('E2_scaled', 'shuffle'),
    'R10': ('E1_matched', 'zero'),
    'R11': ('E2', 'standardized_own'),
    'R12': ('E2', 'standardized_shuffle'),
}
ARMS = {**OLD_ARMS, **NEW_ARMS}
DESTINATIONS = ('E1', 'E2', 'E2_scaled', 'E1_matched')
PAIRS = [
    ('R7', 'R0', 'E2_scaled'), ('R7', 'R1', 'E2_scaled'),
    ('R7', 'R4', 'E2_scaled'), ('R8', 'R7', 'E2_scaled'),
    ('R8', 'R9', 'E2_scaled'), ('R7', 'R10', 'E2_scaled'),
    ('R7', 'R10', 'E1_matched'), ('R10', 'R1', 'E1_matched'),
    ('R7', 'R4', 'E2'), ('R8', 'R5', 'E2'),
    ('R11', 'R4', 'E2'), ('R11', 'R5', 'E2'),
    ('R11', 'R12', 'E2'), ('R12', 'R6', 'E2'),
]


def standardized(table, calibration):
    x = np.asarray(table, dtype=np.float64)
    mean = x[calibration].mean(0)
    std = x[calibration].std(0, ddof=0)
    constant = std < 1e-12
    scale = np.where(constant, 1., std)
    z = (x - mean) / scale
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite standardized inputs')
    return z.astype(np.float32), dict(mean=mean.tolist(), std=std.tolist(),
        scale=scale.tolist(), constant_columns=constant.tolist(), ddof=0,
        fit_split='calibration', zero_variance_rule='scale=1; no clipping')


def build_design(base_tables, pools, p, alpha, shuffle_seed):
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be positive and finite')
    tables = {k: np.array(v, dtype=np.float64, copy=True) for k, v in base_tables.items()}
    tables['E2_scaled'] = alpha * tables['E2']
    if not np.isfinite(tables['E2_scaled']).all() or tables['E2_scaled'].max() >= 1 or tables['E2_scaled'].min() <= 0:
        raise ValueError('Scaled probabilities must be strictly inside (0,1); clipping is forbidden')
    cal = pools['calibration']
    # Uniform calibration users and catalog items, never on-policy visited states.
    marginal = np.asarray(p[cal], dtype=np.float64).mean(1)
    reference = lambda t: float(np.mean(np.sum(marginal * t[cal], axis=1)))
    source = reference(tables['E1'])
    target = reference(tables['E2_scaled'])
    if source <= 0:
        raise ValueError('Cannot density-match a zero questionnaire reference rate')
    coefficient = target / source
    tables['E1_matched'] = coefficient * tables['E1']
    if not np.isfinite(tables['E1_matched']).all() or tables['E1_matched'].min() < 0 or tables['E1_matched'].max() > 1:
        raise ValueError('Matched questionnaire is not a probability table; clipping is forbidden')
    if not np.isclose(reference(tables['E1_matched']), target, atol=1e-12, rtol=0):
        raise ValueError('Calibration density match failed')
    inputs, mapping = profile_inputs(tables, pools, shuffle_seed)
    z, zaudit = standardized(tables['E2'], cal)
    for arm, (env, mode) in NEW_ARMS.items():
        if mode == 'zero':
            inputs[arm] = np.zeros_like(z)
        else:
            source_table = z if mode.startswith('standardized') else tables[env]
            inputs[arm] = source_table[mapping if mode.endswith('shuffle') else np.arange(len(z))].astype(np.float32)
    audit = dict(alpha=float(alpha), assumed_constant_exposure=1 / alpha,
        interpretation='Sensitivity under a constant exposure assumption, not an identified exposure correction',
        calibration_reference={k: reference(v) for k, v in tables.items()},
        matched_coefficient=coefficient, matching_measure='uniform calibration users x all catalog items, frozen B per seed',
        standardization=zaudit, cross_evaluation_input='retain training profile, including its training standardization',
        no_probability_clipping=True)
    return tables, inputs, mapping, audit
