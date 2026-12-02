"""Small, fixed rate-perturbation bank for offline phoneme replay."""

import numpy as np


# Fixed before evaluation. Resampling changes pitch and duration together;
# it probes acoustic stability, not independent speaking-rate effects.
RATE_RATIOS = (0.9, 1.1)


def resample_at_rate(samples, ratio):
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(ratio) or ratio <= 0:
        raise ValueError('expected a mono clip and positive finite rate')
    positions = np.arange(0, len(samples), ratio)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
