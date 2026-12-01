"""Exact CTC alignment scores for an already selected candidate audio window."""

import operator

import numpy as np


def _inputs(log_probs, labels, blank):
    log_probs = np.asarray(log_probs, dtype=np.float64)
    labels = tuple(map(operator.index, labels))
    blank = operator.index(blank)
    if (log_probs.ndim != 2 or not 0 <= blank < log_probs.shape[1]
            or np.any(np.isnan(log_probs)) or np.any(log_probs > 0)):
        raise ValueError("expected frame-by-token log probabilities and a valid blank ID")
    if any(token == blank or not 0 <= token < log_probs.shape[1] for token in labels):
        raise ValueError("invalid target token ID")
    return log_probs, labels, blank


def score(log_probs, labels, *, blank=0):
    """Return log probability that the entire collapsed CTC path equals labels."""
    log_probs, labels, blank = _inputs(log_probs, labels, blank)

    states = np.full(2 * len(labels) + 1, blank, dtype=int)
    states[1::2] = labels
    # Skipping a blank is legal only between two different nonblank labels.
    skip = (states[2:] != blank) & (states[2:] != states[:-2])
    prev = np.full(len(states), -np.inf)
    prev[0] = 0.0
    for frame in log_probs:
        current = prev.copy()
        current[1:] = np.logaddexp(current[1:], prev[:-1])
        current[2:] = np.logaddexp(current[2:], np.where(skip, prev[:-2], -np.inf))
        prev = current + frame[states]
    return float(np.logaddexp(prev[-1], prev[-2]) if labels else prev[0])


def occurrence_log_odds(log_probs, labels, *, blank=0):
    """Compare CTC paths containing labels to all paths without them.

    Arbitrary phones may precede or follow the phrase. The odds depend on
    window duration and are not calibrated wake confidence.
    """
    log_probs, labels, blank = _inputs(log_probs, labels, blank)
    if not labels:
        raise ValueError("expected a nonempty target")
    size, vocab = len(labels), log_probs.shape[1]
    # Track the longest target prefix at the end of the collapsed output.
    failure = [0] * size
    for i in range(1, size):
        k = failure[i - 1]
        while k and labels[k] != labels[i]:
            k = failure[k - 1]
        failure[i] = k + (labels[k] == labels[i])
    transitions = np.zeros((size, vocab), dtype=int)
    for k, label in enumerate(labels):
        if k:
            transitions[k] = transitions[failure[k - 1]]
        transitions[k, label] = k + 1

    tokens = np.broadcast_to(np.arange(vocab), transitions.shape)
    advance = (tokens != blank) & (transitions < size)
    completes = transitions == size
    dest = (transitions[advance], tokens[advance])
    # The second axis remembers the previous frame token, not the last
    # collapsed token: a blank allows the next repeated phone to advance.
    active = np.full((size, vocab), -np.inf)
    active[0, blank] = 0.0
    hit = -np.inf
    for frame in log_probs:
        left = np.logaddexp.accumulate(active, axis=1)
        right = np.logaddexp.accumulate(active[:, ::-1], axis=1)[:, ::-1]
        other = np.full_like(active, -np.inf)
        other[:, 1:] = left[:, :-1]
        other[:, :-1] = np.logaddexp(other[:, :-1], right[:, 1:])
        changed = other + frame
        hit = np.logaddexp(hit + np.logaddexp.reduce(frame),
                          np.logaddexp.reduce(changed[completes]))
        current = active + frame
        current[:, blank] = left[:, -1] + frame[blank]
        np.logaddexp.at(current, dest, changed[advance])
        active = current
    miss = np.logaddexp.reduce(active.ravel())
    if hit == miss == -np.inf:
        raise ValueError("audio has no path with nonzero probability")
    return float(hit - miss)


def competitor_margin(log_probs, target, alternatives, *, blank=0):
    """Log probability margin over the strongest explicitly listed alternative.

    This is not a confidence score or a comparison against arbitrary speech.
    An impossible target is never a candidate for acceptance.
    """
    target = tuple(target)
    alternatives = {tuple(alt) for alt in alternatives}
    if not alternatives or target in alternatives:
        raise ValueError("require alternatives acoustically distinct from the target")
    target_score = score(log_probs, target, blank=blank)
    rival_score = max(score(log_probs, alt, blank=blank) for alt in alternatives)
    if target_score == -np.inf:
        return -np.inf
    return target_score - rival_score
