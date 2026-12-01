"""Exact CTC alignment scores for an already selected candidate audio window."""

import operator
from collections import deque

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
    return any_occurrence_log_odds(log_probs, (labels,), blank=blank)


def any_occurrence_log_odds(log_probs, variants, *, blank=0):
    """Log odds that at least one complete pronunciation occurs, without double counting."""
    log_probs, _, blank = _inputs(log_probs, (), blank)
    stream = OccurrenceStream(variants, vocab_size=log_probs.shape[1], blank=blank)
    return stream.feed(log_probs)


def _compile(variants, vocab):

    edges, terminal = [{}], [False]
    for variant in variants:
        state = 0
        for token in variant:
            if token not in edges[state]:
                edges[state][token] = len(edges)
                edges.append({})
                terminal.append(False)
            state = edges[state][token]
        terminal[state] = True

    # Aho–Corasick tracks shared prefixes and suffixes in the collapsed output.
    size = len(edges)
    failure = [0] * size
    transitions = np.zeros((size, vocab), dtype=int)
    queue = deque([0])
    while queue:
        state = queue.popleft()
        if state:
            transitions[state] = transitions[failure[state]]
            terminal[state] |= terminal[failure[state]]
        for token, child in edges[state].items():
            failure[child] = transitions[failure[state], token] if state else 0
            transitions[state, token] = child
            queue.append(child)

    return transitions, np.asarray(terminal)


class OccurrenceStream:
    """Exact incremental pronunciation-union scorer over one bounded candidate window.

    Feed sequential acoustic log-probability frames; reset at the next window.
    The statistic accumulates over the window, not over an always-on session.
    """

    def __init__(self, variants, *, vocab_size, blank=0):
        self.vocab_size = operator.index(vocab_size)
        blank = operator.index(blank)
        if not 0 <= blank < self.vocab_size:
            raise ValueError("invalid blank ID")
        variants = tuple(tuple(map(operator.index, variant)) for variant in variants)
        if not variants or any(not variant for variant in variants):
            raise ValueError("expected one or more nonempty pronunciations")
        labels = sorted({token for variant in variants for token in variant})
        if any(token == blank or not 0 <= token < self.vocab_size for token in labels):
            raise ValueError("invalid target token ID")

        # A collapsed non-target token always sends the automaton to its root.
        # Repeats of non-target tokens also stay at root, so their acoustic mass
        # can share one column without changing the probability of any match.
        self._columns = [blank, *labels]
        self._filler = np.flatnonzero(~np.isin(np.arange(self.vocab_size), self._columns))
        ids = {token: i for i, token in enumerate(self._columns)}
        width = len(self._columns) + bool(self._filler.size)
        transitions, terminal = _compile([tuple(ids[t] for t in v) for v in variants], width)
        tokens = np.broadcast_to(np.arange(width), transitions.shape)
        self._completes = terminal[transitions] & (tokens != 0)
        self._advance = (tokens != 0) & ~self._completes
        self._dest = (transitions[self._advance], tokens[self._advance])
        self._shape = transitions.shape
        self.reset()

    def reset(self):
        self._active = np.full(self._shape, -np.inf)
        self._active[0, 0] = 0.0
        self._hit = -np.inf

    def feed(self, log_probs):
        log_probs = np.asarray(log_probs, dtype=np.float64)
        if (log_probs.ndim != 2 or log_probs.shape[1] != self.vocab_size
                or np.any(np.isnan(log_probs)) or np.any(log_probs > 0)
                or np.any(np.all(np.isneginf(log_probs), axis=1))):
            raise ValueError("expected frame-by-token log probabilities with nonzero mass per frame")
        frames = log_probs[:, self._columns]
        if self._filler.size:
            frames = np.column_stack((frames, np.logaddexp.reduce(log_probs[:, self._filler], axis=1)))
        active, hit = self._active, self._hit
        for frame in frames:
            left = np.logaddexp.accumulate(active, axis=1)
            right = np.logaddexp.accumulate(active[:, ::-1], axis=1)[:, ::-1]
            other = np.full_like(active, -np.inf)
            other[:, 1:] = left[:, :-1]
            other[:, :-1] = np.logaddexp(other[:, :-1], right[:, 1:])
            changed = other + frame
            hit = np.logaddexp(hit + np.logaddexp.reduce(frame),
                              np.logaddexp.reduce(changed[self._completes]))
            current = active + frame
            current[:, 0] = left[:, -1] + frame[0]
            np.logaddexp.at(current, self._dest, changed[self._advance])
            active = current
        self._active, self._hit = active, hit
        return float(hit - np.logaddexp.reduce(active.ravel()))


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
