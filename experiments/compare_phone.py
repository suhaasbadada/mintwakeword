"""Compare paired replays; evaluate the earliest wake with a fixed 600 ms cooldown."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from mintwakeword.benchmark import match


def fuse(first, second):
    accepted = []
    for emitted in sorted([*first, *second]):
        if not accepted or round((emitted - accepted[-1]) * 16000) >= 9600:
            accepted.append(emitted)
    return accepted


def compare(baseline, candidate):
    if baseline["phrase"] != candidate["phrase"] or baseline["split"] != candidate["split"]:
        raise ValueError("paired reports must use the same phrase and split")
    if baseline["checkpoint"] != "gigaspeech" or candidate["checkpoint"] not in ("phone8", "phone16"):
        raise ValueError("expected GigaSpeech followed by a phone checkpoint")
    counts = Counter()
    leads = []
    baseline_delays = []
    fused_delays = []
    window = [baseline["early_s"], baseline["late_s"]]
    if window != [candidate["early_s"], candidate["late_s"]]:
        raise ValueError("different benchmark matching windows")
    for left, right in zip(baseline["recordings"], candidate["recordings"], strict=True):
        for field in ("split_row", "kind", "duration_s", "ends_s"):
            if left[field] != right[field]:
                raise ValueError(f"paired clip metadata differs: {field}")
        ends = left["ends_s"]
        fused = fuse(left["emitted_s"], right["emitted_s"])
        if left["kind"] == "positive":
            if len(ends) != 1:
                raise ValueError("paired latency requires one target per positive clip")
            before = match(ends, left["emitted_s"], *window)
            after = match(ends, fused, *window)
            counts["targets"] += len(ends)
            counts["baseline_hits"] += len(before)
            counts["candidate_hits"] += len(match(ends, right["emitted_s"], *window))
            counts["fused_hits"] += len(after)
            counts["fused_unmatched"] += len(fused) - len(after)
            counts["rescued"] += len(after) if not before else 0
            counts["lost"] += len(before) if not after else 0
            baseline_delays.extend(before)
            fused_delays.extend(after)
            if before and after:
                leads.append(round(1000 * (before[0] - after[0])))
        elif left["kind"] == "near_miss":
            counts["control_clips"] += 1
            counts["baseline_control_accepts"] += bool(left["emitted_s"])
            counts["fused_control_accepts"] += bool(fused)
        else:
            counts["fused_background_events"] += len(fused)

    def p95_ms(delays):
        return round(1000 * sorted(delays)[math.ceil(0.95 * len(delays)) - 1]) if delays else None

    return dict(counts, phrase=candidate.get("phrase"),
                baseline_p95_ms=p95_ms(baseline_delays), fused_p95_ms=p95_ms(fused_delays),
                shared_earlier=sum(lead > 0 for lead in leads), shared_hits=len(leads),
                shared_median_lead_ms=median(leads) if leads else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.baseline.read_text()),
                             json.loads(args.candidate.read_text()))))


if __name__ == "__main__":
    main()
