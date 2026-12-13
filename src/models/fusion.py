import math

EPSILON = 1e-6
MODES = ("probability", "logit")


def _checked(scores):
    values = []
    for score in scores:
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"invalid score: {score!r}")
        value = float(score)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"score out of range: {value!r}")
        values.append(value)
    return values


def _logit(probability):
    probability = min(max(probability, EPSILON), 1.0 - EPSILON)
    return math.log(probability / (1.0 - probability))


def _sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def blend_scores(baseline_scores, encoder_scores, mode):
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode!r}")
    if baseline_scores is None or encoder_scores is None:
        raise ValueError("scores must not be None")
    baseline = _checked(baseline_scores)
    encoder = _checked(encoder_scores)
    if len(baseline) != len(encoder):
        raise ValueError("score lists must have equal length")
    if mode == "probability":
        return [0.5 * (p + q) for p, q in zip(baseline, encoder)]
    return [_sigmoid(0.5 * (_logit(p) + _logit(q))) for p, q in zip(baseline, encoder)]
