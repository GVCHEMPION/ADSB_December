from boosting_trial import MODELS, candidate_labels, fit_predict, load_score_cache
from cb_crossfit import crossfit_oof, row_folds
from chain_crossfit import SEED as CHAIN_SEED, chain_fold
from decision_trial import decision_texts
from llm_stack import LLM_DIM, matrix as extended_matrix
from llm_stack_trial import checked_scores, load_llm_cache
from refusal import make_records, reject_scores
from round2 import metrics
from timeline_trial import validate_encoder_cache


def run_body(cal, ev, cal_matrix, ev_matrix, booster="catboost"):
    if booster not in MODELS:
        raise ValueError(f"Unknown booster: {booster}")
    calibration_groups = {row["group"] for row in cal.rows}
    evaluation_groups = {row["group"] for row in ev.rows}
    if not calibration_groups or not evaluation_groups:
        raise ValueError("Calibration or evaluation rows are empty")
    if calibration_groups & evaluation_groups:
        raise ValueError("Calibration and evaluation groups overlap")
    if len(cal_matrix) != len(cal.candidates):
        raise ValueError("Calibration feature and candidate counts differ")
    if len(ev_matrix) != len(ev.candidates):
        raise ValueError("Evaluation feature and candidate counts differ")
    holdouts = row_folds(cal.rows)
    body_scores, _ = crossfit_oof(
        cal_matrix, candidate_labels(cal), cal, holdouts, model=booster)
    result = chain_fold(
        cal, cal_matrix, body_scores, holdouts, seed=CHAIN_SEED, model=booster)
    _, evaluation_body = fit_predict(
        booster, cal_matrix, candidate_labels(cal), ev_matrix)
    evaluation_records = make_records(ev, evaluation_body)
    evaluation_probabilities = reject_scores(result["full_head"], evaluation_records)
    texts = decision_texts(evaluation_records, evaluation_probabilities, result["thresholds"])
    if len(body_scores) != len(cal.candidates):
        raise ValueError("Body out-of-fold score count differs")
    if len(result["row_probabilities"]) != len(cal.rows):
        raise ValueError("Body row probability count differs")
    if len(evaluation_records) != len(ev.rows) or len(texts) != len(ev.rows):
        raise ValueError("Evaluation record or text count differs")
    return {
        "records": evaluation_records,
        "texts": texts,
        "metrics": metrics(evaluation_records, texts),
        "thresholds": result["thresholds"],
        "body": evaluation_body,
        "probabilities": evaluation_probabilities,
        "oof": body_scores,
        "row_probabilities": result["row_probabilities"],
    }


def matrices(fold, cal, ev, cal_probs, ev_probs, annotations):
    cached = load_score_cache()[fold]
    payload = load_llm_cache()[fold]
    scores = checked_scores(fold, cal, ev, cached, payload)
    validate_encoder_cache(fold, cal, ev, cached)
    calibration_matrix = extended_matrix(
        cal, scores["calibration_base"], scores["calibration_legacy"], cal_probs, annotations)
    evaluation_matrix = extended_matrix(
        ev, scores["evaluation_base"], scores["evaluation_legacy"], ev_probs, annotations)
    if calibration_matrix.shape[1] != LLM_DIM or evaluation_matrix.shape[1] != LLM_DIM:
        raise ValueError("Extended feature width differs")
    return calibration_matrix, evaluation_matrix
