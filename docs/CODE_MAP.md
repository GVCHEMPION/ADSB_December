# Карта кода

Скрипты лежат в корне: они импортируют друг друга по имени, а прошлые
артефакты связывают их содержимое хешами. Перенос в подпапки меняет
эти связи, поэтому группировка держится в этом каталоге, а не на диске.

## Базовая модель

- `baseline.py`
- `candidates.py`
- `refusal.py`
- `round2.py`
- `validate_submission.py`

## BGE-M3 и энкодеры

- `bge_encoder.py`
- `bge_final.py`
- `bge_final_fit.py`
- `bge_setup.py`
- `bge_signal_trial.py`
- `bge_signals.py`
- `bge_smoke.py`
- `bge_trial.py`
- `sweep_encoder.py`

## Boosting и отказ

- `boosting_trial.py`
- `cb_crossfit.py`
- `cb_crossfit_trial.py`
- `chain_crossfit.py`
- `chain_crossfit_trial.py`
- `chain_final.py`
- `cheap_head_trial.py`
- `cheap_heads.py`
- `cue_features.py`
- `cue_trial.py`
- `decision_trial.py`
- `fusion.py`
- `fusion_trial.py`
- `listwise_encoder.py`
- `listwise_trial.py`
- `reserve_common.py`
- `semantic_features.py`
- `semantic_head.py`
- `semantic_head_trial.py`

## Мультиэнкодерный ансамбль

- `encoder.py`
- `encoder_trial.py`
- `extra_models.py`
- `frida_adapter.py`
- `multi_encoder.py`
- `sweep_audit.py`
- `sweep_body.py`
- `sweep_models.py`
- `sweep_trial.py`

## LLM-ветки

- `fewshot.py`
- `llm_ablation.py`
- `llm_extraction.py`
- `llm_final.py`
- `llm_final_annotations.py`
- `llm_pilot.py`
- `llm_rewriting.py`
- `llm_rewriting_trial.py`
- `llm_stack.py`
- `llm_stack_trial.py`

## v5 и v6

- `price_pair.py`
- `service_augment.py`
- `service_intent.py`
- `service_pairs.py`
- `service_roles.py`
- `service_verify.py`
- `sixth_candidate.py`
- `sixth_check.py`
- `sixth_fit.py`
- `sixth_val_recovery.py`
- `v5_final.py`
- `v5_odds.py`
- `v5_odds_release.py`
- `v5_pool.py`
- `v5_screen.py`
- `v5_stability.py`
- `vertical_experts.py`
- `vertical_stack.py`

## Седьмая попытка

- `seven_bargain.py`
- `seven_blend.py`
- `seven_candidate.py`
- `seven_counteroffer.py`
- `seven_eval.py`
- `seven_final.py`
- `seven_fit.py`
- `seven_gpu.py`
- `seven_gray.py`
- `seven_head.py`
- `seven_intent.py`
- `seven_joint.py`
- `seven_judge.py`
- `seven_llm.py`
- `seven_math.py`
- `seven_overlay.py`
- `seven_raise.py`
- `seven_raise_candidate.py`
- `seven_risk.py`
- `seven_risk_candidate.py`
- `seven_robust.py`
- `seven_roles.py`
- `seven_sensitivity.py`
- `seven_short.py`
- `seven_span_judge.py`
- `seven_stability.py`
- `seven_stack.py`
- `seven_support.py`
- `seven_union.py`

## Утилиты

- `check_no_comments.py`
- `pause_control.py`
- `platform_gap.py`
- `timeline.py`
- `timeline_trial.py`

## Прочее

- `expected_f1.py`
- `nested_base.py`
- `nested_trial.py`
- `rewriting.py`
- `rewriting_trial.py`
- `robust_threshold_trial.py`
- `structural_features.py`
- `sweep_gpu.py`
- `sweep_rewrite.py`
- `template_neighbors.py`
- `verify_all.py`
- `weighting_trial.py`

## Тесты

73 файлов `test_*.py`. Запуск:

```powershell
python -m unittest discover -q
```
