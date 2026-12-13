# Карта кода

Скрипты сгруппированы по слоям в `src/`. Каждый слой лежит в `sys.path`,
поэтому модули импортируют друг друга по короткому имени. Запуск из корня
:

```powershell
python -m src.<слой>.<модуль>
```

Тесты: `python -m unittest discover -s tests -t . -q`.

## src/__pycache__


## src/core

- `baseline`
- `candidates`
- `check_no_comments`
- `refusal`
- `round2`
- `validate_submission`

## src/encoders

- `bge_encoder`
- `bge_final`
- `bge_final_fit`
- `bge_setup`
- `bge_signal_trial`
- `bge_smoke`
- `bge_trial`
- `encoder`
- `encoder_trial`
- `extra_models`
- `frida_adapter`
- `multi_encoder`
- `sweep_encoder`
- `sweep_models`

## src/features

- `bge_signals`
- `cue_features`
- `reserve_common`
- `semantic_features`
- `structural_features`

## src/llm

- `fewshot`
- `llm_ablation`
- `llm_extraction`
- `llm_final`
- `llm_final_annotations`
- `llm_pilot`
- `llm_rewriting`
- `llm_rewriting_trial`
- `llm_stack`
- `llm_stack_trial`
- `rewriting`
- `rewriting_trial`

## src/models

- `boosting_trial`
- `cb_crossfit`
- `cb_crossfit_trial`
- `chain_crossfit`
- `chain_crossfit_trial`
- `chain_final`
- `cheap_head_trial`
- `cheap_heads`
- `cue_trial`
- `decision_trial`
- `expected_f1`
- `fusion`
- `fusion_trial`
- `listwise_encoder`
- `listwise_trial`
- `nested_base`
- `nested_trial`
- `robust_threshold_trial`
- `semantic_head`
- `semantic_head_trial`
- `template_neighbors`
- `verify_all`
- `weighting_trial`

## src/pipeline

- `price_pair`
- `service_augment`
- `service_intent`
- `service_pairs`
- `service_roles`
- `service_verify`
- `sweep_audit`
- `sweep_body`
- `sweep_gpu`
- `sweep_rewrite`
- `sweep_trial`
- `vertical_experts`
- `vertical_stack`

## src/stages

- `seven_bargain`
- `seven_blend`
- `seven_candidate`
- `seven_counteroffer`
- `seven_eval`
- `seven_final`
- `seven_fit`
- `seven_gpu`
- `seven_gray`
- `seven_head`
- `seven_intent`
- `seven_joint`
- `seven_judge`
- `seven_llm`
- `seven_math`
- `seven_overlay`
- `seven_raise`
- `seven_raise_candidate`
- `seven_risk`
- `seven_risk_candidate`
- `seven_robust`
- `seven_roles`
- `seven_sensitivity`
- `seven_short`
- `seven_span_judge`
- `seven_stability`
- `seven_stack`
- `seven_support`
- `seven_union`
- `sixth_candidate`
- `sixth_check`
- `sixth_fit`
- `sixth_val_recovery`
- `v5_final`
- `v5_odds`
- `v5_odds_release`
- `v5_pool`
- `v5_screen`
- `v5_stability`

## src/tools

- `pause_control`
- `platform_gap`
- `timeline`
- `timeline_trial`
