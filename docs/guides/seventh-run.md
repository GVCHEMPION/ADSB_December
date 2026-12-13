# Воспроизведение экспериментов №7

Код сетки: `91e9e35`, ветка `dev_v8_stronger_encoder`. Протокол
`seventh-plan.md` входит в хеши кэша. Время остановки относится к
первому запуску. Повторять в отдельной копии с теми же локальными
данными, моделями, разметкой и артефактами до v6 включительно.
Скопировать также `artifacts/encoder_sweep/{vertical_four,multi_5_stack,rosberta}`.
Оставить свободными имена `artifacts/seven` и `artifacts/encoder_sweep/seven_*`.
Исторические ответы и исходные артефакты не перезаписывать.

Среда: Windows, Python 3.11.9, torch 2.10.0+cu126, CUDA 12.6, numpy 2.4.2,
scipy 1.17.1, scikit-learn 1.9.1, catboost 1.2.10, transformers 4.57.6,
tokenizers 0.22.2. Применяется существующая `.venv`. Повтор на другом
GPU или в другой версии библиотек может отличаться численно.

| Вход | SHA-256 |
|---|---|
| train.csv | `5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70` |
| seventh-plan.md | `e421a12ea9920b1959454d7be08d0826a8602b0acfd411f40196fed613f8eea4` |
| verify_all/decision_audit.json | `6b8a0a93cbe04d16f8ab4d1b22e38922722cedf0c0300038d007c8e8e40ed438` |
| submission_v6_verify_all/answer.csv | `c8ec65ba0e813d1fa7969aa8ef27ecd5996661daa6be7d7a95139c42b6fb16e8` |

PowerShell из корня проекта. Сначала в каждом терминале:

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='3'
$env:MKL_NUM_THREADS='3'
$env:OPENBLAS_NUM_THREADS='1'
$py='.venv\Scripts\python.exe'
```

Последовательные GPU-задачи:

```powershell
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
& $py -u seven_gpu.py hard plain
& $py -u seven_stack.py ros
& $py -u seven_gpu.py seed
```

CPU-задачи. `cpu` не зависит от GPU. `hard` требует оба варианта
дообучения. `seed_stack` использует векторы из `ros` и оценки `seed`.

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -m unittest test_seven -q
& $py -u seven_eval.py cpu
& $py -u seven_eval.py hard
& $py -u seven_eval.py seed
& $py -u seven_stack.py seed_stack
```

При ненулевом коде выхода остановить зависимые этапы. Для каждой
завершённой модели основной результат — `artifacts/encoder_sweep/seven_<имя>/vs_v6.json`.
Сравнение в `report.json` и в строке `POOLED` использует исторический v5.
Для допуска использовать только `vs_v6.json` и строку `V6`.
Сопоставить результаты по точным текстам `fold_0.json` … `fold_4.json`,
счётчикам T/P/C и порогам. История обучения содержит расход памяти,
поэтому хеш всего GPU-кэша может отличаться при совпадении оценок.

Дополнительная диагностика `& $py seven_stability.py context context_all agree geo`.
Имена завершённых вариантов передаются без `seven_`. Только train OOF.
Сценарии доли эталонных цен Services 8%, 10%, 13% сохраняют условные
частоты исходов при наличии/отсутствии цены. Число кандидатов учитывает
повторные упоминания. Диагностика не меняет прогнозы и критерии отбора.
Разбор [расхождения с платформой](../results/platform-gap.md) выполняется отдельно.

Дополнительные CPU-проверки по `experiment-plan.md`:

```powershell
& $py seven_gray.py
& $py seven_robust.py
& $py seven_stability.py gray gray_pool robust prior
```

Судья на локальной LLM. Контейнер `adsb-llm-pilot` (llama.cpp, Qwen3.5-4B
Q4_K_M), порт 127.0.0.1:8087, ключ из `artifacts/llm_setup/server_api_key.txt`.
Ключ передаётся через `ADSB_LLM_API_KEY_FILE`. Модель, схема, seed 731
и число потоков зафиксированы в `seven_judge.py`.

```powershell
$env:ADSB_LLM_API_KEY_FILE=(Resolve-Path 'artifacts/llm_setup/server_api_key.txt').Path
& $py seven_judge.py --limit 12 --workers 4
Rename-Item artifacts/seven_judge/judge_12.json pilot_12.json
& $py seven_judge.py --limit 0 --workers 6
& $py seven_llm.py
```

Пилот на 12 строках сохраняется как `artifacts/seven_judge/pilot_12.json`,
полный прогон — `judge_2828.json` на 2828 диалогах Services с кандидатами.
Повтор требует нового каталога: `seven_llm.py` отказывается работать
при двух файлах `judge_*.json` и при существующих каталогах результатов.
