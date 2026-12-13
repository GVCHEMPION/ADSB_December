# Сравнение трёх бустингов с отправкой v2

## Границы эксперимента

Сравниваются CatBoost, LightGBM и XGBoost. Для каждого заранее задаются
два набора признаков: структурные признаки кандидатов и те же признаки
с добавлением оценок sparse-модели и tiny-BERT. Всего шесть конфигураций.
Подбор большой сетки параметров, новые энкодеры и LLM исключены.

Текущий ориентир: `probability_all`, CV macro-F1 0.8179066987,
val macro-F1 0.8063737379, подтверждённый результат платформы 0.80073.
Первые две отправки сохраняются неизменными.

Существующие оценки кандидатов находятся в
`artifacts/fusion/fold_*/score_vectors.json`. Они получены моделями,
обученными на fit-части соответствующего внешнего группового разбиения.
Обучение бустинга на этих оценках допускается только на calibration-части.
Внешняя evaluation-часть остаётся закрытой до оценки конфигураций.
Пороги подбираются на отдельной групповой части calibration.
Calibration делится пополам по группам с солью `boosting-calfit-v1:`.
Все шесть бустингов обучаются примерно на 10% очищенного train,
ещё примерно 10% используются для порогов.
Такой пилот ограничивает обучающую выборку бустингов; проигрыш пилота
не исключает пользу полноценного вложенного OOF-обучения.

Фиксированные параметры: 300 деревьев, learning rate 0.05, seed 2841,
CPU с четырьмя потоками. Глубина CatBoost и XGBoost — 4,
LightGBM использует 15 листьев. Подбор параметров и early stopping исключены.
В набор stacked входят оценки двух моделей, их среднее и расхождение,
ранги и отрыв от кандидатов с другой исходной строкой.
Структурный набор включает числовые отношения, позиции и повторы,
признаки исходного написания, вертикаль и существующие семантические признаки.

Перед использованием кэша проверяются исходные manifest, хеши данных,
кода и checkpoints, порядок строк, исходные координаты кандидатов,
длины векторов и воспроизведение сохранённых прогнозов v2.
Позиционные векторы кэша не содержат собственных подписей кандидатов.
Изменение генерации кандидатов требует пересчёта оценок.

В отчёте нужны историческая v2 с прежней калибровкой и контрольная v2
с порогами на той же части, которая доступна бустингам.
Основной допуск — положительная нижняя граница парного группового
99%-интервала прироста относительно исторической v2.
После CV фиксируется один победитель. Затем допускается одна оценка val:
macro-F1 выше 0.8063737379, снижение любой категории максимум 0.02.
Val уже использовалась в исследовании; независимость всей серии не заявляется.
Автоматическая загрузка на платформу исключена.

## Согласованное окружение

Окружение: Windows x64, CPython 3.11.9, локальная `.venv`, установка через uv.
Проверка разрешения зависимостей без установки завершилась с exit 0.
Лог: `artifacts/boosting_setup/dry_run.log`.

| Пакет | Версия | Назначение | Официальный проект | Реестр |
|---|---|---|---|---|
| catboost | 1.2.10 | Первый бустинг | https://github.com/catboost/catboost | https://pypi.org/project/catboost/1.2.10/ |
| lightgbm | 4.7.0 | Второй бустинг | https://github.com/lightgbm-org/LightGBM | https://pypi.org/project/lightgbm/4.7.0/ |
| xgboost | 3.2.0 | Третий бустинг | https://github.com/dmlc/xgboost | https://pypi.org/project/xgboost/3.2.0/ |
| scikit-learn | 1.9.1 | Интерфейсы классификаторов | https://github.com/scikit-learn/scikit-learn | https://pypi.org/project/scikit-learn/1.9.1/ |

Новые транзитивные зависимости:

| Пакет | Версия | Официальный проект | Реестр |
|---|---|---|---|
| scipy | 1.17.1 | https://github.com/scipy/scipy | https://pypi.org/project/scipy/1.17.1/ |
| pandas | 3.1.2 | https://github.com/pandas-dev/pandas | https://pypi.org/project/pandas/3.1.2/ |
| matplotlib | 3.11.2 | https://github.com/matplotlib/matplotlib | https://pypi.org/project/matplotlib/3.11.2/ |
| contourpy | 1.3.3 | https://github.com/contourpy/contourpy | https://pypi.org/project/contourpy/1.3.3/ |
| kiwisolver | 1.5.1 | https://github.com/nucleic/kiwi | https://pypi.org/project/kiwisolver/1.5.1/ |
| fonttools | 4.69.1 | https://github.com/fonttools/fonttools | https://pypi.org/project/fonttools/4.69.1/ |
| cycler | 0.12.1 | https://github.com/matplotlib/cycler | https://pypi.org/project/cycler/0.12.1/ |
| pyparsing | 3.3.3 | https://github.com/pyparsing/pyparsing | https://pypi.org/project/pyparsing/3.3.3/ |
| python-dateutil | 4.0.0 | https://github.com/dateutil/dateutil | https://pypi.org/project/python-dateutil/4.0.0/ |
| tzdata | 2026.6 | https://github.com/python/tzdata | https://pypi.org/project/tzdata/2026.6/ |
| plotly | 7.2.0 | https://github.com/plotly/plotly.py | https://pypi.org/project/plotly/7.2.0/ |
| narwhals | 2.31.0 | https://github.com/narwhals-dev/narwhals | https://pypi.org/project/narwhals/2.31.0/ |
| graphviz | 0.21 | https://github.com/xflr6/graphviz | https://pypi.org/project/graphviz/0.21/ |
| six | 1.17.0 | https://github.com/benjaminp/six | https://pypi.org/project/six/1.17.0/ |
| joblib | 1.6.0 | https://github.com/joblib/joblib | https://pypi.org/project/joblib/1.6.0/ |
| cloudpickle | 3.1.3 | https://github.com/cloudpipe/cloudpickle | https://pypi.org/project/cloudpickle/3.1.3/ |
| threadpoolctl | 3.8.0 | https://github.com/joblib/threadpoolctl | https://pypi.org/project/threadpoolctl/3.8.0/ |

Уже установленные NumPy 2.4.2, Pillow 10.4.0 и packaging 24.1 закреплены
без обновления. uv показывает их в плане разрешения зависимостей;
при установке унаследованные пакеты исключены из списка локальных wheels.

Разрешены только готовые wheels; сборка из исходников исключена.
Бустинги и часть зависимостей содержат нативный код.
Перед установкой проверены все 21 wheel: SHA-256 совпали с PyPI,
встроенные `.data/scripts/`, startup `.pth` и файлы с `postinstall`
в имени не обнаружены. Это ограниченная структурная проверка архивов;
она не доказывает безопасность всего нативного и Python-кода.
Fonttools объявляет команды `fonttools`, `pyftmerge`, `pyftsubset`, `ttx`;
Plotly объявляет `plotly_get_chrome`. Эти команды не запускались.
Pandas объявляет backend для построения графиков.
Полный перечень: `artifacts/boosting_setup/wheel_audit.json`.

После отдельного запроса пользователь разрешил установку:
«Давай так, если какая-то либа нужна, то ставь».
Установлены только 21 недостающий пакет из проверенных локальных wheels,
через `uv pip install --no-deps`. Унаследованные NumPy, Pillow и packaging
не переустанавливались. Проверены все 24 закреплённые версии.

Доказательства, все exit 0:

- `artifacts/boosting_setup/download.log`: загрузка готовых wheels;
- `artifacts/boosting_setup/wheel_audit.log`: сверка хешей и проверка архивов;
- `artifacts/boosting_setup/install.log`: установка 21 пакета;
- `artifacts/boosting_setup/smoke.log`: реальные fit и predict_proba трёх моделей;
- `artifacts/boosting_setup/pip_check.log`: зависимости согласованы.

Результаты синтетического smoke-теста: CatBoost accuracy 0.9875,
LightGBM 1.0, XGBoost 1.0. Эти числа подтверждают работоспособность окружения,
качество извлечения цен они не измеряют.
Версии, разрешение пользователя и неизменные хеши первых двух отправок:
`artifacts/boosting_setup/environment.json`.
Полный список закреплён в `requirements-boosting.txt`.

## Команда CV

```powershell
.venv\Scripts\python.exe src.models.boosting_trial
```

Результаты записываются в `artifacts/boosting/`.
Повторное использование начатого или завершённого каталога запрещено.
Команда выполняет только CV; val, test и новую отправку она не создаёт.
Проверка исторического кэша до обучения воспроизвела macro-F1
0.8179066986694556. Контроль с сокращённой калибровкой получил
0.8130954208798374. Лог: `artifacts/boosting_setup/preflight.log`, exit 0.
После сведения реализации и исправления агрегации прошли все 158 тестов,
проверка отсутствия комментариев и `git diff --check`.
Лог тестов: `artifacts/boosting_setup/tests.log`, exit 0.

## Результат пилота

Все шесть конфигураций завершили пять внешних групповых разбиений.
Оценены 19 859 очищенных диалогов. Прогон завершился с exit 0,
время runner — 70.67 секунды. Победитель по заранее заданному допуску отсутствует.

| Модель | Структурные признаки | Структурные признаки и оценки моделей |
|---|---:|---:|
| CatBoost | 0.739657 | 0.819152 |
| LightGBM | 0.738195 | 0.815547 |
| XGBoost | 0.737717 | 0.818408 |

Текущая v2: 0.817907. Её контроль с сокращённой калибровкой: 0.813095.

| Stacked-вариант | Прирост к исторической v2 | Парный 99%-интервал |
|---|---:|---:|
| CatBoost | +0.001246 | [-0.007762, +0.009920] |
| LightGBM | -0.002360 | [-0.011956, +0.007330] |
| XGBoost | +0.000501 | [-0.008736, +0.010018] |

Все интервалы stacked-вариантов пересекают ноль, включая сравнение
с контролем на той же сокращённой калибровке.
Самостоятельные структурные модели существенно уступают v2.
Из этой серии не следует, что бустинги бесполезны: обучающая выборка
ограничена примерно 10% train, параметры и набор признаков фиксированы.
Полный вложенный OOF с обучением на большей выборке не выполнялся.

Val дополнительно не оценивалась. Новая отправка не создавалась,
третья попытка не использовалась. Текущая лучшая подтверждённая отправка —
`artifacts/submission_v2/answer.csv`, результат платформы 0.80073.

Доказательства:

- `artifacts/boosting/plan.json`: параметры, признаки и хеши входов;
- `artifacts/boosting/report.json`: метрики, пороги и интервалы;
- `artifacts/boosting/outer_predictions.json`: внешние прогнозы;
- `artifacts/boosting/fold_*/fold_predictions.json`: оценки кандидатов;
- `artifacts/boosting_setup/cv_run.log`: прогон, exit 0;
- `artifacts/boosting_setup/final_audit.log`: независимый пересчёт, exit 0;
- `artifacts/boosting/audit.json`: итог проверки артефактов.

Независимая проверка восстановила ответы всех конфигураций из сохранённых
оценок кандидатов, проверила исходные фрагменты покупателя,
пересчитала метрики и парные 99%-интервалы. Совпадение с отчётом полное.
Хеши кода, данных, кэшей и первых двух отправок сохранились,
закреплённые версии пакетов соответствуют окружению.

После отдельного review дополнительно сверены оценки энкодера:
10 наборов calibration/evaluation, 66 108 оценок кандидатов.
Восстановленные `make_records` полностью совпали с исходными
`artifacts/encoder/fold_*/{calibration,evaluation}.json`.
Лог: `artifacts/boosting_setup/encoder_cache_audit.log`, exit 0.
Эта проверка подтверждает текущий результат. Перед повторным использованием
runner её следует включить в автоматический preflight.

Ограничения повторного использования: `fold_predictions.json` хранит
chat-level records первой конфигурации рядом с candidate-level scores всех
конфигураций. Для пересчёта другой конфигурации нужно восстановить
`make_records(Encoded(rows), scores[config])` и использовать её пороги
из `fold.json`; передавать candidate-level scores в `round2.predictions` нельзя.
Параллельные запуски в одном output-каталоге запрещены организационно:
атомарной блокировки runner не устанавливает.
