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
Такой пилот ограничивает обучающую выборку бустингов; проигрыш пилота
не исключает пользу полноценного вложенного OOF-обучения.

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

## Предлагаемое окружение: требуется подтверждение установки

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

Уже установленные NumPy 2.4.2, Pillow 10.4.0 и packaging 24.1 закрепляются
без обновления. uv показывает их в плане установки; при выполнении
нужно исключить ненужное дублирование унаследованных пакетов.

Разрешены только готовые wheels; сборка из исходников исключена.
Бустинги и часть зависимостей содержат нативный код.
Внутренние entry points и содержимое wheels пока не проверены:
отсутствие установочных сценариев не подтверждено.
При обнаружении установочного сценария требуется отдельное согласование.
Совместимость реальных импортов и обучения проверяется после установки.
На момент подготовки документа установка и обучение не выполнялись.
