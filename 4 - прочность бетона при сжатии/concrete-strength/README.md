# concrete-strength

Вариант 3: способна ли нейросеть с одним скрытым слоем воспроизвести нелинейное
влияние возраста и воды на прочность бетона без нарушения физически разумных
тенденций. Набор UCI Concrete Compressive Strength (1030 строк).

**Отчёт с результатами: [report/REPORT.md](report/REPORT.md).**

## Коротко

- MLP точнее Ridge: RMSE 4.84 против 7.14 МПа; на новых составах 6.18 против 7.29.
- С ln(возраст) спад прогноза по возрасту есть у 2 % составов, с исходными входами —
  у 56 %.
- С добавлением воды прогноз MLP местами растёт у 32 % составов.
- Экстраполяция на возрасты, не участвовавшие в обучении, ненадёжна.

## Запуск

С [uv](https://docs.astral.sh/uv/):

    uv sync
    uv run python -m concrete_strength.run configs/main.toml
    uv run python -m concrete_strength.report
    uv run python -m concrete_strength.assemble
    uv run pytest -q

Без uv, если пакеты из `requirements-tested.txt` уже установлены (Linux/macOS):

    export PYTHONPATH=src OMP_NUM_THREADS=1
    python -m concrete_strength.run configs/main.toml
    python -m concrete_strength.report
    python -m concrete_strength.assemble
    python -m pytest -q

Полный расчёт занимает около 25 минут на двух ядрах без GPU. Отдельный этап:
`--stage late`, `trend`, `l2`, `wide` или `cv`.

Команды `uv sync` и `uv run` не проверялись: при разработке не было доступа к реестру
пакетов, поэтому `uv.lock` отсутствует.

## Структура

    PLAN.md              гипотезы и протокол, записаны до обучения моделей
    configs/main.toml    сетки параметров и настройки проверок
    data/raw/            исходный файл набора
    src/concrete_strength/
      data.py            загрузка, составы, разбиения
      models.py          признаки, модели, выбор параметров, метрики
      cv_stage.py        вложенная кросс-валидация
      late_stage.py      исключённые поздние возрасты
      trend_stage.py     тренды по возрасту и воде, L2, широкие сети (post hoc)
      run.py             запуск расчётов
      report.py          графики
      assemble.py        сборка отчёта из шаблона и таблиц
    tests/               тесты кода и чисел отчёта
    results/             таблицы расчётов
    report/              шаблон, готовый отчёт, графики

Таблицы и большая часть чисел отчёта берутся из `results/`. Остальные числа в тексте
шаблона набраны вручную; главные из них проверяет `tests/test_report.py`. Файл
`REPORT.md` руками не редактируется.
