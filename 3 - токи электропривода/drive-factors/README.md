# drive-factors

Вариант 21: можно ли сжать 48 статистических признаков фазных токов электропривода,
сохранив сведения о 11 технических состояниях. Набор UCI Sensorless Drive Diagnosis.

**Отчёт с результатами: [report/REPORT.md](report/REPORT.md).**

## Коротко

- 95 % дисперсии дают 18–21 главная компонента; параллельный анализ оставляет 13.
- При 20 компонентах точность LDA падает с 0.856 до 0.746.
- Число компонент не совпадает с числом состояний и не определяется им.
- Чаще всего путаются состояния 2–10, 1–6 и группа 4–5–8.
- FA на 48 признаках вырожден; KMeans состояния не восстанавливает.
- DBSCAN видит 5 плотных групп и 24 % шума; шум — редкие условия работы и
  хорошо отделяемые состояния 7 и 11. Ward почти повторяет KMeans (ARI 0.774);
  все три метода объединяют прежде всего строки одного блока условий.

## Запуск

Сначала положите файл данных в `data/raw/` (см. `data/raw/README.md`).

С [uv](https://docs.astral.sh/uv/):

    uv sync
    uv run python -m drive_factors.run configs/main.toml
    uv run python -m drive_factors.report
    uv run python -m drive_factors.assemble
    uv run pytest -q

Без uv, если пакеты из `requirements-tested.txt` уже установлены (Linux/macOS):

    export PYTHONPATH=src
    python -m drive_factors.run configs/main.toml
    python -m drive_factors.report
    python -m drive_factors.assemble
    python -m pytest -q

Полный расчёт занимает примерно 15–20 минут на двух ядрах. Отдельный этап:
`--stage pca`, `fa`, `embed`, `extra` или `altcluster` (DBSCAN, иерархия, согласие моделей).

Команды `uv` не проверялись: при разработке не было доступа к реестру пакетов,
поэтому `uv.lock` отсутствует.

## Структура

    PLAN.md            гипотезы и протокол, записаны до обучения моделей
    configs/main.toml  объёмы выборок и параметры
    data/raw/          сюда кладётся файл данных
    src/drive_factors/
      data.py          загрузка, проверка, блоки строк, разбиения
      core.py          масштабирование, PCA, реконструкция, классификаторы
      pca_stage.py     дисперсия, состояния, перенос на новый блок
      fa_stage.py      факторный анализ
      embed_stage.py   t-SNE и KMeans
      extra_stage.py   проверки post hoc
      run.py           запуск расчётов, контроль ограничений задания
      report.py        графики
      assemble.py      сборка отчёта из шаблона и таблиц
    tests/             тесты кода и чисел отчёта
    results/           таблицы расчётов
    report/            шаблон, готовый отчёт, графики

Таблицы отчёта собираются из `results/`. Числа в тексте шаблона набраны вручную;
главные из них проверяет `tests/test_report.py`. `REPORT.md` не редактируется руками.
