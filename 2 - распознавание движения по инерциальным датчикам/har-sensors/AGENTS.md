# Правила проекта

- Задача: классификация 6 видов активности по UCI HAR (561 готовый признак, 30 испытуемых).
- Номер испытуемого НИКОГДА не входит в признаки: он нужен только для разбиений и GroupKFold.
- Предобработка (StandardScaler, фильтр корреляций, PCA) только внутри `Pipeline`, чтобы при CV
  и финальном обучении она настраивалась лишь на обучающей части.
- Подбор гиперпараметров: по испытуемым — `GroupKFold`; по окнам — `StratifiedKFold`.
  Test в подборе не участвует. Перед правкой экспериментов прочитать `tests/test_models.py`.
- Колонки адресовать по индексам: в `features.txt` 84 имени повторяются.
- Все числа в отчёте берутся из `results/*.json` и `results/tables.md`, вручную не набираются.
- Структура: `src/har_sensors/` (код), `tests/`, `configs/`, `data/raw/` (не в Git), `results/`.
- Команды: `uv sync --locked`; `uv run har-sensors all`; `uv run pytest -q`;
  `uv run ruff format --check . && uv run ruff check . && uv run mypy`.
- Подтверждения требуют: удаление `results/`, смена seed или сеток гиперпараметров в `default.toml`.
