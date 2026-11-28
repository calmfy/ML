# steel-yield

Предел текучести сталей по химическому составу, задача Matbench `matbench_steels`
(вариант 17). Результаты и выводы: [`report/REPORT.md`](report/REPORT.md).

## Запуск
Из корня проекта, с [uv](https://docs.astral.sh/uv/) (первый `uv sync` требует сеть и
создаёт `uv.lock`):

    uv sync
    uv run python -m steel_yield.run configs/main.toml   # все расчёты
    uv run python -m steel_yield.report                  # графики и tables.md
    uv run python -m steel_yield.assemble                # REPORT.md

Без uv:

    python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
    pip install -r requirements-tested.txt
    pip install --no-deps -e .

после этого те же команды без `uv run`.

Если зависимости уже стоят (Linux/macOS): `PYTHONPATH=src python -m steel_yield.run ...`

Полный расчёт занял около 20–25 минут на 2 ядрах. Этапы можно запускать по отдельности:
`--stage cv | curves | stability | holdout` (сначала `cv`: графикам нужны все этапы).
Расчёт перезаписывает файлы в `results/`.

## Структура

    data/raw/        данные, разбиения Matbench, свойства элементов (не редактировать)
    configs/         параметры эксперимента и сетки гиперпараметров
    src/steel_yield/ data, features, models, evaluate, stability, extrapolation,
                     run (расчёты), report (графики), assemble (отчёт)
    tests/           проверки данных, признаков, моделей и отсутствия утечки
    results/         таблицы расчётов и metadata.json
    report/          template.md (текст), REPORT.md (готовый отчёт), figures/
    HYPOTHESES.md    гипотезы, критерий и отложенные режимы, записанные до обучения

## Проверки

    uv run pytest -q
    uv run ruff check .
    uv run ruff format --check .

## Происхождение данных
| Файл | Источник |
|---|---|
| `matbench_steels.json.gz`, `steels_splits.json` | materialsproject/matbench, коммит fab9b91, `benchmarks/matbench_v0.1_Atomic_Affine_QRF/inputs/` |
| `elements.csv` | выборка из таблиц Magpie в hackingmaterials/matminer, коммит fe3f11d |

SHA-256 данных проверяется при загрузке. Условия использования исходных репозиториев
и набора данных проверьте перед публичным распространением.
