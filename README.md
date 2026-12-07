# VOICED · Відтворення VDDMFS

Основний метод проєкту реалізує Algorithm 1 зі [статті Verma та ін.](https://doi.org/10.1038/s41598-023-49869-6). Модель класифікує запис тривалого /а/ як healthy або pathological. LSTM аналізує послідовність із 20 MFCC на кадр. ANN отримує F₀, спектральний центроїд, вік і стать. XGBoost об’єднує дві ймовірності.

[Опис методу та припущення](docs/papers.md) · [Результати](docs/results.md) · [Реалізація](src/run_model/verma.py)

## Встановлення та запуск через uv

Виконуйте команди з кореня репозиторію.

### 1. Підготовка

- Встановіть `uv`, якщо його ще немає.
- Завантажте [VOICED 1.0.0](https://physionet.org/content/voiced/1.0.0/) і розмістіть файли `.hea`, `.dat` та `-info.txt` у `data/voice-icar-federico-ii-database-1.0.0`.
- Якщо активоване старе середовище `.venv-openl3`, виконайте `deactivate`.

На macOS для XGBoost потрібна бібліотека OpenMP. Якщо вона ще не встановлена:

```sh
brew install libomp
```

### 2. Встановлення залежностей

```sh
uv sync
```

Проєкт використовує Python 3.11, визначений у `.python-version`. Залежності беруться з `pyproject.toml`. Перший запуск створює `.venv` і генерує `uv.lock`, якщо його ще немає. Для встановлення потрібен доступ до PyPI.

### 3. Навчання та оцінювання

```sh
uv run python -m run_model.train
uv run python -m run_model.test_model
```

Спочатку дочекайтеся успішного завершення навчання. За замовчуванням використовується `weighted`, а модель зберігається у `artifacts/verma-weighted/`. Якщо модель уже навчена, достатньо другої команди.

Для іншого розташування датасету додайте `--data-dir /path/to/dataset` до команд навчання та оцінювання.

### 4. Додаткові команди

```sh
# Крос-валідація на всіх 208 записах
uv run python -m run_model.evaluate

# Вкладена крос-валідація на 145 навчальних записах
uv run python -m run_model.evaluate --train-only

# Тести коду
uv run python -m unittest discover -s tests

# Графіки навчання моделі weighted
uv run python -m run_model.plot_training
```

При запуску через `uv run` не потрібно вручну активувати середовище чи встановлювати PYTHONPATH. За бажанням можна активувати `.venv` командою `source .venv/bin/activate` та запускати модулі через звичайний `python -m`.

## Альтернативне встановлення через requirements.txt

```sh
uv venv --python 3.11 .venv-verma
source .venv-verma/bin/activate
uv pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python -m run_model.train
python -m run_model.test_model
```

Якщо модель уже навчена, достатньо запустити `test_model`. Завантажуйте лише довірені файли моделі.

Попередні результати отримано під TensorFlow 2.15.1 та наявною локальною копією XGBoost 3.4.1. Для Python 3.11 у залежностях вказано сумісну версію XGBoost 3.0.4. Після переходу на нове середовище рекомендовано навчити модель заново, оскільки результати можуть відрізнятися між версіями.

## Що роблять команди

- `train` відкладає 63 записи. На решті 145 формує прогнози двох мереж у п’яти групових блоках для навчання XGBoost. Потім заново навчає обидві мережі на всіх 145 записах.
- `test_model` завантажує збережені моделі й оцінює їх на 63 відкладених записах. Показує окремі метрики LSTM, ANN і фінального ансамблю.
- `evaluate` виконує п’ятиблокову групову перевірку на всіх записах. Усередині кожного зовнішнього розбиття заново виконується весь стекінг. Це 30 пар навчань мереж. Збережена модель для 63 тестових записів залишається без змін.

Усі результати за замовчуванням потрапляють до `artifacts/verma-weighted/`.

| Файл | Вміст |
|---|---|
| lstm.keras, ann.keras, xgb.json | Три навчені моделі |
| model.pkl | Стандартизація, довжина послідовності, розбиття та поріг |
| history.json | Loss та accuracy за епохами фінального навчання, як для рисунків 6 і 7 статті |
| stacking.csv | Навчальні прогнози для XGBoost та номери внутрішніх блоків |
| predictions.csv | Прогнози на 63 відкладених записах |
| nested.csv | Зовнішні прогнози для всіх 208 записів після evaluate |

Графіки навчання початкової моделі (`paper`) доступні в [docs/training.png](docs/training.png). Стандартна команда `plot_training` будує графіки з історії моделі `weighted` та зберігає їх у `artifacts/verma-weighted/training.png`. Для відтворення графіків моделі `paper` виконайте `uv run python -m run_model.plot_training --history artifacts/verma/history.json --output artifacts/verma/training.png`.

## Перевірка балансування класів

Стандартний запуск використовує `weighted` (рівномірніші фолди та збалансовані ваги класів для LSTM й ANN). Варіант `paper` зберігає початковий протокол для порівняння зі статтею, а `even` використовує рівномірніші фолди без ваг класів. Тестова вибірка та поріг 0,5 однакові для всіх варіантів.

```sh
uv run python -m run_model.train --variant even
uv run python -m run_model.test_model --model artifacts/verma-even
uv run python -m run_model.evaluate --variant even

uv run python -m run_model.train --variant paper
uv run python -m run_model.test_model --model artifacts/verma
uv run python -m run_model.evaluate --variant paper
```

Кожен варіант має окремий каталог результатів. Порівняння наведено в [описі експериментів](docs/results.md).

Результати попередніх моделей Chen та акустичного класифікатора залишено в `docs/results.md`. Їхня реалізація доступна в історії Git.
