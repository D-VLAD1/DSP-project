# VOICED · Відтворення VDDMFS

Основний метод проєкту реалізує Algorithm 1 зі [статті Verma та ін.](https://doi.org/10.1038/s41598-023-49869-6). Модель класифікує запис тривалого /а/ як healthy або pathological. LSTM аналізує послідовність із 20 MFCC на кадр. ANN отримує F₀, спектральний центроїд, вік і стать. XGBoost об’єднує дві ймовірності.

[Опис методу та припущення](docs/papers.md) · [Результати](docs/results.md) · [Реалізація](src/run_model/verma.py)

## Запуск у наявному середовищі

Виконуйте команди з кореня репозиторію. Дані [VOICED 1.0.0](https://physionet.org/content/voiced/1.0.0/) мають лежати в `data/voice-icar-federico-ii-database-1.0.0`. Потрібні файли .hea, .dat та -info.txt. Для іншого каталогу додайте до команд `--data-dir /path/to/dataset`.

```sh
source .venv-openl3/bin/activate
export PYTHONPATH="$PWD/src"
python -m run_model.train
python -m run_model.test_model
```

Якщо модель уже навчена, достатньо останньої команди після активації середовища та встановлення PYTHONPATH. Завантажуйте лише довірені файли моделі.

Для окремої перевірки на всіх 208 записах і запуску тестів

```sh
python -m run_model.evaluate
python -m unittest discover -s tests
```

## Нове середовище

Для VDDMFS використовуйте окреме середовище Python 3.11. Основний pyproject.toml орієнтований на Python 3.14 і не встановлює TensorFlow 2.15. На macOS для XGBoost потрібна бібліотека OpenMP (`brew install libomp`).

```sh
uv venv --python 3.11 .venv-verma
source .venv-verma/bin/activate
uv pip install -r requirements-verma.txt
export PYTHONPATH="$PWD/src"
python -m run_model.train
python -m run_model.test_model
```

Локальний запуск використовував TensorFlow 2.15.1 та наявну копію XGBoost 3.4.1. Ця версія XGBoost офіційно вимагає Python ≥ 3.12. Для чистого встановлення під Python 3.11 у requirements-verma.txt вказано XGBoost 3.0.4. Цю комбінацію окремо не перевірено. У новому середовищі навчіть модель заново. Результати можуть відрізнятися між версіями.

## Що роблять команди

- `train` відкладає 63 записи. На решті 145 формує прогнози двох мереж у п’яти групових блоках для навчання XGBoost. Потім заново навчає обидві мережі на всіх 145 записах.
- `test_model` завантажує збережені моделі й оцінює їх на 63 відкладених записах. Показує окремі метрики LSTM, ANN і фінального ансамблю.
- `evaluate` виконує п’ятиблокову групову перевірку на всіх записах. Усередині кожного зовнішнього розбиття заново виконується весь стекінг. Це 30 пар навчань мереж. Збережена модель для 63 тестових записів залишається без змін.

Усі результати за замовчуванням потрапляють до `artifacts/verma/`.

| Файл | Вміст |
|---|---|
| lstm.keras, ann.keras, xgb.json | Три навчені моделі |
| model.pkl | Стандартизація, довжина послідовності, розбиття та поріг |
| history.json | Loss та accuracy за епохами фінального навчання, як для рисунків 6 і 7 статті |
| stacking.csv | Навчальні прогнози для XGBoost та номери внутрішніх блоків |
| predictions.csv | Прогнози на 63 відкладених записах |
| nested.csv | Зовнішні прогнози для всіх 208 записів після evaluate |

Графіки навчання доступні в [docs/training.png](docs/training.png). Щоб побудувати їх повторно, виконайте `python -m run_model.plot_training` у середовищі з Matplotlib. За замовчуванням зображення зберігається в `artifacts/verma/training.png`.

## Попередні експерименти

```sh
python -m run_model.train --method acoustic
python -m run_model.test_model --model artifacts/acoustic
python -m run_model.evaluate --method acoustic
python -m run_model.train --method chen
python -m run_model.test_model --model artifacts/chen
```
