# Проект по MLOps

Задача — предсказание цены ночи по характеристикам жилья

## Запуск

В терминале из папки проекта:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name london-mlops --display-name "Python (london-mlops)"
```

Если используете uv, вместо первой команды выполните `uv venv --seed --python 3.11 .venv`.

Настройки учебного S3:

```bash
export S3_ENDPOINT_URL=https://storage.yandexcloud.net
export AWS_DEFAULT_REGION=ru-central1
export S3_BUCKET=mlops26-course-bucket
export S3_TRAIN_KEY=prepared/train.csv
```

Введите по очереди значения из `secretkeys.py`. При вводе ключи не отображаются.

```zsh
read -rs 'AWS_ACCESS_KEY_ID?Значение KEY_ID: ' && export AWS_ACCESS_KEY_ID && echo
read -rs 'AWS_SECRET_ACCESS_KEY?Значение ACCESS_KEY: ' && export AWS_SECRET_ACCESS_KEY && echo
```

Запустите Jupyter в том же терминале:

```bash
python -m jupyterlab 01_read_data.ipynb
```

Выберите ядро **Python (london-mlops)** и нажмите **Run → Run All Cells**. Ноутбук сохранит копию в `data/train.csv` и проверит, что её можно прочитать, если файл в S3 недоступен.

## Обучение

Запустите `python -m jupyterlab 01_training.ipynb`.

## Обучение в Docker

Запустите Docker Desktop и выполните `docker compose up --build train` из терминала с ключами S3. После обучения в томе `models` появится файл `model.pkl`.
