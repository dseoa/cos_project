# Audio Similarity Search

Проект представляет собой систему поиска похожих музыкальных композиций по аудиофайлу пользователя.

Система принимает на вход музыкальный файл, извлекает из него акустические признаки, ищет наиболее похожие треки в базе
GTZAN и возвращает список Top-K похожих композиций, а также предполагаемый жанр.

## Цель проекта

Разработать сервис на Python для поиска похожих музыкальных композиций на основе анализа аудиосигнала и векторного
поиска.

## Используемый датасет

В проекте используется датасет **GTZAN Genre Collection**.

Датасет содержит 1000 музыкальных фрагментов, распределённых по 10 жанрам:

- blues
- classical
- country
- disco
- hiphop
- jazz
- metal
- pop
- reggae
- rock

Каждый жанр содержит 100 аудиофайлов.

## Архитектура системы

```text
Audio file
    ↓
Loading and preprocessing
    ↓
MFCC feature extraction
    ↓
Embedding vector
    ↓
FAISS index
    ↓
Top-K similar tracks
    ↓
Genre prediction

```

## Используемый подход

Для представления аудиофайлов используются MFCC-признаки.

Для каждого аудиофайла вычисляются:

* MFCC;
* delta MFCC;
* delta-delta MFCC;
* среднее значение признаков;
* стандартное отклонение признаков.

Полученный вектор используется как embedding трека.

Для поиска похожих композиций используется FAISS.
Перед добавлением в индекс векторы нормализуются, после чего similarity считается через inner product, что эквивалентно
cosine similarity для нормализованных векторов.

## Структура проекта

```text
cos/
├── data/
│   ├── embeddings.npy
│   ├── metadata.csv
│   └── faiss_index.bin
├── src/
│   ├── config.py
│   ├── features.py
│   ├── build_index.py
│   └── search.py
├── main.py
├── requirements.txt
└── README.md
```

## Установка зависимостей

``` pip install -r requirements.txt```

## Скачивание данных

``` python -m src.build_index```

## Запуск сервиса

```  uvicorn main:app --reload```


