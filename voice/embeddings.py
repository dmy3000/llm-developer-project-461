"""Эмбеддинги вопросов пациента и примеров из каталога."""

import numpy as np
from openai import OpenAI

from voice import config

PREFIX = "Instruct: Найди типовой вопрос пациента стоматологии с тем же смыслом\nQuery: "


def embed(texts: list[str]) -> np.ndarray:
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Ожидаются непустые тексты для эмбеддингов")

    with OpenAI(base_url=config.EMBED_BASE_URL, api_key="none", timeout=60) as client:
        response = client.embeddings.create(
            model=config.EMBED_MODEL,
            input=[PREFIX + text for text in texts],
            encoding_format="float",
        )

    rows = sorted(response.data, key=lambda row: row.index)
    if [row.index for row in rows] != list(range(len(texts))):
        raise ValueError("Индексы эмбеддингов не соответствуют запросу")
    matrix = np.asarray([row.embedding for row in rows])
    if matrix.ndim != 2 or not matrix.shape[1] or matrix.dtype.kind not in "iuf":
        raise ValueError("Ожидалась матрица числовых векторов")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Получен нулевой или неконечный вектор")
    return matrix / norms
