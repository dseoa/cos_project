import numpy as np
import pandas as pd
import faiss

from src.config import (
    METADATA_PATH,
    INDEX_PATH,
    SAMPLE_RATE,
    N_MFCC,
    TOP_K
)

from src.features import extract_mfcc_embedding


def search_similar_tracks(query_path, top_k=TOP_K):
    metadata = pd.read_csv(METADATA_PATH)
    index = faiss.read_index(INDEX_PATH)

    query_embedding = extract_mfcc_embedding(
        query_path,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC
    )

    query_embedding = np.array([query_embedding]).astype("float32")
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        track = metadata.iloc[idx]

        results.append({
            "filename": track["filename"],
            "genre": track["genre"],
            "path": track["path"],
            "similarity": float(score)
        })

    return results
