import os
import numpy as np
import pandas as pd
import faiss
from tqdm import tqdm

from src.config import (
    DATASET_PATH,
    EMBEDDINGS_PATH,
    METADATA_PATH,
    INDEX_PATH,
    SAMPLE_RATE,
    N_MFCC
)

from src.features import extract_mfcc_embedding


def build_database():
    os.makedirs("data", exist_ok=True)

    embeddings = []
    metadata = []

    for genre in os.listdir(DATASET_PATH):
        genre_path = os.path.join(DATASET_PATH, genre)

        if not os.path.isdir(genre_path):
            continue

        for filename in tqdm(os.listdir(genre_path), desc=f"Processing {genre}"):
            if not filename.lower().endswith((".wav", ".mp3", ".au")):
                continue

            file_path = os.path.join(genre_path, filename)

            try:
                embedding = extract_mfcc_embedding(
                    file_path,
                    sr=SAMPLE_RATE,
                    n_mfcc=N_MFCC
                )

                embeddings.append(embedding)

                metadata.append({
                    "filename": filename,
                    "genre": genre,
                    "path": file_path
                })

            except Exception as e:
                print(f"Error processing {file_path}: {e}")

    embeddings = np.array(embeddings).astype("float32")
    metadata_df = pd.DataFrame(metadata)

    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    np.save(EMBEDDINGS_PATH, embeddings)
    metadata_df.to_csv(METADATA_PATH, index=False)
    faiss.write_index(index, INDEX_PATH)

    print("Database created")
    print("Embeddings shape:", embeddings.shape)
    print("Tracks:", len(metadata_df))


if __name__ == "__main__":
    build_database()
