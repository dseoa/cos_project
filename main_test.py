from src.search import search_similar_tracks


query_path = "/Users/dseoa/.cache/kagglehub/datasets/carlthome/gtzan-genre-collection/versions/1/genres/rock/rock.00000.au"

results = search_similar_tracks(query_path, top_k=5)

print("Top similar tracks:")

for i, result in enumerate(results, start=1):
    print(
        f"{i}. {result['filename']} | "
        f"genre: {result['genre']} | "
        f"similarity: {result['similarity']:.4f}"
    )