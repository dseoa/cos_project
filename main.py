import os
import tempfile
from collections import Counter

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse

from src.search import search_similar_tracks

app = FastAPI(title="Audio Similarity Search")


def predict_genre(results):
    genres = [result["genre"] for result in results]
    genre_counts = Counter(genres)

    predicted_genre = genre_counts.most_common(1)[0][0]
    confidence = genre_counts[predicted_genre] / len(results)

    return predicted_genre, confidence


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <html>
        <head>
            <title>Audio Similarity Search</title>
        </head>
        <body>
            <h1>Audio Similarity Search</h1>

            <form action="/search" method="post" enctype="multipart/form-data">
                <label>Upload audio file:</label><br><br>
                <input type="file" name="file" accept=".wav,.mp3,.au" required><br><br>

                <label>Top-K:</label>
                <input type="number" name="top_k" value="10" min="1" max="30"><br><br>

                <button type="submit">Search</button>
            </form>
        </body>
    </html>
    """


@app.post("/search", response_class=HTMLResponse)
async def search_audio(
        file: UploadFile = File(...),
        top_k: int = Form(10)
):
    suffix = os.path.splitext(file.filename)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        results = search_similar_tracks(
            query_path=tmp_path,
            top_k=top_k
        )

        predicted_genre, confidence = predict_genre(results)

        rows = ""

        for i, result in enumerate(results, start=1):
            rows += f"""
            <tr>
                <td>{i}</td>
                <td>{result["filename"]}</td>
                <td>{result["genre"]}</td>
                <td>{result["similarity"]:.4f}</td>
            </tr>
            """

        return f"""
        <html>
            <head>
                <title>Audio Similarity Search</title>
            </head>
            <body>
                <h1>Audio Similarity Search</h1>

                <form action="/search" method="post" enctype="multipart/form-data">
                    <label>Upload audio file:</label><br><br>
                    <input type="file" name="file" accept=".wav,.mp3,.au" required><br><br>

                    <label>Top-K:</label>
                    <input type="number" name="top_k" value="{top_k}" min="1" max="30"><br><br>

                    <button type="submit">Search</button>
                </form>

                <hr>

                <h2>System response</h2>

                <p><b>Uploaded file:</b> {file.filename}</p>
                <p><b>Predicted genre:</b> {predicted_genre}</p>
                <p><b>Confidence:</b> {confidence:.2f}</p>

                <h3>Top-{top_k} similar tracks</h3>

                <table border="1" cellpadding="8">
                    <tr>
                        <th>#</th>
                        <th>Track</th>
                        <th>Genre</th>
                        <th>Similarity</th>
                    </tr>
                    {rows}
                </table>

                <br>
                <a href="/">Back</a>
            </body>
        </html>
        """

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
