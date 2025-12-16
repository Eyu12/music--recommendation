from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import difflib

# ----------------------------
# Initialize FastAPI
# ----------------------------
app = FastAPI(title="Music Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Load Dataset
# ----------------------------
music_data = pd.read_csv("music.csv")

# Keep required columns only
music_data = music_data[["artist", "song", "text"]]

# Handle missing values
music_data["artist"] = music_data["artist"].fillna("")
music_data["text"] = music_data["text"].fillna("")

# ----------------------------
# Feature Engineering
# ----------------------------
# Combine artist name and lyrics
music_data["combined_features"] = (
    music_data["artist"] + " " + music_data["text"]
)

# TF-IDF Vectorization (memory optimized)
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=3000
)

feature_vectors = vectorizer.fit_transform(
    music_data["combined_features"]
)

# List of song titles
all_songs = music_data["song"].tolist()

# ----------------------------
# Request Schema
# ----------------------------
class MusicRequest(BaseModel):
    song: str

# ----------------------------
# Routes
# ----------------------------
@app.get("/")
def root():
    return {"message": "Lyrics-Based Music Recommendation API"}

@app.post("/recommendation")
def recommend(request: MusicRequest):
    song_name = request.song

    # Fuzzy matching for user input
    matches = difflib.get_close_matches(song_name, all_songs, n=1)
    if not matches:
        return {"error": "No matching song found"}

    matched_song = matches[0]

    # Get index of the matched song
    song_index = music_data[music_data.song == matched_song].index[0]

    # Compute cosine similarity only for this song
    cosine_similarities = linear_kernel(
        feature_vectors[song_index],
        feature_vectors
    ).flatten()

    # Get top similar songs
    similar_indices = cosine_similarities.argsort()[::-1][1:21]

    recommendations = []
    for idx in similar_indices:
        recommendations.append({
            "song": music_data.iloc[idx]["song"],
            "artist": music_data.iloc[idx]["artist"]
        })

    return {
        "matched_song": matched_song,
        "recommendations": recommendations
    }
