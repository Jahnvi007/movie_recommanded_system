import pickle
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent


def load_pickles():
    movie_list_path = BASE_DIR / "model" / "movie_list.pkl"
    similarity_path = BASE_DIR / "model" / "similarity.pkl"
    movies = pickle.load(open(movie_list_path, "rb"))
    similarity = pickle.load(open(similarity_path, "rb"))
    return movies, similarity


def recommend(movie_title, movies, similarity, top_n=5):
    matches = movies[movies["title"] == movie_title]
    if matches.empty:
        return []

    index = matches.index[0]
    distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])

    names = []
    for i in distances[1 : top_n + 1]:  # skip itself
        names.append(movies.iloc[i[0]].title)

    return names


st.set_page_config(page_title="Movie Recommender", layout="wide")
st.header("Movie Recommender System")
st.caption("Posters are disabled (no TMDB API key). Showing movie recommendations only.")

try:
    movies, similarity = load_pickles()
except FileNotFoundError:
    st.error("Model files not found. First run:  py create_model.py")
    st.stop()

movie_list = movies["title"].values
selected_movie = st.selectbox("Type or select a movie from the dropdown", movie_list)

if st.button("Show Recommendation"):
    names = recommend(selected_movie, movies, similarity, top_n=5)
    if not names:
        st.warning("No recommendations found.")
    else:
        cols = st.columns(5)
        for col, name in zip(cols, names):
            with col:
                st.text(name)