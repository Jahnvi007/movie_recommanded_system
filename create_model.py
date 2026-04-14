import os
import ast
import pickle
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def parse_list_of_dicts(text, key, top_n=None):
    if pd.isna(text):
        return ""
    try:
        items = ast.literal_eval(text)
        if not isinstance(items, list):
            return ""
        names = [d.get(key, "") for d in items if isinstance(d, dict)]
        names = [n.replace(" ", "") for n in names if n]
        if top_n is not None:
            names = names[:top_n]
        return " ".join(names)
    except Exception:
        return ""

def parse_director(crew_text):
    if pd.isna(crew_text):
        return ""
    try:
        crew = ast.literal_eval(crew_text)
        for person in crew:
            if isinstance(person, dict) and person.get("job") == "Director":
                return str(person.get("name", "")).replace(" ", "")
        return ""
    except Exception:
        return ""

def parse_top_cast(cast_text, top_n=3):
    if pd.isna(cast_text):
        return ""
    try:
        cast = ast.literal_eval(cast_text)
        names = []
        for person in cast:
            if isinstance(person, dict) and person.get("name"):
                names.append(str(person["name"]).replace(" ", ""))
            if len(names) >= top_n:
                break
        return " ".join(names)
    except Exception:
        return ""

def main():
    movies_path = "data/tmdb_5000_movies.csv"
    credits_path = "data/tmdb_5000_credits.csv"

    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    df = movies.merge(credits, on="title")

    df["genres"] = df["genres"].apply(lambda x: parse_list_of_dicts(x, "name"))
    df["keywords"] = df["keywords"].apply(lambda x: parse_list_of_dicts(x, "name"))
    df["cast"] = df["cast"].apply(parse_top_cast)
    df["director"] = df["crew"].apply(parse_director)

    df["overview"] = df["overview"].fillna("").apply(lambda x: str(x))
    df["tagline"] = df["tagline"].fillna("").apply(lambda x: str(x))

    df["tags"] = (
        df["overview"] + " " +
        df["genres"] + " " +
        df["keywords"] + " " +
        df["tagline"] + " " +
        df["cast"] + " " +
        df["director"]
    ).str.lower()

    movie_list = df[["movie_id", "title", "tags"]].copy()

    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(movie_list["tags"]).toarray()
    similarity = cosine_similarity(vectors)

    os.makedirs("model", exist_ok=True)
    with open("model/movie_list.pkl", "wb") as f:
        pickle.dump(movie_list, f)
    with open("model/similarity.pkl", "wb") as f:
        pickle.dump(similarity, f)

    print("OK: generated model/movie_list.pkl and model/similarity.pkl")

if __name__ == "__main__":
    main()