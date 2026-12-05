import pandas as pd
import json
import os

movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")


def extract_names(value):
    try:
        data = json.loads(value)
        return [item["name"] for item in data]
    except (TypeError, ValueError, KeyError):
        return []


def extract_director(value):
    try:
        data = json.loads(value)

        for person in data:
            if person.get("job") == "Director":
                return person.get("name", "")

        return ""
    except (TypeError, ValueError):
        return ""


credits["cast"] = credits["cast"].apply(
    lambda x: extract_names(x)[:5]
)

credits["crew"] = credits["crew"].apply(extract_director)

movies["genres"] = movies["genres"].apply(extract_names)

movies["keywords"] = movies["keywords"].apply(
    lambda x: extract_names(x)[:10]
)

df = movies.merge(
    credits,
    left_on="id",
    right_on="movie_id",
    how="inner"
)

df["overview"] = df["overview"].fillna("")
df["tagline"] = df["tagline"].fillna("")

df["tags"] = (
    df["genres"].apply(lambda x: " ".join(x)) + " " +
    df["keywords"].apply(lambda x: " ".join(x)) + " " +
    df["overview"] + " " +
    df["cast"].apply(lambda x: " ".join(x)) + " " +
    df["crew"]
)

final_df = pd.DataFrame({
    "id": df["id"],
    "title": df["title_x"],
    "genres": df["genres"].apply(lambda x: ", ".join(x)),
    "overview": df["overview"],
    "release_date": df["release_date"],
    "rating": df["vote_average"],
    "vote_count": df["vote_count"],
    "popularity": df["popularity"],
    "director": df["crew"],
    "cast": df["cast"].apply(lambda x: ", ".join(x)),
    "tags": df["tags"]
})

final_df.drop_duplicates(subset="id", inplace=True)
final_df["tags"] = final_df["tags"].str.lower().str.strip()

os.makedirs("data/processed", exist_ok=True)

final_df.to_csv(
    "data/processed/processed_movies.csv",
    index=False
)

print("Data preparation completed!")
print("Total movies:", len(final_df))
print("Columns:", final_df.columns.tolist())
print(final_df.head())