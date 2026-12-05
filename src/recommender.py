from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:
    """Content-based recommender using movie metadata, TF-IDF and cosine similarity."""

    REQUIRED_COLUMNS = {"title", "genres", "overview", "keywords", "cast", "director"}

    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.movies = None
        self.vectorizer = None
        self.feature_matrix = None
        self.title_to_index = None

    def load_data(self):
        self.movies = pd.read_csv(self.data_path)
        missing = self.REQUIRED_COLUMNS - set(self.movies.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

        self.movies = self.movies.copy()
        for column in self.REQUIRED_COLUMNS:
            self.movies[column] = self.movies[column].fillna("").astype(str)

        self.movies["title"] = self.movies["title"].str.strip()
        self.movies = self.movies[self.movies["title"] != ""].reset_index(drop=True)
        self.movies["combined_features"] = self.movies.apply(
            self._combine_features, axis=1
        )
        self.title_to_index = {
            title.casefold(): index
            for index, title in enumerate(self.movies["title"])
        }
        return self.movies

    @staticmethod
    def _combine_features(row):
        # Repeating genres/cast/director gives these fields extra influence.
        return " ".join([
            row["genres"], row["genres"],
            row["overview"],
            row["keywords"], row["keywords"],
            row["cast"], row["director"], row["director"]
        ])

    def fit(self):
        if self.movies is None:
            self.load_data()

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1
        )
        self.feature_matrix = self.vectorizer.fit_transform(
            self.movies["combined_features"]
        )
        return self

    def recommend(self, movie_title, n_recommendations=5):
        if self.feature_matrix is None:
            self.fit()

        key = str(movie_title).strip().casefold()
        if key not in self.title_to_index:
            raise ValueError(f"Movie '{movie_title}' was not found in the dataset.")

        if n_recommendations < 1:
            raise ValueError("n_recommendations must be at least 1.")

        movie_index = self.title_to_index[key]
        similarity_scores = cosine_similarity(
            self.feature_matrix[movie_index],
            self.feature_matrix
        ).flatten()

        # Exclude the selected movie itself.
        ranked_indices = similarity_scores.argsort()[::-1]
        ranked_indices = [
            index for index in ranked_indices if index != movie_index
        ][:n_recommendations]

        results = self.movies.iloc[ranked_indices][
            ["title", "year", "genres", "overview"]
        ].copy()
        results["similarity_score"] = similarity_scores[ranked_indices]
        results["similarity_percent"] = (
            results["similarity_score"] * 100
        ).round(1)
        return results.reset_index(drop=True)

    def available_titles(self):
        if self.movies is None:
            self.load_data()
        return self.movies["title"].sort_values().tolist()
