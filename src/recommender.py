import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def train_recommender():

    # Load processed dataset
    df = pd.read_csv("data/processed/processed_movies.csv")

    # Handle missing values
    df["tags"] = df["tags"].fillna("")
    df["overview"] = df["overview"].fillna("")
    df["genres"] = df["genres"].fillna("")

    # Convert text into numerical vectors
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    vectors = tfidf.fit_transform(df["tags"])

    # Calculate movie similarity
    similarity = cosine_similarity(vectors)

    # Store movie information
    model = {
        "movies": df.to_dict("records"),
        "similarity": similarity
    }

    # Save model
    joblib.dump(model, "models/content_model.joblib")

    print("Recommendation model trained successfully!")
    print("Movies:", len(df))
    print("Vectors:", vectors.shape)


if __name__ == "__main__":
    train_recommender()