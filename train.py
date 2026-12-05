from pathlib import Path
import sys
import joblib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from recommender import MovieRecommender

def main():
    engine = MovieRecommender(ROOT / "data" / "movies.csv").fit()
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(
        {
            "movies": engine.movies,
            "vectorizer": engine.vectorizer,
            "feature_matrix": engine.feature_matrix,
            "title_to_index": engine.title_to_index,
        },
        model_dir / "content_model.joblib"
    )
    print(f"Model saved to: {model_dir / 'content_model.joblib'}")
    print(f"Movies processed: {len(engine.movies)}")

if __name__ == "__main__":
    main()
