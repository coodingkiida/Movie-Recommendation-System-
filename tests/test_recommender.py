import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recommender import MovieRecommender


class TestMovieRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MovieRecommender(ROOT / "data" / "movies.csv").fit()

    def test_dataset_loads(self):
        self.assertGreater(len(self.engine.movies), 0)

    def test_recommendations_exclude_selected_movie(self):
        results = self.engine.recommend("The Dark Knight", 5)
        self.assertEqual(len(results), 5)
        self.assertNotIn("The Dark Knight", results["title"].tolist())

    def test_unknown_movie_raises_error(self):
        with self.assertRaises(ValueError):
            self.engine.recommend("This Movie Does Not Exist", 5)


if __name__ == "__main__":
    unittest.main()
