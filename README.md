# 🎬 CineMatch — Content-Based Movie Recommendation System

CineMatch recommends movies similar to a movie selected by the user. It uses movie metadata rather than user ratings or collaborative filtering.

## Features

- Search/select a movie from the included dataset
- Content-based recommendations using TF-IDF and cosine similarity
- Combines genres, overview, keywords, cast and director
- Adjustable number of recommendations
- Interactive Streamlit interface
- Similarity scores for transparency
- Unit tests for core recommendation behaviour

## Tech stack

Python · Pandas · Scikit-learn · TF-IDF · Cosine Similarity · Streamlit · Joblib

## Project structure

```text
movie_recommendation_system/
├── app.py
├── train.py
├── requirements.txt
├── data/
│   └── movies.csv
├── src/
│   ├── __init__.py
│   └── recommender.py
├── tests/
│   └── test_recommender.py
└── README.md
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

Streamlit will open the app in your browser. Select a movie and click **Find similar movies**.

## How the algorithm works

### 1. Metadata preparation

For each movie, the system combines:
- Genres
- Plot overview
- Keywords
- Main cast
- Director

Some fields are repeated in the combined text to give them additional influence. This is a simple weighting technique.

### 2. TF-IDF

`TfidfVectorizer` transforms the combined text into numerical vectors. Terms that are informative for a movie receive more weight than terms that occur commonly across the dataset.

### 3. Cosine similarity

Cosine similarity compares the selected movie vector with all movie vectors:

\[
\text{similarity}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
\]

A larger score means the metadata vectors point in a more similar direction. It is not a probability that the user will like the movie.

### 4. Ranking

The selected movie is excluded, and the remaining movies are sorted by similarity score. The top N are returned.

## Train and save model artifacts (optional)

The Streamlit app fits the vectorizer when it starts. To separately save the fitted components:

```bash
python train.py
```

This creates `models/content_model.joblib`. The models directory is ignored by Git.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Dataset

The included `data/movies.csv` is a small, hand-curated demonstration dataset so the project runs immediately after installation. It is not the full TMDB 5000 dataset and should not be presented as such.

### Extend with a larger dataset

You can replace the demonstration CSV with a larger dataset, provided it contains these columns:

`title, year, genres, overview, keywords, cast, director`

For a portfolio-scale version, consider the TMDB 5000 Movies and Credits datasets from Kaggle. Check the dataset's current terms and attribution requirements before redistributing it. Parse the JSON-like fields in the source CSV into readable text before using them. Keep the column names above, then run the app again.

## Current limitations and future improvements

- The demo dataset contains only 30 movies.
- Recommendations depend on the quality of metadata.
- No user profiles, ratings or collaborative filtering are used.
- Similarity scores measure text similarity, not predicted user preference.

Possible improvements:
- Use a larger, properly attributed movie dataset
- Add movie posters and details through a movie metadata API
- Add fuzzy title search
- Tune feature weights and compare recommendation quality
- Deploy the app to Streamlit Community Cloud

## Author

**Omprakash Bidve**  
Computer Science Graduate | Python · AI/ML · Generative AI
