# 🎬 CineMatch — Content-Based Movie Recommendation System

CineMatch is a content-based movie recommendation system built with Python and Machine Learning. It recommends movies similar to a movie selected by the user by analysing movie metadata such as genres, plot descriptions, keywords, cast, and director.

The project uses **TF-IDF Vectorization** and **Cosine Similarity** to identify movies with similar content.

## ✨ Features

- Recommendations based on movie content and metadata
- Processes approximately 4,803 movies from the TMDB 5000 dataset
- Combines genres, keywords, overview, cast, and director information
- TF-IDF feature extraction using Scikit-learn
- Cosine similarity for ranking similar movies
- Interactive Streamlit web application
- Adjustable minimum movie rating
- Adjustable number of recommendations
- Movie details including rating, release year, genres, director, and overview
- Similarity percentage for each recommendation
- Model persistence using Joblib

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | TF-IDF and cosine similarity |
| Streamlit | Interactive web application |
| Joblib | Saving and loading the trained model |
| Git & GitHub | Version control |

## 📁 Project Structure

```text
Movie-Recommendation-System-/
│
├── app.py
├── prepare_data.py
├── train.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── tmdb_5000_movies.csv       # Download separately
│   ├── tmdb_5000_credits.csv      # Download separately
│   └── processed/
│       └── processed_movies.csv  # Generated during preparation
│
├── models/
│   └── content_model.joblib      # Generated during training
│
├── src/
│   ├── __init__.py
│   └── recommender.py
│
└── tests/
    └── test_recommender.py
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/coodingkiida/Movie-Recommendation-System-.git

cd Movie-Recommendation-System-
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the **TMDB 5000 Movie Dataset** from Kaggle.

You need these two files:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

Place both files inside the project's `data/` directory.

### 5. Prepare the dataset

Run:

```bash
python prepare_data.py
```

This script:
- Loads the movies and credits datasets.
- Extracts genres, keywords, cast, and director information.
- Combines the datasets.
- Handles missing overview information.
- Creates a combined text feature called `tags`.
- Saves the processed dataset to `data/processed/processed_movies.csv`.

The processed dataset contains approximately 4,803 movies.

### 6. Train the recommendation model

Run:

```bash
python -c "from src.recommender import train_recommender; train_recommender()"
```

The training process:
- Loads the processed movie dataset.
- Converts movie metadata into TF-IDF vectors.
- Calculates cosine similarity between movies.
- Saves the trained model to `models/content_model.joblib`.

### 7. Run the application

```bash
streamlit run app.py
```

Streamlit will open CineMatch in your browser.

Select a movie, adjust your preferences, and discover similar movies!

## 🧠 How the Recommendation System Works

### 1. Data Preparation

Movie information is extracted from the TMDB dataset. Genres, keywords, overview, cast, and director are combined into a single text feature called `tags`.

### 2. TF-IDF Vectorization

TF-IDF (Term Frequency-Inverse Document Frequency) converts the text data into numerical vectors.

The project uses Scikit-learn's `TfidfVectorizer` with a maximum of 5,000 features.

### 3. Cosine Similarity

Cosine similarity measures how similar two movie vectors are.

A higher similarity score indicates that the movies have more similar metadata.

### 4. Recommendation Generation

The system compares the selected movie against other movies, ranks them by similarity, and returns the top recommendations.

The selected movie itself is excluded from the results.

## 📊 Dataset

This project uses the TMDB 5000 Movie Dataset.

The processed dataset contains approximately 4,803 movie records.

The original dataset files are not included in this repository. Users must download them separately and place them inside the `data/` directory.

Please follow the dataset provider's terms and attribution requirements.

## ⚠️ Limitations

- Recommendations depend on the quality and availability of movie metadata.
- The system does not use user profiles or viewing history.
- It does not implement collaborative filtering.
- Similarity percentages represent text similarity, not the probability that a user will enjoy a movie.
- Movie posters are not currently integrated.

## 🔮 Future Improvements

- Integrate movie posters using a movie metadata API.
- Add fuzzy search for movie titles.
- Implement collaborative filtering.
- Build a hybrid recommendation system.
- Improve recommendation quality through evaluation.
- Deploy the application online.

## 👨‍💻 Author

**Omprakash Bidve**

Computer Science Graduate | Python | AI/ML | Generative AI

GitHub: https://github.com/coodingkiida

---

⭐ If you find this project interesting, consider giving the repository a star!
