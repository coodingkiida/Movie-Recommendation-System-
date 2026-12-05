
import streamlit as st
import joblib
import pandas as pd
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #101114;
    color: white;
}

.main-title {
    font-size: 48px;
    font-weight: 800;
    color: #E50914;
}

.subtitle {
    color: #AAAAAA;
    font-size: 18px;
}

.movie-card {
    background-color: #1C1D23;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #33343B;
    min-height: 250px;
}

.movie-title {
    font-size: 21px;
    font-weight: bold;
    color: white;
}

.movie-info {
    color: #BBBBBB;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("models/content_model.joblib")


model = load_model()

movies = model["movies"]
similarity = model["similarity"]

df = pd.DataFrame(movies)


# ---------------- HELPER FUNCTIONS ----------------

def get_year(date):
    try:
        return datetime.strptime(
            str(date), "%Y-%m-%d"
        ).year
    except (ValueError, TypeError):
        return "Unknown"


def recommend(movie_name, top_n=10):

    movie_index = df[
        df["title"].str.lower() == movie_name.lower()
    ].index[0]

    scores = list(enumerate(similarity[movie_index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for index, score in scores[1:top_n + 1]:

        movie = df.iloc[index]

        results.append({
            "title": movie["title"],
            "genres": movie["genres"],
            "rating": movie["rating"],
            "release_date": movie["release_date"],
            "overview": movie["overview"],
            "director": movie["director"],
            "similarity": round(float(score) * 100, 2)
        })

    return results


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🎬 CineMatch</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover your next favourite movie with AI-powered recommendations.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ---------------- SIDEBAR ----------------

st.sidebar.title("⚙️ Preferences")

min_rating = st.sidebar.slider(
    "Minimum movie rating",
    min_value=0.0,
    max_value=10.0,
    value=0.0,
    step=0.5
)

number_of_movies = st.sidebar.slider(
    "Number of recommendations",
    min_value=5,
    max_value=20,
    value=10
)


# ---------------- MOVIE SELECTION ----------------

st.subheader("🔍 Find Movies Similar to Your Favourite")

movie_titles = sorted(df["title"].dropna().unique())

selected_movie = st.selectbox(
    "Search or select a movie",
    movie_titles
)

if st.button("✨ Find My Recommendations", use_container_width=True):

    results = recommend(
        selected_movie,
        top_n=number_of_movies
    )

    filtered_results = [
        movie for movie in results
        if pd.notna(movie["rating"])
        and float(movie["rating"]) >= min_rating
    ]

    st.divider()

    st.subheader(f"🎯 Movies Similar to {selected_movie}")

    if filtered_results:

        columns = st.columns(2)

        for i, movie in enumerate(filtered_results):

            with columns[i % 2]:

                with st.container(border=True):

                    st.markdown(
                        f"### {movie['title']}"
                    )

                    year = get_year(movie["release_date"])

                    st.caption(
                        f"⭐ {movie['rating']}/10  |  "
                        f"📅 {year}"
                    )

                    st.write(
                        f"**Genres:** {movie['genres']}"
                    )

                    st.write(
                        f"**Director:** {movie['director']}"
                    )

                    st.progress(
                        min(movie["similarity"] / 100, 1.0),
                        text=f"Similarity: {movie['similarity']}%"
                    )

                    with st.expander("Movie description"):
                        st.write(movie["overview"])

    else:

        st.warning(
            "No movies match your selected rating. "
            "Try lowering the minimum rating."
        )

st.divider()

st.caption(
    "CineMatch | Content-Based Movie Recommendation System"
)
