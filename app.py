from pathlib import Path
import sys
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from recommender import MovieRecommender

DATA_PATH = PROJECT_DIR / "data" / "movies.csv"

st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #101322 0%, #171b2e 55%, #101322 100%); }
    .hero { padding: 1.8rem 1rem; border: 1px solid #343b58; border-radius: 18px;
            background: linear-gradient(110deg, #242b49, #171b2e); text-align: center; }
    .hero h1 { color: #ffffff; margin-bottom: .3rem; }
    .hero p { color: #c5cbe0; font-size: 1.05rem; }
    .movie-card { padding: 1rem; border: 1px solid #343b58; border-radius: 14px;
                  background: #1b2033; min-height: 210px; margin-bottom: .7rem; }
    .score { color: #7ee7c1; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_recommender():
    engine = MovieRecommender(DATA_PATH)
    engine.fit()
    return engine

st.markdown("""
<div class="hero">
  <h1>🎬 CineMatch</h1>
  <p>Discover your next favourite movie through content-based recommendations.</p>
</div>
""", unsafe_allow_html=True)

try:
    engine = load_recommender()
    titles = engine.available_titles()
except Exception as error:
    st.error(f"Could not load the movie dataset: {error}")
    st.stop()

st.write("")
left, right = st.columns([2, 1])
with left:
    selected_movie = st.selectbox(
        "Choose a movie you already enjoy",
        titles,
        index=titles.index("The Dark Knight") if "The Dark Knight" in titles else 0
    )
with right:
    number = st.select_slider(
        "Number of recommendations",
        options=[3, 5, 8, 10],
        value=5
    )

if st.button("✨ Find similar movies", type="primary", use_container_width=True):
    st.session_state["selected_movie"] = selected_movie
    st.session_state["number"] = number

if "selected_movie" in st.session_state:
    chosen = st.session_state["selected_movie"]
    count = st.session_state["number"]
    selected_row = engine.movies[
        engine.movies["title"].str.casefold() == chosen.casefold()
    ].iloc[0]

    st.subheader(f"Because you selected: {chosen}")
    st.caption(f"{selected_row.get('year', '')}  •  {selected_row['genres']}")
    st.write(selected_row["overview"])

    recommendations = engine.recommend(chosen, count)
    st.subheader("🍿 You might also enjoy")
    columns = st.columns(3)
    for index, movie in recommendations.iterrows():
        with columns[index % 3]:
            year = movie["year"] if "year" in movie else ""
            st.markdown(
                f"""<div class="movie-card">
                    <h3>{movie['title']}</h3>
                    <p>{year} · {movie['genres']}</p>
                    <p>{movie['overview']}</p>
                    <p class="score">Content similarity: {movie['similarity_percent']}%</p>
                </div>""",
                unsafe_allow_html=True
            )

with st.expander("ℹ️ How does CineMatch work?"):
    st.markdown("""
    1. Movie metadata (genres, overview, keywords, cast and director) is combined.
    2. TF-IDF converts the text into numerical feature vectors.
    3. Cosine similarity compares the selected movie with every other movie.
    4. The most similar movies are shown, excluding the selected movie.

    **Important:** Similarity is based on metadata, not audience ratings or personal viewing history.
    """)
st.caption("Built with Python, Pandas, Scikit-learn and Streamlit.")
