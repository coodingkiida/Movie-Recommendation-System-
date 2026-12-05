
import pandas as pd

# Load both datasets
movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")

# Display dataset information
print("MOVIES DATASET")
print("Shape:", movies.shape)
print(movies.head())

print("\nCREDITS DATASET")
print("Shape:", credits.shape)
print(credits.head())

# Check columns
print("\nMovie columns:")
print(movies.columns.tolist())

print("\nCredits columns:")
print(credits.columns.tolist())
