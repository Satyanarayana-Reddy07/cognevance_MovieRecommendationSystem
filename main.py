"""Movie Recommendation System using item-based collaborative filtering."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
MIN_RATINGS = 20

def load_data():
    movies = pd.read_csv(ROOT / "data" / "movies.csv")
    ratings = pd.read_csv(ROOT / "data" / "ratings.csv")
    movies = movies.drop_duplicates("movieId").dropna()
    ratings = ratings.drop_duplicates(["userId", "movieId"]).dropna()
    return movies, ratings

def build_model(ratings):
    counts = ratings["movieId"].value_counts()
    data = ratings[ratings["movieId"].isin(counts[counts >= MIN_RATINGS].index)]
    matrix = data.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
    sim = pd.DataFrame(cosine_similarity(matrix.T), index=matrix.columns, columns=matrix.columns)
    return matrix, sim

def recommend(user_id, matrix, sim, n=5):
    if user_id not in matrix.index:
        raise ValueError(f"User {user_id} not found")
    user = matrix.loc[user_id]
    watched = user[user > 0]
    scores = sim[watched.index].dot(watched)
    return scores.drop(watched.index).nlargest(n)

def evaluate(ratings, n=10):
    """Hide 20% of each user's ratings, then check how many liked movies return."""
    test = ratings.groupby("userId").sample(frac=0.2, random_state=42)
    matrix, sim = build_model(ratings.drop(test.index))
    liked = test[test["rating"] >= 4].groupby("userId")["movieId"].apply(set)
    popular = (matrix > 0).sum().sort_values(ascending=False).index
    model_p, base_p = [], []
    for user, truth in liked.items():
        if user not in matrix.index:
            continue
        seen = set(matrix.columns[matrix.loc[user] > 0])
        top = recommend(user, matrix, sim, n).index
        base = [m for m in popular if m not in seen][:n]
        model_p.append(len(truth & set(top)) / n)
        base_p.append(len(truth & set(base)) / n)
    return sum(model_p) / len(model_p), sum(base_p) / len(base_p)

def save_chart(series, title, xlabel, filename, kind="barh"):
    plt.figure(figsize=(10, 6))
    series.plot(kind=kind, color="#4C72B0")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=120)
    plt.close()

def make_charts(movies, ratings):
    titles = movies.set_index("movieId")["title"]
    top = ratings["movieId"].value_counts().head(10)
    top.index = top.index.map(titles)
    save_chart(top[::-1], "Top 10 Most Rated Movies", "Number of ratings", "popular_movies.png")
    genres = movies["genres"].str.split("|").explode()
    genres = genres[genres != "(no genres listed)"].value_counts()
    save_chart(genres[::-1], "Movies per Genre", "Number of movies", "genres.png")
    save_chart(ratings["rating"].value_counts().sort_index(), "Rating Distribution",
               "Rating", "ratings.png", "bar")
    years = pd.to_datetime(ratings["timestamp"], unit="s").dt.year.value_counts().sort_index()
    save_chart(years, "Rating Activity by Year", "Year", "trend.png", "line")

def main():
    movies, ratings = load_data()
    make_charts(movies, ratings)
    matrix, sim = build_model(ratings)
    (ROOT / "models").mkdir(exist_ok=True)
    sim.astype("float32").to_pickle(ROOT / "models" / "similarity_model.pkl")
    info = movies.set_index("movieId")
    lines = [f"Users: {ratings.userId.nunique()}, Movies: {ratings.movieId.nunique()}, "
             f"Ratings: {len(ratings)}, Movies used by model: {matrix.shape[1]}"]
    for user in (1, 10, 50):
        lines.append(f"\nTop 5 recommendations for user {user}:")
        for i, movie in enumerate(recommend(user, matrix, sim).index, 1):
            lines.append(f"  {i}. {info.title[movie]}  [{info.genres[movie]}]")
    model, base = evaluate(ratings)
    lines.append(f"\nPrecision@10 (model): {model:.3f}")
    lines.append(f"Precision@10 (popularity baseline): {base:.3f}")
    text = "\n".join(lines)
    print(text)
    (OUT / "recommendations.txt").write_text(text, encoding="utf-8")

if __name__ == "__main__":
    main()
