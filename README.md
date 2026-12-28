# Movie Recommendation System

Suggests movies to users with item-based collaborative filtering.

## Technologies
Python, pandas, scikit-learn, Matplotlib

## Run
```
pip install -r requirements.txt
python main.py
```

## Workflow
1. Load and clean `data/movies.csv` and `data/ratings.csv`
2. Keep movies with at least 20 ratings
3. Build a user-movie rating matrix
4. Compute cosine similarity between movies
5. Score unseen movies against the user's ratings and show the top 5
6. Save charts and results in `outputs/`

## Dataset
MovieLens ml-latest-small by GroupLens (https://grouplens.org/datasets/movielens/).
F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context", ACM TiiS, 2015.

## screenshots
<img width="1920" height="1081" alt="screenshot" src="https://github.com/user-attachments/assets/4d7f20f8-b09b-443c-b78e-72da0d18ac98" />

