# Project Report: Movie Recommendation System

## 1. Objective
Recommend movies to users based on their ratings.

## 2. Dataset
MovieLens ml-latest-small: 100,836 ratings from 610 users. The movie list has 9,742 titles, of which 9,724 have ratings.

## 3. Preprocessing
Removed duplicates and missing values. Kept 1,297 movies with at least 20 ratings to reduce noise.

## 4. Method
Item-based collaborative filtering. Cosine similarity is computed between movie rating columns. An unseen movie's score is the sum of its similarity to each watched movie, weighted by the user's rating. Unrated cells are filled with 0.

## 5. Analysis
![Popular movies](outputs/popular_movies.png)
![Genres](outputs/genres.png)
![Ratings](outputs/ratings.png)
![Trend](outputs/trend.png)

## 6. Evaluation
20% of each user's ratings were hidden. Precision@10 counts how many of the 10 suggestions were hidden movies rated 4 or higher. The model scored 0.168, against 0.114 for simply suggesting popular movies.

## 7. Limitations and Future Work
New users and rarely rated movies cannot be handled well. Genre-based filtering or matrix factorization could improve it.

## 8. Sample Output
```
Users: 610, Movies: 9724, Ratings: 100836, Movies used by model: 1297

Top 5 recommendations for user 1:
  1. Ferris Bueller's Day Off (1986)  [Comedy]
  2. Die Hard (1988)  [Action|Crime|Thriller]
  3. Breakfast Club, The (1985)  [Comedy|Drama]
  4. Fifth Element, The (1997)  [Action|Adventure|Comedy|Sci-Fi]
  5. Sixth Sense, The (1999)  [Drama|Horror|Mystery]

Top 5 recommendations for user 10:
  1. Pirates of the Caribbean: The Curse of the Black Pearl (2003)  [Action|Adventure|Comedy|Fantasy]
  2. Ocean's Eleven (2001)  [Crime|Thriller]
  3. Catch Me If You Can (2002)  [Crime|Drama]
  4. Harry Potter and the Sorcerer's Stone (a.k.a. Harry Potter and the Philosopher's Stone) (2001)  [Adventure|Children|Fantasy]
  5. Harry Potter and the Chamber of Secrets (2002)  [Adventure|Fantasy]

Top 5 recommendations for user 50:
  1. Star Wars: Episode V - The Empire Strikes Back (1980)  [Action|Adventure|Sci-Fi]
  2. Groundhog Day (1993)  [Comedy|Fantasy|Romance]
  3. Reservoir Dogs (1992)  [Crime|Mystery|Thriller]
  4. Star Wars: Episode IV - A New Hope (1977)  [Action|Adventure|Sci-Fi]
  5. Back to the Future (1985)  [Adventure|Comedy|Sci-Fi]

Precision@10 (model): 0.168
Precision@10 (popularity baseline): 0.114
```
