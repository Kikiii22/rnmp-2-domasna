import pandas as pd
from surprise import Dataset, Reader
from surprise import SVD, NMF, KNNBasic, KNNWithMeans, KNNWithZScore, BaselineOnly
from surprise.model_selection import cross_validate, train_test_split, GridSearchCV
from surprise import accuracy
import matplotlib.pyplot as plt
import time
import os

os.makedirs('resultsbonus', exist_ok=True)

ratings_df = pd.read_csv('data/u.data', sep='\t', names=['userId', 'movieId', 'rating', 'timestamp'])
genres = ['unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
          'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
          'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']

movies_cols = ['movieId', 'title', 'release_date', 'video_release_date', 'imdb_url'] + genres

movies_df = pd.read_csv('data/u.item', sep='|', encoding='latin-1', header=None, names=movies_cols)
movies_df = movies_df[['movieId', 'title'] + genres]

def get_genres(row):
    return '|'.join([genre for genre in genres if row[genre] == 1])

movies_df['genres'] = movies_df.apply(get_genres, axis=1)

full_data = ratings_df.merge(movies_df[['movieId', 'title', 'genres']], on='movieId', how='left')

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)

trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

algorithms = {
    'SVD': SVD(),
    'SVD++ (biased)': SVD(biased=True),
    'NMF': NMF(),
    'KNN Basic': KNNBasic(),
    'KNN with Means': KNNWithMeans(),
    'KNN with Z-Score': KNNWithZScore(),
    'Baseline': BaselineOnly()
}

results = []

for name, algo in algorithms.items():
    print(f"\n{'=' * 60}")
    print(f" {name}")
    print('=' * 60)
    start_time = time.time()

    print("Тренирање...")
    algo.fit(trainset)

    print("Евалуација...")
    predictions = algo.test(testset)

    rmse = accuracy.rmse(predictions, verbose=False)
    mae = accuracy.mae(predictions, verbose=False)

    training_time = time.time() - start_time

    print(f"RMSE: {rmse:.4f}")
    print(f" MAE: {mae:.4f}")
    print(f" Време: {training_time:.2f}s")

    results.append({
        'Алгоритам': name,
        'RMSE': rmse,
        'MAE': mae,
        'Време (s)': training_time
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('RMSE')
print(results_df.to_string(index=False))

results_df.to_csv('resultsbonus/surprise_results.csv', index=False)

best_algo_name = results_df.iloc[0]['Алгоритам']
best_algo = algorithms[best_algo_name]
cv_results = cross_validate(best_algo, data, measures=['RMSE', 'MAE'], cv=5, verbose=True)

print(f"  RMSE: {cv_results['test_rmse'].mean():.4f} (+/- {cv_results['test_rmse'].std():.4f})")
print(f"  MAE: {cv_results['test_mae'].mean():.4f} (+/- {cv_results['test_mae'].std():.4f})")

param_grid = {
    'n_factors': [10, 20, 50, 100],
    'n_epochs': [10, 20, 30],
    'lr_all': [0.002, 0.005, 0.01],
    'reg_all': [0.02, 0.1, 0.2]
}
for param, values in param_grid.items():
    print(f"  {param}: {values}")

gs = GridSearchCV(SVD, param_grid, measures=['rmse', 'mae'], cv=3, n_jobs=-1)
gs.fit(data)

gs_results_df = pd.DataFrame(gs.cv_results)
gs_results_df.to_csv('resultsbonus/svd_gridsearch_results.csv', index=False)

best_svd = SVD(**gs.best_params['rmse'])
best_svd.fit(trainset)
predictions = best_svd.test(testset)
final_rmse = accuracy.rmse(predictions, verbose=False)
final_mae = accuracy.mae(predictions, verbose=False)
def get_top_n_recommendations(predictions, n=10):
    top_n = {}
    for uid, iid, true_r, est, _ in predictions:
        if uid not in top_n:
            top_n[uid] = []
        top_n[uid].append((iid, est))

    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[1], reverse=True)
        top_n[uid] = user_ratings[:n]

    return top_n

full_trainset = data.build_full_trainset()
best_svd.fit(full_trainset)

all_predictions = []
for user_id in range(1, ratings_df['userId'].max() + 1):
    user_movies = set(ratings_df[ratings_df['userId'] == user_id]['movieId'])
    all_movies = set(ratings_df['movieId'].unique())
    unwatched_movies = all_movies - user_movies

    for movie_id in unwatched_movies:
        pred = best_svd.predict(user_id, movie_id)
        all_predictions.append(pred)

top_n = get_top_n_recommendations(all_predictions, n=10)

#preporaki
detailed_recommendations = []

for user_id in range(1, 6):
    print(f"\n{'=' * 80}")
    print(f"КОРИСНИК {user_id}")
    print('=' * 80)

    user_history = full_data[full_data['userId'] == user_id].sort_values('rating', ascending=False)

#5 filmoi so gi gleal
    for i, (_, row) in enumerate(user_history.head(5).iterrows(), 1):
        print(f"   {i}. {row['title']}")
        print(f"      └─ Жанр: {row['genres']}")
        print(f"      └─ Рејтинг: {row['rating']}")

    # preporaki
    if user_id in top_n:
        print(f"\nТоп 10 препорачани филмови:")
        for i, (movie_id, predicted_rating) in enumerate(top_n[user_id], 1):
            movie_info = movies_df[movies_df['movieId'] == movie_id].iloc[0]

            # statistika
            movie_stats = ratings_df[ratings_df['movieId'] == movie_id]
            avg_rating = movie_stats['rating'].mean()
            num_ratings = len(movie_stats)

            print(f"   {i}. {movie_info['title']}")
            print(f"      └─ Жанр: {movie_info['genres']}")
            print(f"      └─ Предвиден рејтинг: {predicted_rating:.2f}")
            print(f"      └─ Просечен рејтинг: {avg_rating:.2f} ({num_ratings} рејтинзи)")

            detailed_recommendations.append({
                'userId': user_id,
                'movieId': movie_id,
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'predicted_rating': predicted_rating,
                'avg_rating': avg_rating,
                'num_ratings': num_ratings
            })

detailed_recs_df = pd.DataFrame(detailed_recommendations)
detailed_recs_df.to_csv('resultsbonus/surprise_detailed_recommendations.csv', index=False)

genre_counts = {}
for rec in detailed_recommendations:
    rec_genres = rec['genres'].split('|')
    for genre in rec_genres:
        if genre:
            genre_counts[genre] = genre_counts.get(genre, 0) + 1

genre_analysis = pd.DataFrame(list(genre_counts.items()),
                              columns=['Жанр', 'Број на препораки'])
genre_analysis = genre_analysis.sort_values('Број на препораки', ascending=False)
print(genre_analysis.to_string(index=False))

genre_analysis.to_csv('resultsbonus/surprise_genre_analysis.csv', index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

results_df_sorted = results_df.sort_values('RMSE')
ax1.barh(results_df_sorted['Алгоритам'], results_df_sorted['RMSE'], color='steelblue', alpha=0.7)
ax1.set_xlabel('RMSE', fontsize=12)
ax1.set_title('Споредба на алгоритми - RMSE', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, axis='x')

ax2.barh(results_df_sorted['Алгоритам'], results_df_sorted['MAE'], color='coral', alpha=0.7)
ax2.set_xlabel('MAE', fontsize=12)
ax2.set_title('Споредба на алгоритми - MAE', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('resultsbonus/surprise_algorithms_comparison.png', dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
cv_data = pd.DataFrame({
    'Fold': range(1, 6),
    'RMSE': cv_results['test_rmse'],
    'MAE': cv_results['test_mae']
})
x = range(1, 6)
width = 0.35
plt.bar([i - width / 2 for i in x], cv_data['RMSE'], width, alpha=0.7, label='RMSE', color='steelblue')
plt.bar([i + width / 2 for i in x], cv_data['MAE'], width, alpha=0.7, label='MAE', color='coral')
plt.xlabel('Fold', fontsize=12)
plt.ylabel('Грешка', fontsize=12)
plt.title(f'Cross-Validation резултати - {best_algo_name}', fontsize=14, fontweight='bold')
plt.xticks(x)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('resultsbonus/surprise_cross_validation.png', dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
predicted_ratings = [pred.est for pred in predictions]
actual_ratings = [pred.r_ui for pred in predictions]

