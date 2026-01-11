import os
import time
import pandas as pd
import matplotlib.pyplot as plt

os.environ['JAVA_HOME'] = '/opt/homebrew/Cellar/openjdk@17/17.0.17/libexec/openjdk.jdk/Contents/Home'

os.environ['PYSPARK_SUBMIT_ARGS'] = '''
--driver-memory 4g 
--conf spark.driver.extraJavaOptions="--add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.lang.invoke=ALL-UNNAMED --add-opens=java.base/java.lang.reflect=ALL-UNNAMED --add-opens=java.base/java.io=ALL-UNNAMED --add-opens=java.base/java.net=ALL-UNNAMED --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/java.util.concurrent=ALL-UNNAMED --add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED --add-opens=java.base/sun.nio.cs=ALL-UNNAMED --add-opens=java.base/sun.security.action=ALL-UNNAMED --add-opens=java.base/sun.util.calendar=ALL-UNNAMED" 
--conf spark.executor.extraJavaOptions="--add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.lang.invoke=ALL-UNNAMED --add-opens=java.base/java.lang.reflect=ALL-UNNAMED --add-opens=java.base/java.io=ALL-UNNAMED --add-opens=java.base/java.net=ALL-UNNAMED --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/java.util.concurrent=ALL-UNNAMED --add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED --add-opens=java.base/sun.nio.cs=ALL-UNNAMED --add-opens=java.base/sun.security.action=ALL-UNNAMED --add-opens=java.base/sun.util.calendar=ALL-UNNAMED"
pyspark-shell
'''.replace('\n', ' ')

from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col, explode, avg, count, desc

spark = SparkSession.builder \
    .appName("MovieLensALS_Complete") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.shuffle.partitions", "10") \
    .config("spark.driver.extraJavaOptions",
            "--add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.lang.invoke=ALL-UNNAMED --add-opens=java.base/java.lang.reflect=ALL-UNNAMED --add-opens=java.base/java.io=ALL-UNNAMED --add-opens=java.base/java.net=ALL-UNNAMED --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/java.util.concurrent=ALL-UNNAMED --add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED --add-opens=java.base/sun.nio.cs=ALL-UNNAMED --add-opens=java.base/sun.security.action=ALL-UNNAMED --add-opens=java.base/sun.util.calendar=ALL-UNNAMED") \
    .config("spark.executor.extraJavaOptions",
            "--add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

os.makedirs('results', exist_ok=True)

ratings = spark.read.csv(
    "data/u.data",
    sep="\t",
    inferSchema=True
).toDF("userId", "movieId", "rating", "timestamp")

genres = ['unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
          'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
          'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']

movies_cols = ['movieId', 'title', 'release_date', 'video_release_date', 'imdb_url'] + genres

movies = spark.read.csv(
    "data/u.item",
    sep="|",
    inferSchema=True,
    header=False
).toDF(*movies_cols)

movies = movies.select('movieId', 'title', *genres)

movies.show(5, truncate=False)

genre_counts = {}
for genre in genres:
    genre_count = movies.filter(col(genre) == 1).count()
    genre_counts[genre] = genre_count

genre_df = pd.DataFrame(list(genre_counts.items()), columns=['Жанр', 'Број на филмови'])
genre_df = genre_df.sort_values('Број на филмови', ascending=False)
print(genre_df.to_string(index=False))

rating_dist = ratings.groupBy("rating").count().orderBy("rating").toPandas()
print("\nДистрибуција на рејтинзи:")
print(rating_dist)

train, test = ratings.randomSplit([0.8, 0.2], seed=42)
print(f"✓ Training set: {train.count():,}")
print(f"✓ Test set: {test.count():,}")

experiments = [
    {"rank": 10, "maxIter": 5, "regParam": 0.01},
    {"rank": 10, "maxIter": 10, "regParam": 0.01},
    {"rank": 10, "maxIter": 10, "regParam": 0.1},
    {"rank": 20, "maxIter": 10, "regParam": 0.1},
    {"rank": 50, "maxIter": 10, "regParam": 0.1},
    {"rank": 10, "maxIter": 20, "regParam": 0.1},
]

results = []

for i, params in enumerate(experiments, 1):
    print(f"\n--- Експеримент {i}/{len(experiments)} ---")
    print(f"Параметри: rank={params['rank']}, maxIter={params['maxIter']}, regParam={params['regParam']}")

    start_time = time.time()

    als = ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=params['rank'],
        maxIter=params['maxIter'],
        regParam=params['regParam'],
        coldStartStrategy="drop",
        seed=42
    )

    model = als.fit(train)
    predictions = model.transform(test)

    evaluator_rmse = RegressionEvaluator(
        metricName="rmse",
        labelCol="rating",
        predictionCol="prediction"
    )
    rmse = evaluator_rmse.evaluate(predictions)

    evaluator_mae = RegressionEvaluator(
        metricName="mae",
        labelCol="rating",
        predictionCol="prediction"
    )
    mae = evaluator_mae.evaluate(predictions)

    evaluator_mse = RegressionEvaluator(
        metricName="mse",
        labelCol="rating",
        predictionCol="prediction"
    )
    mse = evaluator_mse.evaluate(predictions)

    training_time = time.time() - start_time

    print(f"✓ RMSE: {rmse:.4f}")
    print(f"✓ MAE: {mae:.4f}")
    print(f"✓ MSE: {mse:.4f}")
    print(f"✓ Време на тренирање: {training_time:.2f}s")

    results.append({
        'Експеримент': i,
        'rank': params['rank'],
        'maxIter': params['maxIter'],
        'regParam': params['regParam'],
        'RMSE': rmse,
        'MAE': mae,
        'MSE': mse,
        'Време (s)': training_time
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

results_df.to_csv('results/experiment_results.csv', index=False)
best_idx = results_df['RMSE'].idxmin()
best_params = experiments[best_idx]
print(f"\n Најдобар модел: Експеримент {best_idx + 1}")
print(f"   Параметри: rank={best_params['rank']}, maxIter={best_params['maxIter']}, regParam={best_params['regParam']}")
print(f"   RMSE: {results_df.loc[best_idx, 'RMSE']:.4f}")

final_als = ALS(
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    rank=best_params['rank'],
    maxIter=best_params['maxIter'],
    regParam=best_params['regParam'],
    coldStartStrategy="drop",
    seed=42
)

final_model = final_als.fit(train)
final_predictions = final_model.transform(test)
user_recs = final_model.recommendForAllUsers(10)
user_recs_pd = user_recs.toPandas()
movies_pd = movies.toPandas()

for user_id in range(1, 6):
    print(f"\n{'=' * 80}")
    print(f" КОРИСНИК {user_id}")
    print('=' * 80)

    user_watched = ratings.filter(col('userId') == user_id) \
        .join(movies.select('movieId', 'title', *genres), 'movieId') \
        .orderBy(desc('rating'))

#5 filmovi so gleal
    watched_list = user_watched.select('title', 'rating').limit(5).collect()
    for i, row in enumerate(watched_list, 1):
        print(f"   {i}. {row['title']} (рејтинг: {row['rating']})")

    user_rec_row = user_recs_pd[user_recs_pd['userId'] == user_id]
    if not user_rec_row.empty:
        recommendations = user_rec_row.iloc[0]['recommendations']

        print(f"\n Топ 10 препорачани филмови:")
        for i, rec in enumerate(recommendations, 1):
            movie_id = rec['movieId']
            score = rec['rating']

            movie_info = movies_pd[movies_pd['movieId'] == movie_id]
            if not movie_info.empty:
                title = movie_info.iloc[0]['title']

                movie_genres = [g for g in genres if movie_info.iloc[0][g] == 1]
                genres_str = ', '.join(movie_genres) if movie_genres else 'Unknown'

                movie_stats = ratings.filter(col('movieId') == movie_id).agg(
                    avg('rating').alias('avg_rating'),
                    count('rating').alias('num_ratings')
                ).collect()

                if movie_stats:
                    avg_rating = movie_stats[0]['avg_rating']
                    num_ratings = movie_stats[0]['num_ratings']

                    print(f"   {i}. {title}")
                    print(f"      └─ Жанр: {genres_str}")
                    print(f"      └─ Предвиден рејтинг: {score:.2f}")
                    print(f"      └─ Просечен рејтинг: {avg_rating:.2f} ({num_ratings} рејтинзи)")


detailed_recommendations = []

for _, row in user_recs_pd.iterrows():
    user_id = row['userId']
    for rec in row['recommendations']:
        movie_id = rec['movieId']
        score = rec['rating']

        movie_info = movies_pd[movies_pd['movieId'] == movie_id]
        if not movie_info.empty:
            title = movie_info.iloc[0]['title']
            movie_genres = [g for g in genres if movie_info.iloc[0][g] == 1]

            detailed_recommendations.append({
                'userId': user_id,
                'movieId': movie_id,
                'title': title,
                'predicted_rating': score,
                'genres': '|'.join(movie_genres)
            })

detailed_recs_df = pd.DataFrame(detailed_recommendations)
detailed_recs_df.to_csv('results/detailed_recommendations.csv', index=False)

genre_recommendations = {genre: 0 for genre in genres}
for rec in detailed_recommendations:
    rec_genres = rec['genres'].split('|')
    for genre in rec_genres:
        if genre in genre_recommendations:
            genre_recommendations[genre] += 1

genre_rec_df = pd.DataFrame(list(genre_recommendations.items()),
                            columns=['Жанр', 'Број на препораки'])
genre_rec_df = genre_rec_df.sort_values('Број на препораки', ascending=False)
print(genre_rec_df.to_string(index=False))

genre_rec_df.to_csv('results/genre_recommendations_analysis.csv', index=False)

plt.figure(figsize=(10, 6))
rank_results = results_df.groupby('rank')['RMSE'].min().reset_index()
plt.plot(rank_results['rank'], rank_results['RMSE'], marker='o', linewidth=2, markersize=8)
plt.xlabel('Rank (број на латентни фактори)', fontsize=12)
plt.ylabel('RMSE', fontsize=12)
plt.title('Влијание на Rank врз RMSE', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/rmse_vs_rank.png', dpi=300)
plt.close()

plt.figure(figsize=(12, 6))
x = range(len(results_df))
width = 0.35
plt.bar([i - width / 2 for i in x], results_df['RMSE'], width, alpha=0.7, label='RMSE')
plt.bar([i + width / 2 for i in x], results_df['MAE'], width, alpha=0.7, label='MAE')
plt.xlabel('Експеримент', fontsize=12)
plt.ylabel('Грешка', fontsize=12)
plt.title('Споредба на сите експерименти', fontsize=14, fontweight='bold')
plt.xticks(x, [f"Exp {i}" for i in range(1, len(results_df) + 1)])
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('results/all_experiments_comparison.png', dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.bar(rating_dist['rating'], rating_dist['count'], color='steelblue', alpha=0.7)
plt.xlabel('Рејтинг', fontsize=12)
plt.ylabel('Број на рејтинзи', fontsize=12)
plt.title('Дистрибуција на рејтинзи во податочното множество', fontsize=14, fontweight='bold')
plt.xticks(rating_dist['rating'])
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('results/rating_distribution.png', dpi=300)
plt.close()

plt.figure(figsize=(12, 6))
plt.barh(genre_df['Жанр'][:15], genre_df['Број на филмови'][:15], color='coral', alpha=0.7)
plt.xlabel('Број на филмови', fontsize=12)
plt.ylabel('Жанр', fontsize=12)
plt.title('Дистрибуција на жанрови во податочното множество', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('results/genre_distribution.png', dpi=300)
plt.close()

plt.figure(figsize=(12, 6))
top_genre_recs = genre_rec_df.head(15)
plt.barh(top_genre_recs['Жанр'], top_genre_recs['Број на препораки'], color='green', alpha=0.7)
plt.xlabel('Број на препораки', fontsize=12)
plt.ylabel('Жанр', fontsize=12)
plt.title('Најпрепорачувани жанрови', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('results/recommended_genres.png', dpi=300)
plt.close()
spark.stop()