import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

import warnings
warnings.filterwarnings("ignore")
sns.set_theme(style="white")

#Loading Data set and engineering
movies = pd.read_csv(r"C:\Users\User\Desktop\saitchetaproekti\vmo proekt\data\movies.csv")
ratings = pd.read_csv(r"C:\Users\User\Desktop\saitchetaproekti\vmo proekt\data\ratings.csv")
movies['genres_list'] = movies['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

rating_stats = ratings.groupby('movieId')['rating'].agg(['mean','count']).reset_index()
rating_stats.columns = ['movieId','avg_rating','rating_count']
movies = movies.merge(rating_stats, on='movieId', how='left').fillna(0)

mlb = MultiLabelBinarizer()
genre_matrix = mlb.fit_transform(movies['genres_list'])
genre_df = pd.DataFrame(genre_matrix, columns=mlb.classes_)
movies = pd.concat([movies, genre_df], axis=1)

scaler = StandardScaler()
movies['rating_scaled'] = scaler.fit_transform(movies[['avg_rating']])

def rating_to_category(r):
    if r < 2.5: return 0
    if r < 3.5: return 1
    return 2

movies['rating_cat'] = movies['avg_rating'].apply(rating_to_category)

X_all = np.hstack([movies[mlb.classes_].values, movies[['rating_scaled']].values])
y_cat = movies['rating_cat']
y_rating = movies['avg_rating']

X_train, X_test, y_train_cat, y_test_cat, y_train_rating, y_test_rating = train_test_split(X_all, y_cat, y_rating, test_size=0.2, random_state=42)

#Knn model
knn_model = KNeighborsClassifier(n_neighbors=10)
knn_model.fit(X_train, y_train_cat)
knn_neighbors = NearestNeighbors(n_neighbors=10)
knn_neighbors.fit(X_all)

X_genres_only = X_all[:, :len(mlb.classes_)]

# KMeans Clusters, Elbow and Silhouette score
manual_k = 9
K_range = range(2, 15)

silhouette_scores = []
inertia_value = []

for k in K_range:
    km_temp = KMeans(n_clusters=k, random_state=42)
    labels_temp = km_temp.fit_predict(X_genres_only)
    silhouette_scores.append(silhouette_score(X_genres_only, labels_temp))
    inertia_value.append(km_temp.inertia_)

kmeans_model = KMeans(n_clusters=manual_k, random_state=42)
kmeans_model.fit(X_genres_only)
movies['cluster'] = kmeans_model.predict(X_genres_only)

#Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train_rating)

#Recommendation functions
def recommend_knearestneighbor(title, top_n = 5):
    if title not in movies['title'].values: return pd.DataFrame()
    idx = movies.index[movies['title'] == title][0]
    distances, indices = knn_neighbors.kneighbors([X_all[idx]])
    idxs = indices[0][1:top_n*3]
    candidates = movies.iloc[idxs].copy()
    shared_genres = X_genres_only[idxs] @ X_genres_only[idx]
    candidates['shared_genres'] = shared_genres
    candidates = candidates[candidates.index != idx]
    return candidates.sort_values(['shared_genres', 'avg_rating'], ascending=False).head(top_n)

def recommend_kmeans(title, top_n = 5):
    if title not in movies['title'].values: return pd.DataFrame()
    idx = movies.index[movies['title'] == title][0]
    cluster = movies.loc[idx, 'cluster']
    cluster_movies = movies[movies['cluster'] == cluster].copy()
    shared_genres = X_genres_only[cluster_movies.index] @ X_genres_only[idx]
    cluster_movies['shared_genres'] = shared_genres
    cluster_movies = cluster_movies[cluster_movies.index != idx]
    return cluster_movies.sort_values(['shared_genres', 'avg_rating'], ascending=False).head(top_n)

def recommend_randomforest(title, top_n = 5):
    if title not in movies['title'].values: return pd.DataFrame()
    idx = movies.index[movies['title'] == title][0]
    genre_similarity = cosine_similarity([X_genres_only[idx]], X_genres_only)[0]
    candidates = movies.copy()
    candidates['genre_similarity'] = genre_similarity
    candidates['rf_pred'] = rf_model.predict(X_all)
    candidates = candidates[candidates.index != idx]
    return candidates.sort_values(['genre_similarity', 'rf_pred'], ascending=False).head(top_n)

# Testing examples
columns_to_show = ['title', 'genres', 'avg_rating', 'rating_count']
example_movie1 = "Toy Story (1995)"
example_movie2 = "Inglourious Basterds (2009)"
example_movie3 = "Jackass 2.5 (2007)"

print(f"\nTop 5 recommendations for '{example_movie1}'")
print("KNN:")
print(recommend_knearestneighbor(example_movie1)[columns_to_show].to_string(index=False))
print("\nKMeans:")
print(recommend_kmeans(example_movie1)[columns_to_show].to_string(index=False))
print("\nRandom Forest:")
print(recommend_randomforest(example_movie1)[columns_to_show].to_string(index=False))

knn_recs = recommend_knearestneighbor(example_movie1)
kmeans_recs = recommend_kmeans(example_movie1)
rf_recs = recommend_randomforest(example_movie1)

print(f"\nTop 5 recommendations for '{example_movie2}'")
print("KNN:")
print(recommend_knearestneighbor(example_movie2)[columns_to_show].to_string(index=False))
print("\nKMeans:")
print(recommend_kmeans(example_movie2)[columns_to_show].to_string(index=False))
print("\nRandom Forest:")
print(recommend_randomforest(example_movie2)[columns_to_show].to_string(index=False))

knn_recs2 = recommend_knearestneighbor(example_movie2)
kmeans_recs2 = recommend_kmeans(example_movie2)
rf_recs2 = recommend_randomforest(example_movie2)

print(f"\nTop 5 recommendations for '{example_movie3}'")
print("KNN:")
print(recommend_knearestneighbor(example_movie3)[columns_to_show].to_string(index=False))
print("\nKMeans:")
print(recommend_kmeans(example_movie3)[columns_to_show].to_string(index=False))
print("\nRandom Forest:")
print(recommend_randomforest(example_movie3)[columns_to_show].to_string(index=False))

knn_recs3 = recommend_knearestneighbor(example_movie3)
kmeans_recs3 = recommend_kmeans(example_movie3)
rf_recs3 = recommend_randomforest(example_movie3)

#plots
#KNN
pca = PCA(n_components=2)
X_knn_pca = pca.fit_transform(X_all)
idx1 = movies.index[movies['title'] == example_movie1][0]
idx2 = movies.index[movies['title'] == example_movie2][0]
idx3 = movies.index[movies['title'] == example_movie3][0]

distances1, indices1 = knn_neighbors.kneighbors([X_all[idx1]])
distances2, indices2 = knn_neighbors.kneighbors([X_all[idx2]])
distances3, indices3 = knn_neighbors.kneighbors([X_all[idx3]])

plt.figure(figsize=(10,6))
plt.scatter(X_knn_pca[:,0], X_knn_pca[:,1], alpha=0.2)
plt.scatter(
    X_knn_pca[indices1[0],0],
    X_knn_pca[indices1[0],1],
    color= 'mediumblue',
    edgecolors= 'violet',
    s=60,
    label=f'Nearest Neighbors: {example_movie1}' )

plt.scatter(
    X_knn_pca[indices2[0],0],
    X_knn_pca[indices2[0],1],
    color='crimson',
    edgecolors= 'red',
    s=60,
    label=f'Nearest Neighbors: {example_movie2}' )

plt.scatter(
    X_knn_pca[indices3[0],0],
    X_knn_pca[indices3[0],1],
    color='forestgreen',
    edgecolors= 'limegreen',
    s=60,
    label=f'Nearest Neighbors: {example_movie3}' )

plt.scatter(X_knn_pca[idx1,0], X_knn_pca[idx1,1], color='mediumblue', s=100, label=example_movie1, edgecolors='black')
plt.scatter(X_knn_pca[idx2,0], X_knn_pca[idx2,1], color='crimson', s=100, label=example_movie2, edgecolors='black')
plt.scatter(X_knn_pca[idx3,0], X_knn_pca[idx3,1], color='forestgreen', s=100, label=example_movie3, edgecolors='black')
plt.title("KNN for all 3 movies")
plt.legend()
plt.show()

#KMeans
#Silhouette score + elbow method for Kmeans combined
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(K_range, inertia_value, marker='.', color='blue', label='Inertia (Elbow)')
ax1.set_xlabel("Number of Clusters (K)")
ax1.set_ylabel("Inertia", color='blue')
ax1.tick_params(axis='y', labelcolor='blue')
ax2 = ax1.twinx()
ax2.plot(K_range, silhouette_scores, marker='.', color='red', label='Silhouette Score')
ax2.set_ylabel("Silhouette Score", color='red')
ax2.tick_params(axis='y', labelcolor='red')
ax1.axvline(manual_k, color='green', linestyle='--', linewidth=2, label=f"Selected K = {manual_k}")
plt.title("Elbow + Silhouette Combined Plot with Selected K")
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
plt.legend(lines + lines2, labels + labels2, loc='best')
plt.grid(True, linestyle = '--')
plt.show()

# KMeans clusters (PCA)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_genres_only)
plt.figure(figsize=(10,6))
scatter = plt.scatter(X_pca[:,0], X_pca[:,1], c=movies['cluster'], cmap='magma')
idx1 = movies.index[movies['title'] == example_movie1][0]
idx2 = movies.index[movies['title'] == example_movie2][0]
idx3 = movies.index[movies['title'] == example_movie3][0]

plt.scatter(X_pca[idx1,0], X_pca[idx1,1], color='mediumblue', s = 70, label=example_movie1, edgecolors='black')
plt.scatter(X_pca[idx2,0], X_pca[idx2,1], color='crimson', s = 70, label=example_movie2, edgecolors='black')
plt.scatter(X_pca[idx3,0], X_pca[idx3,1], color='forestgreen', s = 70, label=example_movie1, edgecolors='black')

plt.title(f"KMeans Clusters (K={manual_k})")
plt.colorbar(scatter, label='Cluster')
plt.legend()
plt.show()

#number of movies per cluster
cluster_counts = movies['cluster'].value_counts().sort_index()
colors = cm.magma(np.linspace(0, 1, len(cluster_counts)))
plt.figure(figsize=(8,5))
cluster_counts.plot(kind='bar', color=colors)
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.grid(axis = 'y', linestyle = '--', alpha = 0.5)
plt.xlabel("№ Cluster")
plt.title("Number of Movies per cluster")
plt.show()