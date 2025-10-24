import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dpp import DiverseRecommender, create_distance_matrix

# 日本語フォント設定（macOS用）
plt.rcParams['font.family'] = ['Hiragino Sans', 'Arial Unicode MS', 'DejaVu Sans']
    


def generate_movie_dataset(n_movies=50, n_genres=5, random_state=42):
    """映画データセットを生成"""
    np.random.seed(random_state)
    
    # 映画特徴生成（スパース）
    movie_features = np.zeros((n_movies, n_genres))
    for i in range(n_movies):
        main_genre = np.random.randint(0, n_genres)
        movie_features[i, main_genre] = np.random.uniform(0.7, 1.0)
        
        # 30%の確率で副ジャンル追加
        if np.random.random() < 0.3:
            sub_genre = np.random.randint(0, n_genres)
            if sub_genre != main_genre:
                movie_features[i, sub_genre] = np.random.uniform(0.2, 0.5)
    
    # ユーザー評価生成（アクション好き）
    genre_preferences = np.array([0.9, 0.4, 0.3, 0.6, 0.2])  # アクション優先
    user_ratings = np.dot(movie_features, genre_preferences)
    user_ratings += np.random.normal(0, 0.1, n_movies)  # ノイズ追加
    user_ratings = np.clip(user_ratings, 0.1, 1.0)
    
    # 映画名生成
    genre_names = ["アクション", "コメディ", "ドラマ", "SF", "ロマンス"]
    movie_names = []
    for i in range(n_movies):
        main_genre_idx = np.argmax(movie_features[i])
        movie_names.append(f"{genre_names[main_genre_idx]}映画{i+1}")
    
    return movie_features, user_ratings, movie_names, genre_names


def calculate_intra_list_diversity(recs, similarities):
    """
    Intra-List Diversity (ILD) を計算
    ILD = (1/|S|(|S|-1)) * Σ dist(i,j) for all i,j in S, i≠j
    
    Args:
        recs: 推薦アイテムのインデックスリスト
        similarities: アイテム間類似度行列
        
    Returns:
        ild: Intra-List Diversity値（0-1、高いほど多様）
    """
    if len(recs) <= 1:
        return 1.0
    
    total_distance = 0
    pair_count = 0
    
    for i in range(len(recs)):
        for j in range(i+1, len(recs)):
            # 距離 = 1 - 類似度
            distance = 1 - similarities[recs[i], recs[j]]
            total_distance += distance
            pair_count += 1
    
    # ILD = 平均距離
    ild = total_distance / pair_count
    return ild


def calculate_precision_recall(recs, user_ratings, threshold=0.7):
    """Precision、Recall、F1スコアを計算"""
    if len(recs) == 0:
        return 0.0, 0.0, 0.0
    
    relevant_items = set(np.where(user_ratings >= threshold)[0])
    recommended_relevant = len(set(recs) & relevant_items)
    
    recall = recommended_relevant / len(relevant_items) if len(relevant_items) > 0 else 0.0
    precision = recommended_relevant / len(recs)
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return recall, precision, f1


def analyze_genre_distribution(recs, movie_features, n_genres):
    """ジャンル分布を分析"""
    genre_counts = np.zeros(n_genres)
    for idx in recs:
        main_genre = np.argmax(movie_features[idx])
        genre_counts[main_genre] += 1
    return np.sum(genre_counts > 0)  # ユニークジャンル数


def comprehensive_evaluation():
    """包括的な推薦システム評価"""
    # データセット生成
    movie_features, user_ratings, movie_names, genre_names = generate_movie_dataset()
    n_movies, n_genres = movie_features.shape
    
    # 推薦器初期化（α=1.0, σ=1.0）
    recommender = DiverseRecommender(alpha=1.0, sigma=1.0)
    recommender.fit(movie_features)
    
    # 距離行列を類似度行列に変換（ILD計算用）
    distance_matrix = create_distance_matrix(movie_features)
    similarities = 1 - distance_matrix  # 距離→類似度
    
    # 推薦実行
    k = 5
    methods = {
        "通常推薦": np.argsort(user_ratings)[::-1][:k],
        "DPP推薦": recommender.recommend(user_ratings, k=k)
    }
    
    # 総合評価
    relevance_threshold = 0.7
    relevant_count = len(np.where(user_ratings >= relevance_threshold)[0])
    
    print(f"=== 推薦手法比較（{n_movies}本の映画、{relevant_count}本が関連性高） ===")
    print(f"{'手法':<15} {'ILD':<8} {'ジャンル':<6} {'Recall':<8} {'Precision':<9} {'F1':<8}")
    print("-" * 60)
    
    for method_name, recs in methods.items():
        if len(recs) == 0:
            continue
            
        ild = calculate_intra_list_diversity(recs, similarities)
        unique_genres = analyze_genre_distribution(recs, movie_features, n_genres)
        recall, precision, f1 = calculate_precision_recall(recs, user_ratings, relevance_threshold)
        
        print(f"{method_name:<15} {ild:<8.3f} {unique_genres:<6} {recall:<8.3f} {precision:<9.3f} {f1:<8.3f}")


def create_alpha_sigma_heatmap():
    """α（アルファ）とσ（シグマ）パラメータのヒートマップを作成"""
    print("\n=== α-σ パラメータヒートマップ生成中 ===")
    
    # データセット生成（小規模で高速化）
    movie_features, user_ratings, _, _ = generate_movie_dataset(n_movies=100, random_state=42)
    distance_matrix = create_distance_matrix(movie_features)
    similarities = 1 - distance_matrix
    
    # パラメータ範囲設定
    alpha_values = np.logspace(-2, 2, 20)
    sigma_values = np.logspace(-2, 2, 20)
    k = 10
    
    # 評価指標を格納する行列
    ild_matrix = np.zeros((len(alpha_values), len(sigma_values)))
    recall_matrix = np.zeros((len(alpha_values), len(sigma_values)))
    precision_matrix = np.zeros((len(alpha_values), len(sigma_values)))
    f1_matrix = np.zeros((len(alpha_values), len(sigma_values)))
    
    print(f"評価中: {len(alpha_values)} × {len(sigma_values)} = {len(alpha_values) * len(sigma_values)} 組み合わせ")
    
    for i, alpha in enumerate(alpha_values):
        for j, sigma in enumerate(sigma_values):
            try:
                # DPP推薦実行
                recommender = DiverseRecommender(alpha=alpha, sigma=sigma)
                recommender.fit(movie_features)
                recs = recommender.recommend(user_ratings, k=k)
                
                if len(recs) > 0:
                    # 評価指標計算
                    ild = calculate_intra_list_diversity(recs, similarities)
                    recall, precision, f1 = calculate_precision_recall(recs, user_ratings, threshold=0.7)
                    
                    ild_matrix[i, j] = ild
                    recall_matrix[i, j] = recall
                    precision_matrix[i, j] = precision
                    f1_matrix[i, j] = f1
                else:
                    # 推薦結果が空の場合
                    ild_matrix[i, j] = 0
                    recall_matrix[i, j] = 0
                    precision_matrix[i, j] = 0
                    f1_matrix[i, j] = 0
                    
            except Exception as e:
                print(f"エラー α={alpha:.2f}, σ={sigma:.2f}: {e}")
                ild_matrix[i, j] = 0
                recall_matrix[i, j] = 0
                precision_matrix[i, j] = 0
                f1_matrix[i, j] = 0
    
    # F1スコアヒートマップ
    plt.figure(figsize=(8, 6))
    sns.heatmap(f1_matrix[::-1], 
                xticklabels=[f'{s:.2f}' for s in sigma_values],
                yticklabels=[f'{a:.2f}' for a in alpha_values[::-1]],
                annot=True, fmt='.3f', cmap='YlGnBu_r',
                cbar_kws={'label': 'F1 Score'})
    plt.title('F1 Score Heatmap', fontsize=14)
    plt.xlabel('σ (Sigma)', fontsize=12)
    plt.ylabel('α (Alpha)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('alpha_sigma_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("ヒートマップを 'alpha_sigma_heatmap.png' として保存しました")
    
    # 最適パラメータ分析
    print("\n=== 最適パラメータ分析 ===")
    
    # 各指標の最大値を探す
    max_f1_idx = np.unravel_index(np.argmax(f1_matrix), f1_matrix.shape)
    max_ild_idx = np.unravel_index(np.argmax(ild_matrix), ild_matrix.shape)
    max_recall_idx = np.unravel_index(np.argmax(recall_matrix), recall_matrix.shape)
    max_precision_idx = np.unravel_index(np.argmax(precision_matrix), precision_matrix.shape)
    
    print(f"最高F1: α={alpha_values[max_f1_idx[0]]:.2f}, σ={sigma_values[max_f1_idx[1]]:.2f} → F1={f1_matrix[max_f1_idx]:.3f}")
    print(f"最高ILD: α={alpha_values[max_ild_idx[0]]:.2f}, σ={sigma_values[max_ild_idx[1]]:.2f} → ILD={ild_matrix[max_ild_idx]:.3f}")
    print(f"最高Recall: α={alpha_values[max_recall_idx[0]]:.2f}, σ={sigma_values[max_recall_idx[1]]:.2f} → Recall={recall_matrix[max_recall_idx]:.3f}")
    print(f"最高Precision: α={alpha_values[max_precision_idx[0]]:.2f}, σ={sigma_values[max_precision_idx[1]]:.2f} → Precision={precision_matrix[max_precision_idx]:.3f}")


if __name__ == "__main__":
    try:
        comprehensive_evaluation()
        create_alpha_sigma_heatmap()
        print("\n✅ 全ての分析が完了しました！")
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()