import numpy as np
import warnings
from typing import List, Optional


class DPP:
    """
    Determinantal Point Process (DPP)
    
    DPPは「多様性のある部分集合を選ぶ」確率モデル
    - 似たアイテム同士は同時に選ばれにくい
    - 高品質なアイテムは選ばれやすい
    - 行列式(determinant)を使って多様性を測定
    """

    def __init__(self, L: np.ndarray, max_items: Optional[int] = None):
        # カーネル行列Lの検証と前処理
        if not isinstance(L, np.ndarray):
            L = np.array(L)

        # L[i,j]はアイテムi,jの「品質×類似性」を表す
        if L.shape[0] != L.shape[1]:
            raise ValueError("カーネル行列Lは正方行列である必要があります")

        # DPPは対称行列を想定（L[i,j] = L[j,i]）
        if not np.allclose(L, L.T):
            warnings.warn("Lが非対称のため、対称化します")
            L = (L + L.T) / 2

        self.L = L  # カーネル行列（アイテム間の関係性）
        self.n_items = L.shape[0]  # 全アイテム数
        self.max_items = max_items or self.n_items  # 最大選択数

    def _sample_k_dpp(self, k: int) -> List[int]:
        """グリーディk-DPPサンプリング（近似アルゴリズム）"""
        if k <= 0:
            return []
        if k >= self.n_items:
            return list(range(self.n_items))

        selected = []  # 既に選択されたアイテム
        remaining = list(range(self.n_items))  # まだ選択可能なアイテム

        # k個のアイテムを順次選択
        for _ in range(min(k, self.max_items)):
            if not remaining:
                break

            gains = []  # 各候補の多様性ゲイン
            for idx in remaining:
                # 現在の選択 + 候補アイテムの組み合わせ
                candidate = selected + [idx]
                
                # 候補セットに対応するカーネル部分行列を取得
                subL = self.L[np.ix_(candidate, candidate)]
                
                # det(L)が大きいと多様な組み合わせ
                # 行列式はアイテム間の独立性を測る指標
                gain = np.linalg.det(subL)
                gains.append(max(gain, 0))  # 負値は0にクリップ

            # ゲインを確率に変換
            probs = np.array(gains)
            if probs.sum() == 0:
                break
            probs /= probs.sum()  # 正規化して確率分布にする
            
            # 確率的にアイテムを選択（多様性の高いものほど選ばれやすい）
            next_idx = np.random.choice(remaining, p=probs)
            selected.append(next_idx)
            remaining.remove(next_idx)

        return selected

class FastGreedyDPP:
    """
    高速グリーディDPP実装（計算量O(N²M)）
    
    論文: "Fast Greedy MAP Inference for DPP to Improve Recommendation Diversity" (NeurIPS 2018)
    
    従来のO(N³)からO(N²M)に改善（M=選択アイテム数）:
    - Choleskyファクタライゼーションの逐次更新を利用
    - 各ステップで行列式計算を回避
    - 大規模データセットに適用可能
    """

    def __init__(self, L: np.ndarray, max_items: Optional[int] = None, eps: float = 1e-10):
        """
        Args:
            L: DPPカーネル行列 (n x n)
            max_items: 最大選択アイテム数
            eps: 数値安定性のための小さな値
        """
        assert L.shape[0] == L.shape[1], "Lは正方行列である必要があります"
        self.L = (L + L.T) / 2  # 対称性を保証
        self.n = L.shape[0]     # アイテム数
        self.max_items = max_items or self.n  # 最大選択数
        self.eps = eps          # 数値安定性定数

    def greedy_map(self, k: Optional[int] = None) -> List[int]:
        """
        高速GreedyMAP推定（Cholesky更新を使用）
        計算量: O(N² × M) （M=選択アイテム数）
        
        アルゴリズム:
        1. 各ステップでlog(d_i²)が最大のアイテムを選択
        2. Choleskyベクトルを更新して次の選択に備える
        3. 行列式計算を回避して高速化
        """
        k = k or self.max_items
        L = self.L
        n = self.n

        # 初期化
        selected = []  # 選択済みアイテムリスト
        d_squared = np.copy(np.diag(L))  # d_i² = L_ii（各アイテムの「選ばれやすさ」）
        c = [np.zeros(0)] * n  # 各アイテムのCholeskyベクトルを保存

        # k個のアイテムを順次選択
        for step in range(k):
            # Step 1: log(d_i²)が最大のアイテムを選択
            # logを使うことで数値安定性を向上
            if np.all(d_squared < self.eps):
                break  # これ以上選べるアイテムがない
            
            j = np.argmax(np.log(d_squared + self.eps))
            if d_squared[j] < self.eps:
                break  # 選択したアイテムの品質が低すぎる

            selected.append(j)
            dj = np.sqrt(d_squared[j])  # 選択アイテムのCholesky因子
            
            # 選択したアイテムは再選択されないようにする
            d_squared[j] = 0.0

            # Step 2: 残りのアイテムのc_iとd_iを更新
            for i in range(n):
                if i in selected:
                    continue  # 既に選択済みはスキップ
                
                # Choleskyベクトルのサイズ調整
                if len(c[i]) < len(selected) - 1:
                    c[i] = np.append(c[i], 0.0)

                # Cholesky因子の更新: ei = (L_ji - <c_j, c_i>) / d_j
                cj = c[j] if len(c[j]) > 0 else np.zeros(0)
                # ベクトルサイズが一致しない場合の対処
                if len(cj) == 0 or len(c[i]) == 0:
                    dot_product = 0.0
                elif len(cj) != len(c[i]):
                    # 短い方に合わせて内積を計算
                    min_len = min(len(cj), len(c[i]))
                    dot_product = np.dot(cj[:min_len], c[i][:min_len])
                else:
                    dot_product = np.dot(cj, c[i])
                
                ei = (L[j, i] - dot_product) / dj

                # ベクトルと「選ばれやすさ」を更新
                c[i] = np.append(c[i], ei)
                d_squared[i] -= ei**2  # 既選択アイテムとの競合を反映
                if d_squared[i] < 0:
                    d_squared[i] = 0  # 数値誤差対策

        return selected



def create_distance_matrix(features: np.ndarray) -> np.ndarray:
    """
    アイテム特徴から距離行列Dを作成（コサイン距離ベース）
    
    コサイン距離: D_ij = 1 - cos_sim(i, j)
    - cos_sim = 1なら距離0（完全に同じ）
    - cos_sim = 0なら距離1（直交、全く違う）
    - cos_sim = -1なら距離2（正反対）
    """
    if features.ndim == 1:
        features = features.reshape(1, -1)

    # 各アイテムベクトルを正規化（長さ1にする）
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms[norms == 0] = 1  # ゼロベクトル対策
    normalized = features / norms
    
    # コサイン類似度を計算: cos(θ) = (a·b)/(|a||b|)
    # 正規化済みなので内積がそのままコサイン類似度
    sim = normalized @ normalized.T
    sim = np.clip(sim, -1, 1)  # 数値誤差で範囲外になることを防ぐ
    
    # 類似度を距離に変換: 距離 = 1 - 類似度
    distance = 1 - sim
    return distance
    
    # コサイン類似度を計算: cos(θ) = (a·b)/(|a||b|)
    # 正規化済みなので内積がそのままコサイン類似度
    sim = normalized @ normalized.T
    sim = np.clip(sim, -1, 1)  # 数値誤差で範囲外になることを防ぐ
    
    # 類似度を距離に変換: 距離 = 1 - 類似度
    distance = 1 - sim
    return distance


def create_dpp_kernel(
    scores: np.ndarray,
    distance_matrix: np.ndarray,
    alpha: float = 1.0,
    sigma: float = 1.0
) -> np.ndarray:
    """
    DPPカーネル行列を作成（品質と多様性を統合）
    
    公式: L_ij = α * q_i * q_j * exp(-D_ij / (2σ^2))   (i≠j)
                = q_i^2                                (i=j)
    
    パラメータの意味:
    - α: 多様性の重み（大きいほど多様性重視）
    - σ: 類似性の感度（小さいほど厳密に多様性判定）
    - q_i: アイテムiの品質スコア
    - D_ij: アイテムi,j間の距離
    """
    n = len(scores)
    q = np.array(scores)  # 品質スコアベクトル
    
    # 品質の外積: Q[i,j] = q_i * q_j
    # 「両方とも高品質なら選ばれやすい」を表現
    Q = np.outer(q, q)
    
    # 多様性項: exp(-距離/(2σ^2))
    # 距離が大きい（似てない）ほど値が大きくなる = 選ばれやすい
    # σが小さいほど距離に敏感 = 厳密な多様性要求
    exp_term = np.exp(-distance_matrix / (2 * sigma**2))
    
    # カーネル行列の非対角成分: 品質 × 多様性 × 重み
    L = alpha * Q * exp_term
    
    # 対角成分: 個々のアイテムの「選ばれやすさ」= 品質の2乗
    # 多様性は関係なく、純粋に品質で決まる
    np.fill_diagonal(L, q ** 2)
    
    return L


class DiverseRecommender:
    """
    DPPを使った多様性推薦システム
    
    使い方:
    1. fit(): アイテム特徴から距離行列を作成
    2. recommend(): スコアとパラメータで推薦実行
    """

    def __init__(self, alpha: float = 1.0, sigma: float = 1.0):
        self.alpha = alpha  # 多様性重み（高いほど多様性重視）
        self.sigma = sigma  # 類似性感度（低いほど厳密）
        self.dpp = None     # DPPインスタンス（後で作成）

    def fit(self, item_features: np.ndarray):
        """
        学習フェーズ: アイテム特徴から距離行列を事前計算
        
        Args:
            item_features: [n_items, n_features] の特徴行列
                          例: [[ジャンル1, ジャンル2, 評価], ...]
        """
        # アイテム間の距離を事前計算
        self.distance_matrix = create_distance_matrix(item_features)

    def recommend(
        self,
        scores: np.ndarray,
        k: int
    ) -> List[int]:
        """
        多様性を考慮した推薦を実行
        
        Args:
            scores: 各アイテムの品質スコア（例: 予測評価値）
            k: 推薦するアイテム数
            
        Returns:
            List[int]: 推薦アイテムのインデックスリスト
            
        DPPの動作:
        1. 品質スコアと距離からカーネル行列を作成
        2. グリーディサンプリングで多様な組み合わせを選択
        3. 「高品質 かつ 既選択と異なる」アイテムを優先
        """
        if not hasattr(self, "distance_matrix"):
            raise ValueError("fit()を先に呼び出して特徴を設定してください")

        # DPPカーネル作成: 品質×多様性の統合行列
        L = create_dpp_kernel(scores, self.distance_matrix, self.alpha, self.sigma)
        
        # FastGreedyDPPサンプリング実行（高速化版）
        self.dpp = FastGreedyDPP(L)
        return self.dpp.greedy_map(k)



