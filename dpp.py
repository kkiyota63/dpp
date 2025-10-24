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


def create_distance_matrix(features: np.ndarray) -> np.ndarray:
    """アイテム特徴から距離行列Dを作成（コサイン距離ベース）"""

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
        
        # DPPサンプリング実行
        self.dpp = DPP(L)
        return self.dpp._sample_k_dpp(k)



