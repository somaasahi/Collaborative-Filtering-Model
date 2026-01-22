"""
Implicit ALSモデル学習・推薦モジュール

暗黙的フィードバック（閲覧、いいね、購入等）から
ユーザーとアイテムの潜在因子を学習し、推薦を生成する。

=== ALS（Alternating Least Squares）アルゴリズム ===
1. ユーザー行列Uとアイテム行列Vをランダムに初期化
2. Uを固定してVを最適化（最小二乗法）
3. Vを固定してUを最適化（最小二乗法）
4. 2-3を収束するまで繰り返す

=== 推薦スコアの計算 ===
score(user, item) = U[user] · V[item]^T
（ユーザーベクトルとアイテムベクトルの内積）

=== 主要パラメータ ===
- factors: 潜在因子の次元数（デフォルト: 64）
          大きいほど表現力が高いが、過学習のリスクも増加
- regularization: L2正則化（デフォルト: 0.01）
                 過学習を防ぐためのペナルティ項
- iterations: 最適化の反復回数（デフォルト: 25）
             通常20-30回で収束

データフロー:
    interactions.parquet -> ALSTrainer.fit() -> 学習済みモデル
    学習済みモデル -> ALSTrainer.recommend() -> 推薦リスト
"""
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares

from config.settings import ModelSettings

logger = logging.getLogger(__name__)


class ALSTrainer:
    """
    Implicit ALSモデルの学習と推薦を行うクラス

    implicitライブラリのAlternatingLeastSquaresを使用。
    ユーザーIDとアイテムIDの内部インデックスへのマッピングも管理する。

    Attributes:
        settings: モデル設定（factors, regularization等）
        model: 学習済みALSモデル
        user_mapping: 外部ユーザーID -> 内部インデックス
        item_mapping: 外部アイテムID -> 内部インデックス
        reverse_user_mapping: 内部インデックス -> 外部ユーザーID
        reverse_item_mapping: 内部インデックス -> 外部アイテムID

    使用例:
        trainer = ALSTrainer(model_settings)
        trainer.fit(interactions_df)
        recommendations = trainer.recommend(user_id, n=20)
    """

    def __init__(self, settings: ModelSettings | None = None) -> None:
        """
        ALSTrainerを初期化

        Args:
            settings: モデル設定。Noneの場合はデフォルト設定を使用
        """
        if settings is None:
            settings = ModelSettings()
        self.settings = settings

        # モデルとマッピングの初期化
        self.model: AlternatingLeastSquares | None = None
        self.user_mapping: dict[Any, int] = {}
        self.item_mapping: dict[Any, int] = {}
        self.reverse_user_mapping: dict[int, Any] = {}
        self.reverse_item_mapping: dict[int, Any] = {}
        # 学習時のインタラクション行列（推薦時のフィルタリングに使用）
        self._interaction_matrix: csr_matrix | None = None

    def fit(
        self,
        interactions: pd.DataFrame,
        factors: int | None = None,
        regularization: float | None = None,
        iterations: int | None = None,
    ) -> "ALSTrainer":
        """
        ALSモデルを学習

        処理フロー:
            1. ユーザー/アイテムIDのマッピング作成
            2. 疎行列（CSR形式）の構築
            3. ALSモデルの初期化と学習

        Args:
            interactions: インタラクションDataFrame
                columns: [user_id, item_id, score]
            factors: 潜在因子数（オーバーライド用）
            regularization: 正則化パラメータ（オーバーライド用）
            iterations: 反復回数（オーバーライド用）

        Returns:
            self（メソッドチェーン用）

        Raises:
            ValueError: 空のDataFrameが渡された場合
        """
        if interactions.empty:
            raise ValueError("Cannot train on empty interactions")

        # ========================================
        # Step 1: ID -> インデックスのマッピング作成
        # ========================================
        # ALSは連続した整数インデックスを必要とするため
        # 外部ID（文字列やUUID等）を整数に変換
        unique_users = interactions["user_id"].unique()
        unique_items = interactions["item_id"].unique()

        self.user_mapping = {uid: idx for idx, uid in enumerate(unique_users)}
        self.item_mapping = {iid: idx for idx, iid in enumerate(unique_items)}
        # 逆引き用マッピング（推薦結果を外部IDに戻すため）
        self.reverse_user_mapping = {v: k for k, v in self.user_mapping.items()}
        self.reverse_item_mapping = {v: k for k, v in self.item_mapping.items()}

        # ========================================
        # Step 2: 疎行列（CSR形式）の構築
        # ========================================
        # 形状: (ユーザー数, アイテム数)
        # 値: インタラクションスコア
        user_indices = interactions["user_id"].map(self.user_mapping).values
        item_indices = interactions["item_id"].map(self.item_mapping).values
        scores = interactions["score"].values.astype(np.float32)

        self._interaction_matrix = csr_matrix(
            (scores, (user_indices, item_indices)),
            shape=(len(self.user_mapping), len(self.item_mapping)),
        )

        logger.info(
            f"Interaction matrix shape: {self._interaction_matrix.shape}, "
            f"nnz: {self._interaction_matrix.nnz}"
        )

        # ========================================
        # Step 3: ALSモデルの初期化と学習
        # ========================================
        self.model = AlternatingLeastSquares(
            factors=factors or self.settings.factors,
            regularization=regularization or self.settings.regularization,
            iterations=iterations or self.settings.iterations,
            use_gpu=False,  # GPU未使用（必要に応じてTrue）
            random_state=42,  # 再現性のためシード固定
        )

        # implicitはアイテム×ユーザー形式を期待するため転置
        logger.info("Starting ALS training...")
        self.model.fit(self._interaction_matrix.T.tocsr())
        logger.info("ALS training completed")

        return self

    def recommend(
        self,
        user_id: Any,
        n: int | None = None,
        filter_already_liked: bool = True,
    ) -> list[tuple[Any, float]]:
        """
        ユーザーへの推薦を生成

        Args:
            user_id: 推薦対象のユーザーID（外部ID）
            n: 推薦アイテム数（Noneの場合はsettings.top_kを使用）
            filter_already_liked: 既にインタラクションのある
                                 アイテムを除外するかどうか

        Returns:
            推薦リスト: [(item_id, score), ...]
            スコア降順でソート済み

        Raises:
            RuntimeError: モデルが未学習の場合
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        n = n or self.settings.top_k

        # 未知のユーザーの場合は空リストを返す
        if user_id not in self.user_mapping:
            logger.warning(f"Unknown user: {user_id}")
            return []

        user_idx = self.user_mapping[user_id]

        # フィルタリング用のユーザーインタラクション
        user_items = self._interaction_matrix[user_idx] if filter_already_liked else None

        # ALSモデルから推薦を生成
        item_indices, scores = self.model.recommend(
            userid=user_idx,
            user_items=user_items,
            N=n,
            filter_already_liked_items=filter_already_liked,
        )

        # 内部インデックスを外部IDに変換
        recommendations = [
            (self.reverse_item_mapping[idx], float(score))
            for idx, score in zip(item_indices, scores)
        ]

        return recommendations

    def recommend_all(
        self,
        n: int | None = None,
        filter_already_liked: bool = True,
    ) -> dict[Any, list[tuple[Any, float]]]:
        """
        全ユーザーへの推薦を一括生成

        バッチ処理でRedisに保存する際に使用。

        Args:
            n: 各ユーザーへの推薦アイテム数
            filter_already_liked: 既存インタラクションを除外するか

        Returns:
            {user_id: [(item_id, score), ...], ...}
        """
        n = n or self.settings.top_k
        all_recommendations = {}

        total_users = len(self.user_mapping)
        logger.info(f"Generating recommendations for {total_users} users...")

        # 全ユーザーをループ
        for i, user_id in enumerate(self.user_mapping.keys()):
            all_recommendations[user_id] = self.recommend(
                user_id, n, filter_already_liked
            )
            # 進捗ログ（1万ユーザーごと）
            if (i + 1) % 10000 == 0:
                logger.info(f"Processed {i + 1}/{total_users} users")

        logger.info(f"Generated recommendations for {len(all_recommendations)} users")
        return all_recommendations

    def recommend_batch(
        self,
        user_ids: list[Any],
        n: int | None = None,
    ) -> dict[Any, list[tuple[Any, float]]]:
        """
        指定ユーザーへの推薦を一括生成

        Args:
            user_ids: 推薦対象ユーザーIDのリスト
            n: 各ユーザーへの推薦アイテム数

        Returns:
            {user_id: [(item_id, score), ...], ...}
            存在しないユーザーは結果に含まれない
        """
        return {
            user_id: self.recommend(user_id, n)
            for user_id in user_ids
            if user_id in self.user_mapping
        }

    def similar_items(
        self,
        item_id: Any,
        n: int = 10,
    ) -> list[tuple[Any, float]]:
        """
        類似アイテムを検索

        アイテムの潜在ベクトル間のコサイン類似度に基づく。

        Args:
            item_id: 基準アイテムID
            n: 取得する類似アイテム数

        Returns:
            類似アイテムリスト: [(item_id, similarity), ...]
            自分自身は含まれない
        """
        if self.model is None:
            raise RuntimeError("Model not trained")

        if item_id not in self.item_mapping:
            logger.warning(f"Unknown item: {item_id}")
            return []

        item_idx = self.item_mapping[item_id]
        # n+1件取得（自分自身を除外するため）
        similar_indices, scores = self.model.similar_items(item_idx, N=n + 1)

        # 自分自身を除外
        similar = [
            (self.reverse_item_mapping[idx], float(score))
            for idx, score in zip(similar_indices, scores)
            if idx != item_idx
        ][:n]

        return similar

    def get_user_factors(self, user_id: Any) -> np.ndarray | None:
        """
        ユーザーの潜在因子ベクトルを取得

        Args:
            user_id: ユーザーID

        Returns:
            潜在因子ベクトル（形状: (factors,)）
            ユーザーが存在しない場合はNone
        """
        if self.model is None or user_id not in self.user_mapping:
            return None
        return self.model.user_factors[self.user_mapping[user_id]]

    def get_item_factors(self, item_id: Any) -> np.ndarray | None:
        """
        アイテムの潜在因子ベクトルを取得

        Args:
            item_id: アイテムID

        Returns:
            潜在因子ベクトル（形状: (factors,)）
            アイテムが存在しない場合はNone
        """
        if self.model is None or item_id not in self.item_mapping:
            return None
        return self.model.item_factors[self.item_mapping[item_id]]

    def save(self, path: Path | str) -> None:
        """
        モデルとマッピングをファイルに保存

        pickleを使用してシリアライズ。
        モデル、マッピング、設定を全て保存する。

        Args:
            path: 保存先パス（.pkl推奨）
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "model": self.model,
            "user_mapping": self.user_mapping,
            "item_mapping": self.item_mapping,
            "reverse_user_mapping": self.reverse_user_mapping,
            "reverse_item_mapping": self.reverse_item_mapping,
            "settings": self.settings,
        }

        with open(path, "wb") as f:
            pickle.dump(data, f)

        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: Path | str) -> "ALSTrainer":
        """
        ファイルからモデルを読み込み

        Args:
            path: モデルファイルのパス

        Returns:
            読み込んだALSTrainerインスタンス
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        trainer = cls(data["settings"])
        trainer.model = data["model"]
        trainer.user_mapping = data["user_mapping"]
        trainer.item_mapping = data["item_mapping"]
        trainer.reverse_user_mapping = data["reverse_user_mapping"]
        trainer.reverse_item_mapping = data["reverse_item_mapping"]

        logger.info(f"Model loaded from {path}")
        return trainer

    @property
    def n_users(self) -> int:
        """学習済みユーザー数"""
        return len(self.user_mapping)

    @property
    def n_items(self) -> int:
        """学習済みアイテム数"""
        return len(self.item_mapping)

    @property
    def is_trained(self) -> bool:
        """モデルが学習済みかどうか"""
        return self.model is not None
