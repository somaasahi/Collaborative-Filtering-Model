"""
評価用データ分割モジュール

推薦モデルの評価のためにデータをトレーニングセットと
テストセットに分割する機能を提供する。

=== 分割戦略 ===

1. Last Purchase Holdout（本システムで使用）
   - 各ユーザーの最後の購入をテストデータとして使用
   - 「次に何を買うか」を予測するタスクをシミュレート
   - 購入履歴のあるユーザーのみが評価対象

2. Time-Based Split
   - 時間で区切って分割（古いデータで学習、新しいデータでテスト）
   - 実運用に近い評価が可能

=== Last Purchase Holdout の詳細 ===
対象イベント: purchase_post（単品購入）、back_number（バックナンバー）

処理フロー:
1. 購入イベントのみを抽出
2. 各ユーザーの最後の購入を特定
3. その購入をテストデータとして分離
4. 残りのインタラクションで学習

注意点:
- 購入履歴のないユーザーは評価から除外
- 同一ユーザー×アイテムの組み合わせが学習データから除去される
"""
import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class LastPurchaseHoldoutSplitter:
    """
    Last Purchase Holdout 分割クラス

    各ユーザーの最後の購入をテストデータとしてホールドアウト。
    推薦モデルが「次の購入」を予測できるかを評価する。

    Attributes:
        PURCHASE_EVENT_TYPES: 購入とみなすイベントタイプ

    使用例:
        splitter = LastPurchaseHoldoutSplitter()
        train_df, test_data = splitter.split(interactions, events)
    """

    # 購入とみなすイベントタイプ
    # purchase_post: 単品購入
    # back_number: バックナンバー購入
    PURCHASE_EVENT_TYPES = ["purchase_post", "back_number"]

    def __init__(
        self,
        purchase_event_types: list[str] | None = None,
        min_item_purchases: int = 1,
    ) -> None:
        """
        LastPurchaseHoldoutSplitterを初期化

        Args:
            purchase_event_types: 購入とみなすイベントタイプのリスト
                                 Noneの場合はデフォルト値を使用
            min_item_purchases: 評価対象とするアイテムの最小購入回数
                               2以上を指定すると、コールドアイテム問題を回避できる
                               （1回しか購入されていないアイテムは評価から除外）
        """
        self.purchase_types = purchase_event_types or self.PURCHASE_EVENT_TYPES
        self.min_item_purchases = min_item_purchases

    def split(
        self,
        interactions: pd.DataFrame,
        events: pd.DataFrame,
        random_state: int = 0,
    ) -> tuple[pd.DataFrame, list[tuple[Any, Any]]]:
        """
        データを分割

        処理フロー:
            1. 購入イベントのみを抽出
            2. 各ユーザーの最後の購入を特定
            3. テストデータ（user_id, item_id）のリストを作成
            4. 学習データからホールドアウトを除去

        Args:
            interactions: インタラクションDataFrame
                         columns: [user_id, item_id, score]
            events: イベントDataFrame
                   columns: [user_id, post_id, event_type, timestamp]
            random_state: ランダムシード（再現性のため）

        Returns:
            tuple:
                - train_interactions: ホールドアウト除去後のインタラクション
                - test_data: [(user_id, item_id), ...] テストペアのリスト
        """
        np.random.seed(random_state)

        # ========================================
        # Step 1: 購入イベントのみを抽出
        # ========================================
        purchase_events = events[events["event_type"].isin(self.purchase_types)].copy()

        if purchase_events.empty:
            logger.warning("No purchase events found for holdout")
            return interactions, []

        # カラム名を統一（post_id -> item_id）
        if "post_id" in purchase_events.columns:
            purchase_events = purchase_events.rename(columns={"post_id": "item_id"})

        # ========================================
        # Step 2: 各ユーザーの最後の購入を特定
        # ========================================
        # timestamp順にソートして、各ユーザーの最後の行を取得
        last_purchases = (
            purchase_events.sort_values("timestamp")
            .groupby("user_id")
            .last()
            .reset_index()[["user_id", "item_id"]]
        )

        # ========================================
        # Step 2.5: コールドアイテムのフィルタリング
        # ========================================
        # 各アイテムの購入回数をカウント
        if self.min_item_purchases > 1:
            item_purchase_counts = purchase_events.groupby("item_id").size()
            last_purchases["item_count"] = last_purchases["item_id"].map(item_purchase_counts)

            # min_item_purchases回以上購入されたアイテムのみを評価対象に
            original_count = len(last_purchases)
            last_purchases = last_purchases[
                last_purchases["item_count"] >= self.min_item_purchases
            ].copy()
            filtered_count = len(last_purchases)

            logger.info(
                f"Filtered cold items: {original_count} -> {filtered_count} users "
                f"(min_item_purchases={self.min_item_purchases})"
            )

            last_purchases = last_purchases[["user_id", "item_id"]]

        # ========================================
        # Step 2.6: コールドユーザーのフィルタリング
        # ========================================
        # 学習データに存在するユーザーのみを評価対象にする
        # （インタラクションがないユーザーは推薦を生成できないため）
        interaction_users = set(interactions["user_id"])
        original_count = len(last_purchases)
        last_purchases = last_purchases[
            last_purchases["user_id"].isin(interaction_users)
        ].copy()
        filtered_count = len(last_purchases)

        if original_count > filtered_count:
            logger.info(
                f"Filtered cold users: {original_count} -> {filtered_count} users "
                f"(users with interactions only)"
            )

        # ========================================
        # Step 3: テストデータを作成
        # ========================================
        # (user_id, item_id) のタプルリスト
        test_data = list(zip(last_purchases["user_id"], last_purchases["item_id"]))

        # ========================================
        # Step 4: 学習データからホールドアウトを除去
        # ========================================
        # ホールドアウトするペアをセットに変換（高速検索のため）
        holdout_set = set(test_data)

        # インタラクションからホールドアウトペアを除外
        train_mask = ~interactions.apply(
            lambda row: (row["user_id"], row["item_id"]) in holdout_set,
            axis=1,
        )
        train_interactions = interactions[train_mask].copy()

        logger.info(
            f"Split: {len(train_interactions)} train interactions, "
            f"{len(test_data)} test users"
        )

        return train_interactions, test_data

    def split_temporal(
        self,
        interactions: pd.DataFrame,
        events: pd.DataFrame,
        n_holdout_days: int = 7,
    ) -> tuple[pd.DataFrame, list[tuple[Any, Any]]]:
        """
        時間ベースでデータを分割

        最新N日間の購入をテストデータとして使用。
        より実運用に近い評価が可能。

        Args:
            interactions: インタラクションDataFrame
            events: イベントDataFrame
            n_holdout_days: ホールドアウトする日数

        Returns:
            tuple: (train_interactions, test_data)
        """
        purchase_events = events[events["event_type"].isin(self.purchase_types)].copy()

        if purchase_events.empty:
            return interactions, []

        if "post_id" in purchase_events.columns:
            purchase_events = purchase_events.rename(columns={"post_id": "item_id"})

        # ========================================
        # カットオフ日を計算
        # ========================================
        max_date = purchase_events["timestamp"].max()
        cutoff_date = max_date - pd.Timedelta(days=n_holdout_days)

        # ========================================
        # テストデータ: カットオフ以降の各ユーザーの最初の購入
        # ========================================
        test_purchases = (
            purchase_events[purchase_events["timestamp"] > cutoff_date]
            .sort_values("timestamp")
            .groupby("user_id")
            .first()
            .reset_index()[["user_id", "item_id"]]
        )

        test_data = list(zip(test_purchases["user_id"], test_purchases["item_id"]))

        # ========================================
        # 学習データからテストペアを除去
        # ========================================
        holdout_set = set(test_data)
        train_mask = ~interactions.apply(
            lambda row: (row["user_id"], row["item_id"]) in holdout_set,
            axis=1,
        )
        train_interactions = interactions[train_mask].copy()

        logger.info(
            f"Temporal split (cutoff={cutoff_date}): "
            f"{len(train_interactions)} train, {len(test_data)} test"
        )

        return train_interactions, test_data


class TimeBasedSplitter:
    """
    時間ベース分割クラス

    データを時間で区切って分割。
    古いデータで学習し、新しいデータでテスト。

    使用例:
        splitter = TimeBasedSplitter()
        train_events, test_events = splitter.split(events, test_ratio=0.2)
    """

    def split(
        self,
        events: pd.DataFrame,
        test_ratio: float = 0.2,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        時間でイベントを分割

        Args:
            events: イベントDataFrame（timestamp列が必要）
            test_ratio: テストデータの割合（0.0 - 1.0）

        Returns:
            tuple: (train_events, test_events)

        使用例:
            train, test = splitter.split(events, test_ratio=0.2)
            # 80%が学習、20%がテスト
        """
        # timestamp順にソート
        sorted_events = events.sort_values("timestamp")

        # 分割点を計算
        split_idx = int(len(sorted_events) * (1 - test_ratio))

        # 分割
        train_events = sorted_events.iloc[:split_idx].copy()
        test_events = sorted_events.iloc[split_idx:].copy()

        logger.info(f"Time split: {len(train_events)} train, {len(test_events)} test")

        return train_events, test_events
