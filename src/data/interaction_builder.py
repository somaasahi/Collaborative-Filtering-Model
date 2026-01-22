"""
インタラクションスコア計算モジュール

イベントデータからユーザー×アイテムのインタラクションスコアを計算する。
これがALSモデルの学習データとなる。

=== スコア計算式 ===
score = (base_weight + log(1+amount)) * decay * max(decay, floor)

各要素の説明:
    - base_weight: イベントタイプごとの基本重み
                  例: 閲覧=0.1, いいね=1.0, 購入=2.0
    - log(1+amount): 金額の対数変換（大きな金額の影響を緩やかにする）
                    金額がないイベントでは0
    - decay: 時間減衰 = 2^(-days_since_event / half_life)
            半減期を過ぎると重みが半分になる
    - floor: 最小減衰率（スコアが0にならないようにする）

=== イベント重み設定例 ===
イベント         base_weight  half_life  floor  has_amount
閲覧             0.1          7日        0.05   No
いいね           1.0          30日       0.1    No
コメント         1.5          45日       0.15   No
コメントブースト  1.0          90日       0.5    Yes
投げ銭           1.3          180日      0.7    Yes
単品購入         2.0          180日      0.8    Yes
バックナンバー   1.8          180日      0.8    Yes

データフロー:
    events.parquet -> InteractionBuilder -> interactions.parquet
                                           -> ALSTrainer
"""
import logging
import math
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

from config.settings import ModelSettings, load_event_weights

logger = logging.getLogger(__name__)


class InteractionBuilder:
    """
    イベントからインタラクションスコアを計算するクラス

    各イベント（いいね、購入等）に対してスコアを計算し、
    同じユーザー×アイテムの組み合わせはスコアを合算する。

    Attributes:
        weights: イベントタイプごとの重み設定
        interaction_days: 学習に使用するイベントの期間（日数）

    使用例:
        builder = InteractionBuilder(event_weights, model_settings)
        interactions = builder.build(events_df)
    """

    def __init__(
        self,
        event_weights: dict | None = None,
        model_settings: ModelSettings | None = None,
    ) -> None:
        """
        InteractionBuilderを初期化

        Args:
            event_weights: イベント重み設定（Noneならデフォルト設定を読み込み）
            model_settings: モデル設定（interaction_days等）
        """
        # 重み設定を読み込み
        if event_weights is None:
            event_weights = load_event_weights()
        self.weights = event_weights.get("events", {})

        # モデル設定
        if model_settings is None:
            model_settings = ModelSettings()
        self.interaction_days = model_settings.interaction_days

    def build(
        self,
        events_df: pd.DataFrame,
        reference_date: datetime | None = None,
    ) -> pd.DataFrame:
        """
        イベントからインタラクションスコアを計算

        処理フロー:
            1. 直近N日のイベントにフィルタリング
            2. 各イベントのスコアを計算
            3. ユーザー×アイテムでグルーピングしてスコアを合算

        Args:
            events_df: 正規化済みイベントDataFrame
                columns: [user_id, post_id, event_type, amount, timestamp]
            reference_date: スコア計算の基準日（Noneなら現在日時）

        Returns:
            インタラクションDataFrame
            columns: [user_id, item_id, score]
        """
        # 空のDataFrameチェック
        if events_df.empty:
            logger.warning("Empty events DataFrame, returning empty interactions")
            return pd.DataFrame(columns=["user_id", "item_id", "score"])

        # 基準日の設定
        # Noneの場合はデータの最新日を使用（現在日付との乖離を回避）
        if reference_date is None:
            reference_date = events_df["timestamp"].max()
            if isinstance(reference_date, pd.Timestamp):
                reference_date = reference_date.to_pydatetime()
            logger.info(f"Using data max date as reference: {reference_date}")

        # ========================================
        # Step 1: 直近N日分のイベントにフィルタリング
        # ========================================
        # 古いイベントは学習に悪影響を与える可能性があるため除外
        cutoff_date = reference_date - timedelta(days=self.interaction_days)
        df = events_df[events_df["timestamp"] >= cutoff_date].copy()

        if df.empty:
            logger.warning(f"No events within last {self.interaction_days} days")
            return pd.DataFrame(columns=["user_id", "item_id", "score"])

        logger.info(
            f"Building interactions from {len(df)} events "
            f"(last {self.interaction_days} days)"
        )

        # ========================================
        # Step 2: 各イベントのスコアを計算
        # ========================================
        df["score"] = df.apply(
            lambda row: self._calculate_score(row, reference_date),
            axis=1,
        )

        # ========================================
        # Step 3: ユーザー×アイテムでグルーピングして合算
        # ========================================
        # 同じユーザーが同じアイテムに複数回インタラクションした場合は
        # スコアを合算する（複数回いいねした場合など）
        interactions = (
            df.groupby(["user_id", "post_id"], as_index=False)
            .agg({"score": "sum"})
        )

        # カラム名をモデル用に変更（post_id -> item_id）
        interactions = interactions.rename(columns={"post_id": "item_id"})

        logger.info(f"Built {len(interactions)} unique user-item interactions")

        return interactions

    def _calculate_score(self, row: pd.Series, reference_date: datetime) -> float:
        """
        単一イベントのスコアを計算

        計算式:
            score = (base_weight + log(1+amount)) * decay * max(decay, floor)
            decay = 2^(-days_since_event / half_life)

        Args:
            row: イベント行（event_type, amount, timestamp）
            reference_date: 基準日（この日からの経過日数で減衰を計算）

        Returns:
            計算されたスコア（0以上の浮動小数点数）
        """
        event_type = row["event_type"]
        config = self.weights.get(event_type)

        # 未知のイベントタイプの場合はスコア0
        if config is None:
            logger.warning(f"Unknown event type: {event_type}, returning 0")
            return 0.0

        # 設定値を取得
        base_weight = config["base_weight"]      # 基本重み
        half_life = config["half_life_days"]     # 半減期（日）
        floor = config["floor"]                  # 最小減衰率
        has_amount = config.get("has_amount", False)  # 金額の有無

        # ========================================
        # 金額係数の計算: log(1 + amount)
        # ========================================
        # log変換により大きな金額の影響を緩やかにする
        # 例: amount=1000 -> log(1001) ≈ 6.9
        #     amount=10000 -> log(10001) ≈ 9.2
        amount = row.get("amount", 0) or 0
        amount_factor = math.log1p(float(amount)) if has_amount else 0.0

        # ========================================
        # 時間減衰の計算: decay = 2^(-days/half_life)
        # ========================================
        # 半減期ごとにスコアが半分になる
        # 例: half_life=30の場合
        #     30日後: decay = 0.5
        #     60日後: decay = 0.25
        #     90日後: decay = 0.125
        event_time = row["timestamp"]
        if isinstance(event_time, pd.Timestamp):
            event_time = event_time.to_pydatetime()

        days_since = (reference_date - event_time).days
        decay = 2 ** (-days_since / half_life)

        # ========================================
        # 最終スコアの計算
        # ========================================
        # floorにより、どれだけ古くてもスコアが0にはならない
        # max(decay, floor)で実効減衰率を決定
        effective_decay = max(decay, floor)
        score = (base_weight + amount_factor) * decay * effective_decay

        return score

    def build_with_stats(
        self,
        events_df: pd.DataFrame,
        reference_date: datetime | None = None,
    ) -> tuple[pd.DataFrame, dict]:
        """
        インタラクションと統計情報を同時に取得

        Args:
            events_df: イベントDataFrame
            reference_date: 基準日

        Returns:
            tuple: (インタラクションDataFrame, 統計情報辞書)

        統計情報:
            - total_events: 総イベント数
            - total_interactions: ユニークなユーザー×アイテム数
            - unique_users: ユニークユーザー数
            - unique_items: ユニークアイテム数
            - score_mean/std/min/max: スコアの統計
        """
        interactions = self.build(events_df, reference_date)

        # 統計情報を計算
        stats = {
            "total_events": len(events_df),
            "total_interactions": len(interactions),
            "unique_users": interactions["user_id"].nunique() if not interactions.empty else 0,
            "unique_items": interactions["item_id"].nunique() if not interactions.empty else 0,
            "score_mean": float(interactions["score"].mean()) if not interactions.empty else 0,
            "score_std": float(interactions["score"].std()) if not interactions.empty else 0,
            "score_min": float(interactions["score"].min()) if not interactions.empty else 0,
            "score_max": float(interactions["score"].max()) if not interactions.empty else 0,
        }

        logger.info(
            f"Interaction stats: {stats['unique_users']} users, "
            f"{stats['unique_items']} items, "
            f"score range [{stats['score_min']:.2f}, {stats['score_max']:.2f}]"
        )

        return interactions, stats
