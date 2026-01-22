"""
アプリケーション設定モジュール

Pydantic Settingsを使用して環境変数から設定を読み込む。
各サービス（MySQL, Redis, Model等）ごとに設定クラスを分離し、
型安全な設定管理を実現する。

使用例:
    settings = Settings()
    print(settings.mysql.host)  # MySQLホスト名を取得
    print(settings.model.factors)  # ALSモデルの因子数を取得
"""
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MySQLSettings(BaseSettings):
    """
    MySQL接続設定

    連携サービスのMySQLデータベースに接続するための設定。
    環境変数のプレフィックス: MYSQL_

    Attributes:
        host: MySQLサーバーのホスト名（Docker内では連携サービスのMySQLホスト名）
        port: MySQLサーバーのポート番号（デフォルト: 3306）
        user: データベースユーザー名
        password: データベースパスワード
        database: 接続先データベース名
    """
    model_config = SettingsConfigDict(env_prefix="MYSQL_")

    host: str = Field(default="localhost")
    port: int = Field(default=3306)
    user: str = Field(default="root")
    password: str = Field(default="")
    database: str = Field(default="")


class RedisSettings(BaseSettings):
    """
    Redis接続設定

    推薦結果をキャッシュするRedisサーバーへの接続設定。
    環境変数のプレフィックス: REDIS_

    Attributes:
        host: Redisサーバーのホスト名
        port: Redisサーバーのポート番号（デフォルト: 6379）
        db: 使用するデータベース番号（0-15）
        password: 認証パスワード（オプション）
        ttl: 推薦結果のTTL（秒）- デフォルト2日間
    """
    model_config = SettingsConfigDict(env_prefix="REDIS_")

    host: str = Field(default="localhost")
    port: int = Field(default=6379)
    db: int = Field(default=0)
    password: str | None = Field(default=None)
    ttl: int = Field(default=172800)  # 2日間 = 2 * 24 * 60 * 60


class ModelSettings(BaseSettings):
    """
    ALSモデル設定

    Implicit ALSモデルのハイパーパラメータ設定。
    環境変数のプレフィックス: MODEL_

    Attributes:
        factors: 潜在因子の次元数（ユーザー/アイテムの特徴ベクトルの長さ）
                 大きいほど表現力が高いが、過学習のリスクも増加
        regularization: L2正則化パラメータ
                       過学習を防ぐために重みの大きさにペナルティを与える
        iterations: ALS最適化の反復回数
                   通常20-30回で収束する
        top_k: 各ユーザーに対して生成する推薦アイテム数
        interaction_days: 学習に使用するインタラクションの期間（日数）
                         直近N日分のみを使用
    """
    model_config = SettingsConfigDict(env_prefix="MODEL_")

    factors: int = Field(default=64)
    regularization: float = Field(default=0.01)
    iterations: int = Field(default=25)
    top_k: int = Field(default=100)
    interaction_days: int = Field(default=90)


class OptunaSettings(BaseSettings):
    """
    Optunaハイパーパラメータ最適化設定

    Optunaを使用したハイパーパラメータ自動チューニングの設定。
    環境変数のプレフィックス: OPTUNA_

    Attributes:
        enabled: 最適化を有効にするかどうか
                 本番ではFalseにして固定パラメータを使用することが多い
        n_trials: 試行回数（探索するパラメータの組み合わせ数）
        timeout: 最適化のタイムアウト時間（秒）
    """
    model_config = SettingsConfigDict(env_prefix="OPTUNA_")

    enabled: bool = Field(default=False)
    n_trials: int = Field(default=50)
    timeout: int | None = Field(default=3600)  # 1時間


class EvaluationSettings(BaseSettings):
    """
    モデル評価設定

    Last Purchase Holdout評価の設定。
    環境変数のプレフィックス: EVAL_

    Attributes:
        k: MRR@K, Hit Rate@Kの K 値
           推薦リストの上位K件を評価対象とする
        n_splits: 交差検証の分割数
                 異なるランダムシードで複数回評価し平均を取る
        min_mrr: 許容される最小MRR値
                これを下回ると警告が出力される
        min_item_purchases: 評価対象とするアイテムの最小購入回数
                           2以上を指定すると、コールドアイテム問題を回避
                           （1回しか購入されていないアイテムは評価から除外）
    """
    model_config = SettingsConfigDict(env_prefix="EVAL_")

    k: int = Field(default=20)
    n_splits: int = Field(default=3)
    min_mrr: float = Field(default=0.05)
    min_item_purchases: int = Field(default=2)


class Settings(BaseSettings):
    """
    メインアプリケーション設定

    全ての設定をまとめて管理するルートクラス。
    .envファイルから環境変数を自動的に読み込む。

    Attributes:
        mysql: MySQL接続設定
        redis: Redis接続設定
        model: ALSモデル設定
        optuna: Optuna最適化設定
        evaluation: 評価設定
        data_dir: データファイルの保存ディレクトリ
        log_level: ログ出力レベル（DEBUG, INFO, WARNING, ERROR）

    Properties:
        raw_dir: 生データ保存ディレクトリ
        processed_dir: 処理済みデータ保存ディレクトリ
        models_dir: 学習済みモデル保存ディレクトリ
        watermark_path: watermark.jsonファイルのパス
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 各サービスの設定をネストして保持
    mysql: MySQLSettings = Field(default_factory=MySQLSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    optuna: OptunaSettings = Field(default_factory=OptunaSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)

    # 一般設定
    data_dir: Path = Field(default=Path("data"))
    log_level: str = Field(default="INFO")

    @property
    def raw_dir(self) -> Path:
        """生データディレクトリのパス"""
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """処理済みデータディレクトリのパス"""
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        """学習済みモデルディレクトリのパス"""
        return self.data_dir / "models"

    @property
    def watermark_path(self) -> Path:
        """増分抽出用watermarkファイルのパス"""
        return self.data_dir / "watermark.json"


def load_event_weights(path: Path | None = None) -> dict[str, Any]:
    """
    イベント重み設定をYAMLファイルから読み込む

    各イベントタイプ（いいね、購入、閲覧等）に対する
    重み、半減期、フロア値などの設定を読み込む。

    Args:
        path: YAMLファイルのパス。Noneの場合はデフォルトパスを使用

    Returns:
        イベント設定の辞書
        {
            "events": {
                "like": {"base_weight": 1.0, "half_life_days": 30, ...},
                "purchase_post": {"base_weight": 2.0, ...},
                ...
            }
        }
    """
    # デフォルトは config/event_weights.yaml
    if path is None:
        path = Path(__file__).parent / "event_weights.yaml"

    with open(path) as f:
        return yaml.safe_load(f)
