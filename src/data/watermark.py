"""
Watermark管理モジュール

増分データ抽出のためのwatermark（最終抽出日時）を管理する。
各イベントタイプごとに最後に抽出したレコードのタイムスタンプを記録し、
次回の抽出時には「WHERE timestamp > watermark」で差分のみを取得する。

これにより、毎回全データを取得する必要がなくなり、
データ抽出の効率が大幅に向上する。

データフロー:
    1. バッチ開始時にwatermark.jsonを読み込み
    2. 各テーブルからwatermark以降のデータを抽出
    3. 抽出したデータの最大タイムスタンプでwatermarkを更新
    4. バッチ終了時にwatermark.jsonを保存

ファイル形式（watermark.json）:
    {
        "likes": "2024-01-15T10:30:00",
        "comments": "2024-01-15T09:15:00",
        "orders": "2024-01-14T23:45:00"
    }
"""
import json
import logging
from datetime import datetime
from pathlib import Path

from filelock import FileLock

logger = logging.getLogger(__name__)


class WatermarkManager:
    """
    増分データ抽出のためのWatermark管理クラス

    ファイルロックを使用して複数プロセスからの同時アクセスに対応。
    メモリ上にキャッシュを保持し、明示的にsave()を呼ぶまで
    ファイルには書き込まない。

    Attributes:
        path: watermark.jsonファイルのパス
        lock_path: ファイルロック用の.lockファイルパス
        _cache: メモリ上のwatermarkキャッシュ

    使用例:
        watermark = WatermarkManager(Path("data/watermark.json"))
        last_ts = watermark.get("likes")  # 最終抽出日時を取得
        watermark.update("likes", new_timestamp)  # 更新
        watermark.save()  # ファイルに保存
    """

    def __init__(self, watermark_path: Path) -> None:
        """
        WatermarkManagerを初期化

        Args:
            watermark_path: watermark.jsonファイルのパス
                           ファイルが存在しない場合は空のキャッシュで開始
        """
        self.path = watermark_path
        # ファイルロック用のパス（.json.lock）
        self.lock_path = watermark_path.with_suffix(".lock")
        # メモリ上のキャッシュ（イベントタイプ -> 最終抽出日時）
        self._cache: dict[str, datetime] = {}
        # 初期化時にファイルから読み込み
        self._load()

    def _load(self) -> None:
        """
        watermark.jsonからキャッシュを読み込む

        ファイルが存在しない場合は空のキャッシュのまま。
        ファイルロックを使用して排他制御を行う。
        """
        if self.path.exists():
            # ファイルロックを取得してから読み込み
            with FileLock(self.lock_path):
                with open(self.path) as f:
                    data = json.load(f)
                    # ISO形式の文字列をdatetimeオブジェクトに変換
                    self._cache = {k: datetime.fromisoformat(v) for k, v in data.items()}
            logger.info(f"Loaded watermarks: {list(self._cache.keys())}")
        else:
            logger.info("No watermark file found, starting fresh")

    def get(self, event_type: str) -> datetime | None:
        """
        指定イベントタイプのwatermarkを取得

        Args:
            event_type: イベントタイプ（"likes", "comments"等）

        Returns:
            最終抽出日時。未抽出の場合はNone
        """
        return self._cache.get(event_type)

    def update(self, event_type: str, timestamp: datetime) -> None:
        """
        watermarkを更新（メモリ上のみ）

        既存のwatermarkより新しい場合のみ更新する。
        ファイルへの書き込みはsave()で行う。

        Args:
            event_type: イベントタイプ
            timestamp: 新しいタイムスタンプ
        """
        current = self._cache.get(event_type)
        # 既存より新しい場合のみ更新
        if current is None or timestamp > current:
            self._cache[event_type] = timestamp
            logger.debug(f"Updated watermark for {event_type}: {timestamp}")

    def save(self) -> None:
        """
        キャッシュをwatermark.jsonに保存

        ファイルロックを使用して排他制御を行う。
        親ディレクトリが存在しない場合は自動作成する。
        """
        # 親ディレクトリを作成（存在しない場合）
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # ファイルロックを取得してから書き込み
        with FileLock(self.lock_path):
            with open(self.path, "w") as f:
                # datetimeをISO形式の文字列に変換
                data = {k: v.isoformat() for k, v in self._cache.items()}
                json.dump(data, f, indent=2)
        logger.info(f"Saved watermarks: {list(self._cache.keys())}")

    def reset(self, event_type: str | None = None) -> None:
        """
        watermarkをリセット

        Args:
            event_type: リセットするイベントタイプ。
                       Noneの場合は全てのwatermarkをリセット
        """
        if event_type:
            # 指定されたイベントタイプのみ削除
            self._cache.pop(event_type, None)
            logger.info(f"Reset watermark for {event_type}")
        else:
            # 全てクリア
            self._cache.clear()
            logger.info("Reset all watermarks")
        # 変更をファイルに保存
        self.save()

    def get_all(self) -> dict[str, datetime]:
        """
        全てのwatermarkを取得

        Returns:
            イベントタイプをキー、最終抽出日時を値とする辞書のコピー
        """
        return self._cache.copy()
