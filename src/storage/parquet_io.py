"""
Parquetファイル入出力モジュール

DataFrameをParquet形式で保存・読み込みする機能を提供する。
バッチパイプラインでの中間データの永続化に使用。

=== Parquet形式の特徴 ===
- 列指向フォーマット（分析クエリに最適）
- 高い圧縮率（Snappy圧縮で高速＆省スペース）
- スキーマ情報を内蔵（型情報を保持）
- pandasとの高い互換性

=== 使用するファイル ===
- events.parquet: 正規化済みイベントデータ
- interactions.parquet: スコア計算済みインタラクション

データフロー:
    events.parquet -> InteractionBuilder -> interactions.parquet
    interactions.parquet -> ALSTrainer -> モデル学習
"""
import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


class ParquetIO:
    """
    Parquetファイル入出力クラス

    DataFrameの保存と読み込みを一貫したインターフェースで提供。
    圧縮、メタデータ取得などの機能も含む。

    Attributes:
        base_dir: Parquetファイルの基準ディレクトリ
        DEFAULT_COMPRESSION: デフォルトの圧縮形式（snappy）

    使用例:
        parquet_io = ParquetIO(Path("data/processed"))
        parquet_io.write(df, "events.parquet")
        df = parquet_io.read("events.parquet")
    """

    # デフォルト圧縮形式
    # Snappy: 高速で適度な圧縮率、CPU負荷が低い
    DEFAULT_COMPRESSION = "snappy"

    def __init__(self, base_dir: Path | str) -> None:
        """
        ParquetIOを初期化

        Args:
            base_dir: Parquetファイルの基準ディレクトリ
                     存在しない場合は自動作成
        """
        self.base_dir = Path(base_dir)
        # ディレクトリを作成（存在しない場合）
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        df: pd.DataFrame,
        filename: str,
        compression: str | None = None,
    ) -> Path:
        """
        DataFrameをParquetファイルに保存

        処理フロー:
            1. 親ディレクトリを作成
            2. DataFrameをPyArrow Tableに変換
            3. 指定した圧縮形式でParquetファイルに書き込み

        Args:
            df: 保存するDataFrame
            filename: ファイル名（base_dirからの相対パス）
            compression: 圧縮形式（snappy, gzip, lz4, zstd, None）
                        Noneの場合はsnappyを使用

        Returns:
            書き込んだファイルの絶対パス

        圧縮形式の比較:
            - snappy: 高速、中圧縮（推奨）
            - gzip: 低速、高圧縮
            - lz4: 超高速、低圧縮
            - zstd: 中速、高圧縮
        """
        if compression is None:
            compression = self.DEFAULT_COMPRESSION

        # ファイルパスを構築
        filepath = self.base_dir / filename
        # 親ディレクトリを作成（ネストしたパスの場合）
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # DataFrameをPyArrow Tableに変換
        # preserve_index=False: pandasのインデックスは保存しない
        table = pa.Table.from_pandas(df, preserve_index=False)

        # Parquetファイルに書き込み
        pq.write_table(table, filepath, compression=compression)

        logger.info(f"Wrote {len(df)} rows to {filepath}")
        return filepath

    def read(self, filename: str) -> pd.DataFrame:
        """
        ParquetファイルをDataFrameとして読み込み

        Args:
            filename: ファイル名（base_dirからの相対パス）

        Returns:
            読み込んだDataFrame

        Raises:
            FileNotFoundError: ファイルが存在しない場合
        """
        filepath = self.base_dir / filename

        # ファイルの存在確認
        if not filepath.exists():
            raise FileNotFoundError(f"Parquet file not found: {filepath}")

        # PyArrowでParquetを読み込み、pandasに変換
        df = pq.read_table(filepath).to_pandas()
        logger.info(f"Read {len(df)} rows from {filepath}")
        return df

    def exists(self, filename: str) -> bool:
        """
        Parquetファイルの存在確認

        Args:
            filename: 確認するファイル名

        Returns:
            ファイルが存在する場合True
        """
        return (self.base_dir / filename).exists()

    def delete(self, filename: str) -> bool:
        """
        Parquetファイルを削除

        Args:
            filename: 削除するファイル名

        Returns:
            削除した場合True、存在しなかった場合False
        """
        filepath = self.base_dir / filename
        if filepath.exists():
            filepath.unlink()
            logger.info(f"Deleted {filepath}")
            return True
        return False

    def list_files(self, pattern: str = "*.parquet") -> list[Path]:
        """
        パターンにマッチするParquetファイルを列挙

        Args:
            pattern: globパターン（デフォルト: *.parquet）

        Returns:
            マッチするファイルパスのリスト

        使用例:
            # 全Parquetファイル
            files = parquet_io.list_files()

            # events_で始まるファイル
            files = parquet_io.list_files("events_*.parquet")
        """
        return list(self.base_dir.glob(pattern))

    def get_metadata(self, filename: str) -> dict:
        """
        Parquetファイルのメタデータを取得

        ファイルを完全に読み込まずにメタデータのみを取得。
        デバッグやファイル情報の確認に使用。

        Args:
            filename: メタデータを取得するファイル名

        Returns:
            メタデータ辞書:
                - num_rows: 行数
                - num_columns: 列数
                - num_row_groups: 行グループ数
                - created_by: 作成ライブラリ
                - schema: スキーマ情報

        Raises:
            FileNotFoundError: ファイルが存在しない場合
        """
        filepath = self.base_dir / filename

        if not filepath.exists():
            raise FileNotFoundError(f"Parquet file not found: {filepath}")

        # ParquetFileでメタデータのみを読み込み
        parquet_file = pq.ParquetFile(filepath)
        metadata = parquet_file.metadata

        return {
            # 総行数
            "num_rows": metadata.num_rows,
            # 列数
            "num_columns": metadata.num_columns,
            # 行グループ数（パーティション）
            "num_row_groups": metadata.num_row_groups,
            # 作成したライブラリ情報
            "created_by": metadata.created_by,
            # スキーマ（列名と型）
            "schema": [
                {"name": field.name, "type": str(field.type)}
                for field in parquet_file.schema_arrow
            ],
        }
