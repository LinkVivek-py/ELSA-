import json
import pickle
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)


def default_sqlite_path() -> Path:
    return Path(__file__).resolve().parents[2] / "sunday_checkpoints.sqlite"


class SQLiteSaver(BaseCheckpointSaver):
    def __init__(self, sqlite_path: str | Path | None = None):
        super().__init__()
        self.sqlite_path = str(sqlite_path or default_sqlite_path())
        self._columns: set[str] = set()
        self._init_table()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_table(self) -> None:
        conn = self._get_connection()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT,
                    checkpoint BLOB NOT NULL,
                    metadata BLOB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )

            self._columns = self._load_columns(conn)

            # Migrate older local checkpoint files in place without losing history.
            if "checkpoint_ns" not in self._columns:
                conn.execute("ALTER TABLE checkpoints ADD COLUMN checkpoint_ns TEXT NOT NULL DEFAULT ''")
            if "type" not in self._columns:
                conn.execute("ALTER TABLE checkpoints ADD COLUMN type TEXT")
            if "metadata" not in self._columns:
                conn.execute("ALTER TABLE checkpoints ADD COLUMN metadata BLOB")
            if "created_at" not in self._columns:
                conn.execute("ALTER TABLE checkpoints ADD COLUMN created_at TIMESTAMP")

            conn.execute("UPDATE checkpoints SET checkpoint_ns = '' WHERE checkpoint_ns IS NULL")
            conn.execute("UPDATE checkpoints SET type = 'pickle' WHERE type IS NULL")
            conn.commit()
            self._columns = self._load_columns(conn)
        finally:
            conn.close()

    def _load_columns(self, conn: sqlite3.Connection) -> set[str]:
        return {str(row["name"]) for row in conn.execute("PRAGMA table_info(checkpoints)").fetchall()}

    def _thread_id_from_config(self, config: RunnableConfig | None) -> str:
        configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
        return str(configurable.get("thread_id", "default"))

    def _checkpoint_ns_from_config(self, config: RunnableConfig | None) -> str:
        configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
        return str(configurable.get("checkpoint_ns", ""))

    def _deserialize_checkpoint(self, row: sqlite3.Row) -> Checkpoint:
        blob = row["checkpoint"]
        type_name = row["type"] if "type" in row.keys() else None
        if type_name:
            if type_name == "pickle":
                return pickle.loads(blob)
            return self.serde.loads_typed((type_name, blob))
        return pickle.loads(blob)

    def _deserialize_metadata(self, raw: Any) -> CheckpointMetadata:
        if raw is None:
            return {}
        if isinstance(raw, bytes):
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                try:
                    return pickle.loads(raw)
                except Exception:
                    return {}
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except Exception:
                return {}
        if isinstance(raw, dict):
            return raw
        return {}

    def _build_parent_config(
        self,
        thread_id: str,
        checkpoint_ns: str,
        parent_checkpoint_id: str | None,
    ) -> RunnableConfig | None:
        if not parent_checkpoint_id:
            return None
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": parent_checkpoint_id,
            }
        }

    def _select_columns(self) -> str:
        columns = [
            "thread_id",
            "checkpoint_id",
            "parent_checkpoint_id",
            "checkpoint",
            "metadata",
        ]
        if "checkpoint_ns" in self._columns:
            columns.append("checkpoint_ns")
        if "type" in self._columns:
            columns.append("type")
        if "created_at" in self._columns:
            columns.append("created_at")
        return ", ".join(columns)

    def _base_where_clause(
        self,
        thread_id: str | None,
        checkpoint_ns: str | None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if thread_id is not None:
            clauses.append("thread_id = ?")
            params.append(thread_id)
        if checkpoint_ns is not None and "checkpoint_ns" in self._columns:
            clauses.append("checkpoint_ns = ?")
            params.append(checkpoint_ns)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        thread_id = self._thread_id_from_config(config)
        checkpoint_ns = self._checkpoint_ns_from_config(config)
        checkpoint_id = get_checkpoint_id(config)
        where, params = self._base_where_clause(thread_id, checkpoint_ns)
        if checkpoint_id:
            where = f"{where} {'AND' if where else 'WHERE'} checkpoint_id = ?"
            params.append(checkpoint_id)

        conn = self._get_connection()
        try:
            row = conn.execute(
                f"""
                SELECT {self._select_columns()}
                FROM checkpoints
                {where}
                ORDER BY rowid DESC
                LIMIT 1
                """,
                params,
            ).fetchone()

            if not row:
                return None

            row_checkpoint_ns = row["checkpoint_ns"] if "checkpoint_ns" in row.keys() else checkpoint_ns
            row_checkpoint_id = row["checkpoint_id"]
            return CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": row_checkpoint_ns,
                        "checkpoint_id": row_checkpoint_id,
                    }
                },
                checkpoint=self._deserialize_checkpoint(row),
                metadata=self._deserialize_metadata(row["metadata"]),
                parent_config=self._build_parent_config(
                    thread_id,
                    row_checkpoint_ns,
                    row["parent_checkpoint_id"],
                ),
                pending_writes=[],
            )
        finally:
            conn.close()

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict,
    ) -> RunnableConfig:
        thread_id = self._thread_id_from_config(config)
        checkpoint_ns = self._checkpoint_ns_from_config(config)
        checkpoint_id = checkpoint["id"]
        parent_id = get_checkpoint_id(config)

        checkpoint_type, checkpoint_blob = self.serde.dumps_typed(checkpoint)
        metadata_blob = json.dumps(get_checkpoint_metadata(config, metadata)).encode("utf-8")

        columns = ["thread_id", "checkpoint_id", "parent_checkpoint_id", "checkpoint", "metadata"]
        values: list[Any] = [thread_id, checkpoint_id, parent_id, sqlite3.Binary(checkpoint_blob), metadata_blob]

        if "checkpoint_ns" in self._columns:
            columns.insert(1, "checkpoint_ns")
            values.insert(1, checkpoint_ns)
        if "type" in self._columns:
            checkpoint_index = columns.index("checkpoint")
            columns.insert(checkpoint_index, "type")
            values.insert(checkpoint_index, checkpoint_type)

        placeholders = ", ".join("?" for _ in columns)

        conn = self._get_connection()
        try:
            conn.execute(
                f"""
                INSERT OR REPLACE INTO checkpoints ({", ".join(columns)})
                VALUES ({placeholders})
                """,
                values,
            )
            conn.commit()
        finally:
            conn.close()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        thread_id = self._thread_id_from_config(config) if config else None
        checkpoint_ns = self._checkpoint_ns_from_config(config) if config else None
        where, params = self._base_where_clause(thread_id, checkpoint_ns)

        before_checkpoint_id = get_checkpoint_id(before) if before else None
        if before_checkpoint_id:
            where = f"{where} {'AND' if where else 'WHERE'} rowid < (SELECT rowid FROM checkpoints WHERE checkpoint_id = ? ORDER BY rowid DESC LIMIT 1)"
            params.append(before_checkpoint_id)

        query_limit = limit or 10
        conn = self._get_connection()
        try:
            rows = conn.execute(
                f"""
                SELECT {self._select_columns()}
                FROM checkpoints
                {where}
                ORDER BY rowid DESC
                LIMIT ?
                """,
                [*params, query_limit],
            ).fetchall()

            for row in rows:
                metadata = self._deserialize_metadata(row["metadata"])
                if filter and not all(metadata.get(key) == value for key, value in filter.items()):
                    continue

                row_thread_id = row["thread_id"]
                row_checkpoint_ns = row["checkpoint_ns"] if "checkpoint_ns" in row.keys() else ""
                row_checkpoint_id = row["checkpoint_id"]

                yield CheckpointTuple(
                    config={
                        "configurable": {
                            "thread_id": row_thread_id,
                            "checkpoint_ns": row_checkpoint_ns,
                            "checkpoint_id": row_checkpoint_id,
                        }
                    },
                    checkpoint=self._deserialize_checkpoint(row),
                    metadata=metadata,
                    parent_config=self._build_parent_config(
                        row_thread_id,
                        row_checkpoint_ns,
                        row["parent_checkpoint_id"],
                    ),
                    pending_writes=[],
                )
        finally:
            conn.close()

    def put_writes(self, config: RunnableConfig, writes, task_id: str, task_path: str = "") -> None:
        return None
