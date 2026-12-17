"""Database adapter: SQLite for local development; PostgreSQL for cloud."""
import sqlite3
from contextlib import contextmanager
from threading import Lock

class DuplicateRecord(Exception):
    pass

class PostgresConnection:
    def __init__(self, connection):
        self.connection = connection
    def execute(self, sql, params=()):
        # All queries are internal constants, never user-provided SQL.
        return self.connection.execute(sql.replace('?', '%s'), params)

class Store:
    def __init__(self, path, database_url=None):
        self.path = path
        self.database_url = database_url
        self.write_lock = Lock()
        if database_url:
            import psycopg
            from psycopg.rows import dict_row
            self.driver = psycopg
            self.row_factory = dict_row
        else:
            self.driver = sqlite3
    @contextmanager
    def connect(self):
        if self.database_url:
            with self.driver.connect(self.database_url, row_factory=self.row_factory, connect_timeout=5) as conn:
                try:
                    yield PostgresConnection(conn)
                except self.driver.IntegrityError as exc:
                    raise DuplicateRecord() from exc
        else:
            db = sqlite3.connect(self.path, timeout=10)
            db.row_factory = sqlite3.Row
            try:
                with db:
                    yield db
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecord() from exc
            finally:
                db.close()
