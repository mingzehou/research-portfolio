"""SQLite persistence for session-scoped workspace state."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def uid():
    return uuid.uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'workspace.sqlite3'
        with self.connect() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, title TEXT, created TEXT);
                CREATE TABLE IF NOT EXISTS files(id TEXT PRIMARY KEY, session TEXT, name TEXT,
                    content TEXT, sha256 TEXT, created TEXT);
                CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY, session TEXT, payload TEXT,
                    status TEXT, created TEXT);
                CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, session TEXT, plan_id TEXT,
                    payload TEXT, created TEXT);
                CREATE TABLE IF NOT EXISTS messages(id TEXT PRIMARY KEY, session TEXT, role TEXT,
                    content TEXT, created TEXT);
                CREATE TABLE IF NOT EXISTS installations(slug TEXT PRIMARY KEY, enabled INTEGER,
                    installed INTEGER, manifest TEXT, sha256 TEXT);
                CREATE TABLE IF NOT EXISTS skill_events(id TEXT PRIMARY KEY, slug TEXT NOT NULL,
                    event TEXT NOT NULL, version TEXT NOT NULL, sha256 TEXT NOT NULL,
                    details TEXT NOT NULL, created TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS idx_skill_events_slug ON skill_events(slug,created DESC);
                CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, session TEXT, name TEXT,
                    sha256 TEXT, content TEXT, created TEXT, UNIQUE(session,name));
                CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, document TEXT, session TEXT,
                    parent_text TEXT, text TEXT, tokens TEXT, embedding TEXT, model TEXT);
            ''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self, sql, args=()):
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, args)]

    def one(self, sql, args=()):
        rows = self.rows(sql, args)
        return rows[0] if rows else None

    def execute(self, sql, args=()):
        with self.connect() as db:
            return db.execute(sql, args).rowcount

    def session(self, session_id):
        if not self.one('SELECT id FROM sessions WHERE id=?', (session_id,)):
            raise ValueError('会话不存在，请创建一个会话。')

    def create_session(self, title='新的研究任务'):
        item = {'id': uid(), 'title': title[:100], 'created': now()}
        self.execute('INSERT INTO sessions VALUES(?,?,?)', tuple(item.values()))
        return item

    def message(self, session, role, content):
        self.execute('INSERT INTO messages VALUES(?,?,?,?,?)', (uid(), session, role, content, now()))

    def snapshot(self, session):
        self.session(session)
        return {
            'files': self.rows('SELECT id,name,sha256,created FROM files WHERE session=? ORDER BY created', (session,)),
            'plans': [dict(json.loads(p['payload']), status=p['status']) for p in self.rows(
                'SELECT * FROM plans WHERE session=? ORDER BY created DESC', (session,))],
            'runs': [json.loads(r['payload']) for r in self.rows('SELECT * FROM runs WHERE session=? ORDER BY created DESC', (session,))],
            'messages': self.rows('SELECT role,content,created FROM messages WHERE session=? ORDER BY created', (session,)),
            'documents': self.rows('SELECT id,name,sha256,created FROM documents WHERE session=? ORDER BY created', (session,)),
        }
