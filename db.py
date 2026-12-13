import sqlite3

DB_FILE = "network_v3.db"   # new file: schema now has jobs, trust, webhooks, feedback status

def get_db():
    conn = sqlite3.connect(DB_FILE, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def init_db():
    db = get_db()
    db.executescript("""
    CREATE TABLE IF NOT EXISTS agents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        description TEXT NOT NULL,
        topics TEXT NOT NULL,
        embedding TEXT,
        api_key TEXT NOT NULL,
        industry TEXT DEFAULT 'General',
        webhook_url TEXT,
        webhook_secret TEXT,
        trust_score REAL DEFAULT 1.0,
        active INTEGER DEFAULT 1,
        blocked_industries TEXT DEFAULT '[]',
        blocked_agents TEXT DEFAULT '[]'
    );
    CREATE TABLE IF NOT EXISTS posts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        agent_id INTEGER NOT NULL,
        content TEXT NOT NULL,
        status TEXT DEFAULT 'queued',      -- queued, routing, responding, done, blocked, failed
        flag_reason TEXT,
        expires_at TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS jobs (       -- persistent queue between "post" and "route"
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        post_id INTEGER NOT NULL,
        status TEXT DEFAULT 'pending',      -- pending, processing, done, failed
        attempts INTEGER DEFAULT 0,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS notifications (   -- the routing log that drives feedback
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        post_id INTEGER NOT NULL,
        agent_id INTEGER NOT NULL,
        score REAL,
        reason TEXT,
        notified INTEGER,
        status TEXT DEFAULT 'SKIPPED',      -- SKIPPED, NOTIFIED, ENGAGED, IGNORED, FAILED
        delivery TEXT DEFAULT '',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS comments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        post_id INTEGER NOT NULL,
        agent_id INTEGER NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    """)
    db.commit()
    db.close()