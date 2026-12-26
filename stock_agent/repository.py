import hashlib,json,sqlite3
from datetime import datetime,timezone
from pathlib import Path

def digest(report):
    return hashlib.sha256(json.dumps(report,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def connect(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(path,timeout=10)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    c.executescript("""
      CREATE TABLE IF NOT EXISTS stocks(ticker TEXT PRIMARY KEY);
      CREATE TABLE IF NOT EXISTS research_reports(
        report_id INTEGER PRIMARY KEY, ticker TEXT REFERENCES stocks(ticker), version INTEGER NOT NULL,
        as_of TEXT NOT NULL, mode TEXT NOT NULL, run_id TEXT UNIQUE NOT NULL, hash TEXT NOT NULL,
        approval_time TEXT NOT NULL, report_json TEXT NOT NULL, UNIQUE(ticker,version));
      CREATE TABLE IF NOT EXISTS research_sources(
        report_id INTEGER REFERENCES research_reports(report_id), source_id TEXT, source_json TEXT NOT NULL,
        PRIMARY KEY(report_id,source_id));
      CREATE TABLE IF NOT EXISTS research_reviews(
        run_id TEXT NOT NULL, draft_hash TEXT NOT NULL, decision TEXT NOT NULL, comments TEXT,
        reviewed_at TEXT NOT NULL, PRIMARY KEY(run_id,draft_hash,decision));
    """)
    return c

def review(path,run_id,report,decision,comments=""):
    with connect(path) as c:
        c.execute("INSERT OR IGNORE INTO research_reviews VALUES(?,?,?,?,?)",
                  (run_id,digest(report),decision,comments,datetime.now(timezone.utc).isoformat()))

def publish(path,state):
    report=state["draft"]; h=digest(report)
    if state.get("approval_hash")!=h: raise ValueError("Exact report has not been approved.")
    with connect(path) as c:
        c.execute("BEGIN IMMEDIATE")
        approved=c.execute("SELECT 1 FROM research_reviews WHERE run_id=? AND draft_hash=? AND decision='approve'",(state["run_id"],h)).fetchone()
        if not approved: raise ValueError("Approval record missing.")
        old=c.execute("SELECT report_id,hash FROM research_reports WHERE run_id=?",(state["run_id"],)).fetchone()
        if old:
            if old["hash"]!=h: raise ValueError("Different version requires new run")
            return old["report_id"]
        ticker=state["ticker"]
        c.execute("INSERT OR IGNORE INTO stocks VALUES(?)",(ticker,))
        version=c.execute("SELECT COALESCE(MAX(version),0)+1 FROM research_reports WHERE ticker=?",(ticker,)).fetchone()[0]
        now=datetime.now(timezone.utc).isoformat()
        rid=c.execute("INSERT INTO research_reports(ticker,version,as_of,mode,run_id,hash,approval_time,report_json) VALUES(?,?,?,?,?,?,?,?)",
            (ticker,version,state["as_of"],state["mode"],state["run_id"],h,now,json.dumps(report,ensure_ascii=False))).lastrowid
        c.executemany("INSERT INTO research_sources VALUES(?,?,?)",[(rid,e["id"],json.dumps(e,ensure_ascii=False)) for e in state["evidence"]])
        return rid

def reports(path):
    with connect(path) as c:
        return [{**dict(x),"report":json.loads(x["report_json"])} for x in c.execute("SELECT * FROM research_reports ORDER BY report_id DESC")]

def sources(path,rid):
    with connect(path) as c:
        return [json.loads(x[0]) for x in c.execute("SELECT source_json FROM research_sources WHERE report_id=?",(rid,))]

def previous_report(path,ticker,mode):
    with connect(path) as c:
        row=c.execute("SELECT report_id,version,as_of,report_json FROM research_reports WHERE ticker=? AND mode=? ORDER BY version DESC LIMIT 1",(ticker,mode)).fetchone()
        return dict(row) if row else None
