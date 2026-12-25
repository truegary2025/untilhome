#!/usr/bin/env python3
"""UntilHome demo API — Python stdlib only, SQLite storage, hash-chained ledger.

Env: PORT (default 18810), DB_PATH (default ./untilhome.db),
     PETS_JSON (default ../site/pets.json), CORS_ORIGIN (default *;
     tighten to https://untilhome.floweropen.cloud in production).
"""
import hashlib, html, json, os, re, sqlite3, threading, time
from collections import defaultdict, deque
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, unquote

PORT = int(os.environ.get("PORT", "18810"))
DB_PATH = os.environ.get("DB_PATH", os.path.join(os.path.dirname(__file__), "untilhome.db"))
PETS_JSON = os.environ.get("PETS_JSON", os.path.join(os.path.dirname(__file__), "..", "site", "pets.json"))
CORS_ORIGIN = os.environ.get("CORS_ORIGIN", "*")
GENESIS = "untilhome-genesis"
AMOUNTS = {15, 30, 50}
RATE_LIMIT = 10          # POSTs per IP per minute
_lock = threading.Lock()
_hits = defaultdict(deque)

try:
    PETS = {p["id"]: p for p in json.load(open(PETS_JSON))}
except Exception:
    PETS = {}


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def entry_string(prev, date, sponsor, pet, risk, amount, status):
    return "|".join([prev, date, sponsor, pet, str(risk), str(amount), status])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS ledger(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT, sponsor TEXT, pet_id TEXT, pet TEXT, species TEXT,
            risk INTEGER, amount INTEGER, status TEXT,
            prev_hash TEXT, hash TEXT, created_at TEXT)""")
        if c.execute("SELECT COUNT(*) FROM ledger").fetchone()[0] == 0 and PETS:
            names = ["Aina R.", "Daniel T.", "Mei L.", "Sarah K.", "Raj P.", "Grace W.", "Tom H.", "Priya N."]
            amounts = [15, 30, 15, 50, 15, 30, 15, 15]
            pets = sorted(PETS.values(), key=lambda p: -p["risk"])[:8]
            prev = GENESIS
            for i, p in enumerate(pets):
                date = (datetime.now(timezone.utc) - timedelta(hours=7 * i)).date().isoformat()
                risk = round(p["risk"] * 100)
                status = "Allocated to rescuer"
                h = sha(entry_string(prev, date, names[i], p["name"], risk, amounts[i], status))
                c.execute("INSERT INTO ledger(date,sponsor,pet_id,pet,species,risk,amount,status,prev_hash,hash,created_at)"
                          " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                          (date, names[i], p["id"], p["name"], p["species"], risk, amounts[i],
                           status, prev, h, datetime.now(timezone.utc).isoformat()))
                prev = h


def rows():
    with db() as c:
        return [dict(r) for r in c.execute("SELECT * FROM ledger ORDER BY id")]


def verify():
    prev = GENESIS
    for i, r in enumerate(rows()):
        if r["prev_hash"] != prev or sha(entry_string(
                prev, r["date"], r["sponsor"], r["pet"], r["risk"], r["amount"], r["status"])) != r["hash"]:
            return {"intact": False, "broken_at": i, "broken_id": r["id"], "records": len(rows())}
        prev = r["hash"]
    return {"intact": True, "broken_at": None, "records": len(rows())}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", CORS_ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_json(204, {})

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self.send_json(200, {"ok": True, "service": "untilhome-api", "records": len(rows())})
        if path == "/api/ledger":
            return self.send_json(200, {"entries": rows()})
        if path == "/api/ledger/verify":
            return self.send_json(200, verify())
        m = re.match(r"^/api/journey/([\w-]+)$", path)
        if m:
            pid = unquote(m.group(1))
            pet = PETS.get(pid)
            if not pet:
                return self.send_json(404, {"error": "unknown pet_id"})
            mine = [r for r in rows() if r["pet_id"] == pid]
            total = sum(r["amount"] for r in mine)
            milestones = [
                {"label": "Listed & wait-risk scored", "done": True},
                {"label": "First virtual foster", "done": len(mine) > 0},
                {"label": "Monthly photo & health update", "done": len(mine) > 0},
                {"label": "Adopted — sponsorship rolls to next pet", "done": False},
            ]
            return self.send_json(200, {"pet_id": pid, "pet": pet["name"], "species": pet["species"],
                                        "risk": round(pet["risk"] * 100), "sponsors": len(mine),
                                        "monthly_rm": total, "milestones": milestones,
                                        "sponsorships": mine})
        return self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/sponsorships":
            return self.send_json(404, {"error": "not found"})
        ip = self.headers.get("X-Forwarded-For", self.client_address[0]).split(",")[0].strip()
        now = time.time()
        with _lock:
            q = _hits[ip]
            while q and q[0] < now - 60:
                q.popleft()
            if len(q) >= RATE_LIMIT:
                return self.send_json(429, {"error": "rate limit: max %d sponsorships/min" % RATE_LIMIT})
            q.append(now)
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 4096)
            data = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self.send_json(400, {"error": "invalid JSON"})
        pet = PETS.get(str(data.get("pet_id", "")))
        if not pet:
            return self.send_json(400, {"error": "unknown pet_id"})
        amount = data.get("amount_rm")
        if amount not in AMOUNTS:
            return self.send_json(400, {"error": "amount_rm must be one of 15, 30, 50"})
        name = html.escape(str(data.get("sponsor_name", "")).strip())[:40]
        if not name:
            name = "A kind sponsor"
        date = datetime.now(timezone.utc).date().isoformat()
        risk = round(pet["risk"] * 100)
        status = "Allocated to rescuer"
        with _lock, db() as c:
            last = c.execute("SELECT hash FROM ledger ORDER BY id DESC LIMIT 1").fetchone()
            prev = last["hash"] if last else GENESIS
            h = sha(entry_string(prev, date, name, pet["name"], risk, amount, status))
            cur = c.execute("INSERT INTO ledger(date,sponsor,pet_id,pet,species,risk,amount,status,prev_hash,hash,created_at)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                            (date, name, pet["id"], pet["name"], pet["species"], risk, amount,
                             status, prev, h, datetime.now(timezone.utc).isoformat()))
            rec = dict(c.execute("SELECT * FROM ledger WHERE id=?", (cur.lastrowid,)).fetchone())
        return self.send_json(201, {"record": rec})


if __name__ == "__main__":
    init_db()
    print(f"untilhome-api on :{PORT} db={DB_PATH} pets={len(PETS)}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
