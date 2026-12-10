"""Core engine of the AI-Based IT Helpdesk Automation system.

Pipeline for every user message
-------------------------------
1. Small talk / ticket-status / "talk to a human" shortcuts
2. Multi-step AUTOMATION flows (password reset, account unlock) with OTP verification
3. NLP: ticket classification (TF-IDF + Logistic Regression) -> category + confidence
4. Retrieval: best-matching Knowledge-Base article (TF-IDF cosine similarity)
5. Decision: answer automatically when confident, otherwise ESCALATE to a human
6. Every issue is stored as a ticket in SQLite; user feedback closes the loop
"""
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.abspath(__file__))
CLF_PATH = os.path.join(BASE, "models", "classifier.joblib")
KB_PATH = os.path.join(BASE, "knowledge_base.json")
DEFAULT_DB = os.environ.get("HELPDESK_DB", os.path.join(BASE, "helpdesk.db"))

# --- decision thresholds (tune these and report the effect in your viva) -------
CLF_THRESHOLD = float(os.environ.get("CLF_THRESHOLD", 0.40))   # min classifier probability
SIM_THRESHOLD = float(os.environ.get("SIM_THRESHOLD", 0.08))   # min KB similarity
DEMO_MODE = os.environ.get("DEMO_MODE", "1") == "1"            # show OTP in chat (no SMS gateway)
OTP_MINUTES = 5

HIGH_WORDS = re.compile(
    r"\b(urgent|asap|immediately|emergency|production|everyone|all users|whole (office|lab|floor)|"
    r"deadline|exam|interview|presentation|client|ransom|hacked|stolen|lost)\b", re.I)
LOW_WORDS = re.compile(r"\b(how do i|how to|whenever|no rush|not urgent|want to|would like|need a new)\b", re.I)

CATEGORY_LABELS = {
    "network": "Network / VPN", "account_access": "Account & Access", "software": "Software",
    "hardware": "Hardware", "email": "Email & Calendar", "printer": "Printer & Scanner",
    "security": "Security Incident",
}

SEED_USERS = [  # demo directory so the password-reset automation has someone to act on
    ("rahul01", "Rahul Sharma", "rahul01@college.edu", "9876543210", 0),
    ("priya02", "Priya Verma", "priya02@college.edu", "9123456780", 1),   # already locked
    ("amit03", "Amit Singh", "amit03@college.edu", "9988776655", 0),
    ("neha04", "Neha Gupta", "neha04@college.edu", "9090909090", 0),
]


def _hash_password(password, salt=None):
    salt = salt or secrets.token_hex(8)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()
    return f"{salt}${digest}"


class Helpdesk:
    def __init__(self, db_path=None):
        self.db_path = db_path or DEFAULT_DB
        self._lock = threading.Lock()
        self.sessions = {}                       # session_id -> conversation state
        self._load_model()
        self._load_kb()
        self._init_db()

    # ------------------------------------------------------------------ setup
    def _load_model(self):
        if not os.path.exists(CLF_PATH):
            import train
            train.main(verbose=False)
        self.clf = joblib.load(CLF_PATH)

    def _load_kb(self):
        with open(KB_PATH, encoding="utf-8") as f:
            self.kb = json.load(f)
        docs = [f"{a['title']} {a['title']} {a['keywords']} {' '.join(a['steps'])}" for a in self.kb]
        self.kb_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.kb_matrix = self.kb_vec.fit_transform(docs)
        # If the deployed classifier uses sentence embeddings, also embed the KB so that articles can be
        # ranked by MEANING (not just shared words) inside the predicted category.
        self.kb_emb, self.emb = None, None
        try:
            import embedder
            if any(isinstance(s, embedder.EmbeddingVectorizer) for _, s in getattr(self.clf, "steps", [])):
                self.emb = embedder.EmbeddingVectorizer()
                self.kb_emb = self.emb.transform([f"{a['title']}. {a['keywords']}" for a in self.kb])
        except Exception as exc:                          # never let an optional feature break the app
            print(f"[helpdesk] embedding-based retrieval disabled: {exc}")
            self.kb_emb = self.emb = None

    @contextmanager
    def _conn(self):
        """Open a SQLite connection, commit on success and ALWAYS close it."""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._conn() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS users(
                username TEXT PRIMARY KEY, full_name TEXT, email TEXT, phone TEXT,
                password_hash TEXT, locked INTEGER DEFAULT 0, must_change INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS tickets(
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, username TEXT,
                text TEXT, category TEXT, priority TEXT, confidence REAL, kb_id TEXT,
                status TEXT, resolution TEXT, feedback TEXT, resolved_at TEXT);
            CREATE TABLE IF NOT EXISTS action_log(
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, username TEXT, action TEXT, detail TEXT);
            """)
            if c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
                for u, name, mail, phone, locked in SEED_USERS:
                    c.execute("INSERT INTO users VALUES(?,?,?,?,?,?,0)",
                              (u, name, mail, phone, _hash_password("Welcome@123"), locked))

    # --------------------------------------------------------------- NLP bits
    def classify(self, text):
        """Return (category, probability) of the most likely class."""
        probs = self.clf.predict_proba([text])[0]
        i = int(probs.argmax())
        return self.clf.classes_[i], float(probs[i])

    def retrieve(self, text, category=None):
        """Return (kb_article, kb_similarity).

        The article is chosen ONLY from the predicted category (the classifier is the better judge of
        the topic than shared words: "can't get online on my laptop" must not match 'lost laptop').
        Inside the category, articles are ranked by TF-IDF similarity, plus embedding similarity when
        the embedding model is deployed. kb_similarity (TF-IDF, best over the whole KB) is the second
        confidence gate: it is ~0 for off-topic text such as 'capital of france'.
        """
        sims = cosine_similarity(self.kb_vec.transform([text]), self.kb_matrix)[0]
        idx = [i for i, a in enumerate(self.kb) if a["category"] == category] if category else []
        if not idx:
            idx = list(range(len(self.kb)))
        score = sims[idx].copy()
        if self.kb_emb is not None:
            score = score + self.kb_emb[idx] @ self.emb.transform([text])[0]
        best = idx[int(score.argmax())]
        return self.kb[best], float(sims.max())

    @staticmethod
    def priority_of(text, category):
        if category == "security" or HIGH_WORDS.search(text):
            return "high"
        if LOW_WORDS.search(text):
            return "low"
        return "medium"

    # ---------------------------------------------------------------- tickets
    def create_ticket(self, username, text, category, priority, confidence,
                      status, resolution="", kb_id=None):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        resolved_at = now if status == "auto_resolved" else None
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO tickets(created_at,username,text,category,priority,confidence,kb_id,"
                "status,resolution,resolved_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (now, username, text, category, priority, round(confidence, 3), kb_id,
                 status, resolution, resolved_at))
            return cur.lastrowid

    def get_ticket(self, ticket_id):
        with self._conn() as c:
            row = c.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        return dict(row) if row else None

    def _log_action(self, username, action, detail):
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO action_log(ts,username,action,detail) VALUES(?,?,?,?)",
                      (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), username, action, detail))

    # --------------------------------------------------------------- feedback
    def feedback(self, ticket_id, resolved):
        """User says whether the automatic answer solved the problem."""
        t = self.get_ticket(ticket_id)
        if not t or t["status"] not in ("auto_answered",):
            return {"reply": "That ticket has already been updated.", "status": t["status"] if t else None}
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._conn() as c:
            if resolved:
                c.execute("UPDATE tickets SET status='auto_resolved', feedback='helpful', resolved_at=? WHERE id=?",
                          (now, ticket_id))
            else:
                c.execute("UPDATE tickets SET status='escalated', feedback='not_helpful' WHERE id=?", (ticket_id,))
        if resolved:
            return {"reply": f"Great, I've closed ticket #{ticket_id}. Anything else I can help with?",
                    "status": "auto_resolved"}
        return {"reply": (f"Sorry that didn't fix it. I've escalated ticket #{ticket_id} to the IT team "
                          f"({t['priority']} priority). A technician will contact you."),
                "status": "escalated"}

    # --------------------------------------------------------------- main API
    def handle_message(self, session_id, message):
        text = (message or "").strip()
        state = self.sessions.setdefault(session_id, {"flow": None, "username": None})
        if not text:
            return self._reply("Please type your IT issue and I'll try to help.")

        low = text.lower()

        # ---- 0. ongoing automation flow takes priority
        if state["flow"]:
            return self._continue_flow(state, text)

        # ---- 1. shortcuts
        if re.fullmatch(r"(hi+|hello+|hey+|good (morning|afternoon|evening)|namaste)\W*", low):
            return self._reply("Hello! I'm the IT Helpdesk assistant. Tell me what's wrong, e.g. "
                               "'VPN not connecting', 'printer offline' or 'reset my password'.")
        if re.search(r"\b(thanks|thank you|thx)\b", low) and len(low.split()) <= 6:
            return self._reply("You're welcome! Message me any time you need IT help.")
        if re.fullmatch(r"(bye|goodbye|see you)\W*", low):
            return self._reply("Goodbye! Have a great day.")

        m = re.search(r"(?:ticket|#)\s*#?(\d+)", low)
        if m and re.search(r"status|update|progress|check|track", low):
            return self._ticket_status(int(m.group(1)))

        if re.search(r"\b(human|agent|technician|engineer|real person|someone from it)\b", low) and \
                re.search(r"\b(talk|speak|connect|want|need|contact|call|transfer)\b", low):
            cat, prob = self.classify(text)
            return self._escalate(state, text, cat, prob,
                                  "Sure, I'll connect you with a human technician.")

        # ---- 2. automation flows
        action = self._detect_action(low)
        if action:
            state.update(flow="await_username", action=action, original=text, attempts=0)
            what = "reset your password" if action == "reset_password" else "unlock your account"
            return self._reply(f"I can {what} for you automatically. First, please send your "
                               f"user ID (for example: rahul01).", category="account_access",
                               automation=action)

        # ---- 3-5. classify -> retrieve -> decide
        cat, prob = self.classify(text)
        article, sim = self.retrieve(text, cat)
        priority = self.priority_of(text, cat)
        # confidence shown to the user/admin = classifier probability; KB similarity is a second gate
        if prob >= CLF_THRESHOLD and sim >= SIM_THRESHOLD:
            if cat == "security":
                return self._security_answer(state, text, cat, prob, article)
            tid = self.create_ticket(state["username"], text, cat, priority, prob,
                                     "auto_answered", article["title"], article["id"])
            return self._reply(
                f"This looks like a **{CATEGORY_LABELS.get(cat, cat)}** issue. Here is how to fix: "
                f"**{article['title']}**",
                steps=article["steps"], category=cat, confidence=prob, priority=priority,
                ticket_id=tid, needs_feedback=True, kb_title=article["title"])
        return self._escalate(state, text, cat, prob,
                              "I'm not confident I can solve this automatically, so I've passed it to a human.")

    # ----------------------------------------------------------- reply helpers
    @staticmethod
    def _reply(reply, **extra):
        out = {"reply": reply, "steps": [], "category": None, "confidence": None, "priority": None,
               "ticket_id": None, "needs_feedback": False, "automation": None, "kb_title": None}
        out.update(extra)
        return out

    def _escalate(self, state, text, cat, prob, lead):
        priority = self.priority_of(text, cat)
        tid = self.create_ticket(state["username"], text, cat, priority, prob, "escalated",
                                 "Escalated to human agent")
        return self._reply(f"{lead} Ticket **#{tid}** was created ({priority} priority, category: "
                           f"{CATEGORY_LABELS.get(cat, cat)}). You can ask 'status of ticket {tid}' later.",
                           category=cat, confidence=prob, priority=priority, ticket_id=tid)

    def _security_answer(self, state, text, cat, prob, article):
        """Security incidents: give immediate steps AND always open a high-priority ticket."""
        tid = self.create_ticket(state["username"], text, cat, "high", prob, "escalated",
                                 f"Immediate steps given: {article['title']}", article["id"])
        return self._reply(
            f"⚠️ This may be a **security incident**. Do these steps now: **{article['title']}**. "
            f"I've also raised high-priority ticket **#{tid}** for the security team.",
            steps=article["steps"], category=cat, confidence=prob, priority="high",
            ticket_id=tid, kb_title=article["title"])

    def _ticket_status(self, ticket_id):
        t = self.get_ticket(ticket_id)
        if not t:
            return self._reply(f"I couldn't find a ticket numbered {ticket_id}.")
        labels = {"auto_answered": "answer sent, waiting for your feedback", "auto_resolved": "resolved automatically",
                  "escalated": "escalated, waiting for a technician", "closed": "closed by a technician"}
        note = f" Technician note: {t['resolution']}" if t["status"] == "closed" and t["resolution"] else ""
        return self._reply(f"Ticket #{t['id']} ({t['category']}, {t['priority']} priority) is "
                           f"**{labels.get(t['status'], t['status'])}**.{note}", ticket_id=t["id"])

    # -------------------------------------------------------------- automation
    @staticmethod
    def _detect_action(low):
        if re.search(r"\b(hacked|suspicious|unknown|another country|compromised|phishing)\b", low):
            return None                                   # security issues must not auto-reset
        if "password" in low and re.search(r"forgot|forget|reset|change|remember|expired|recover|new password", low):
            return "reset_password"
        if "unlock" in low or (re.search(r"\blocked\b", low) and "account" in low):
            return "unlock_account"
        return None

    def _continue_flow(self, state, text):
        low = text.lower().strip()
        if low in ("cancel", "stop", "exit", "quit", "never mind", "nevermind"):
            state["flow"] = None
            return self._reply("Okay, I've cancelled that request. What else can I help with?")

        if state["flow"] == "await_username":
            username = re.sub(r"[^a-z0-9._-]", "", low.split()[-1]) if low.split() else ""
            with self._conn() as c:
                user = c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
            if not user:
                state["attempts"] += 1
                if state["attempts"] >= 3:
                    state["flow"] = None
                    return self._escalate(state, state["original"], "account_access", 0.0,
                                          "I couldn't verify your user ID after 3 tries.")
                return self._reply("I couldn't find that user ID. Please check it and send it again "
                                   "(or type 'cancel').")
            if state["action"] == "unlock_account" and not user["locked"]:
                state["flow"] = None
                return self._reply("That account is **not locked**. If you forgot the password, say "
                                   "'reset my password'.")
            otp = f"{secrets.randbelow(10**6):06d}"
            state.update(flow="await_otp", username=user["username"], otp=otp, attempts=0,
                         otp_expiry=datetime.now() + timedelta(minutes=OTP_MINUTES))
            print(f"[SMS-GATEWAY-MOCK] OTP for {user['username']}: {otp}")
            demo = f" (Demo mode - no real SMS is sent, your code is **{otp}**)" if DEMO_MODE else ""
            return self._reply(f"Thanks, {user['full_name']}. I sent a 6-digit verification code to your "
                               f"registered mobile ending **{user['phone'][-4:]}**.{demo} "
                               f"Please type the code here.", automation=state["action"])

        # state["flow"] == "await_otp"
        code = re.sub(r"\D", "", text)
        if datetime.now() > state["otp_expiry"]:
            state["flow"] = None
            return self._reply("That code has expired. Please start again, e.g. 'reset my password'.")
        if not secrets.compare_digest(code, state["otp"]):
            state["attempts"] += 1
            if state["attempts"] >= 3:
                state["flow"] = None
                self._log_action(state["username"], state["action"], "FAILED: too many wrong OTPs")
                return self._escalate(state, state["original"], "account_access", 0.0,
                                      "Too many wrong codes, so I've stopped for your safety.")
            return self._reply(f"That code is incorrect ({3 - state['attempts']} tries left).")

        # verified -> perform the action
        username, action = state["username"], state["action"]
        if action == "reset_password":
            temp = "Tmp@" + secrets.token_urlsafe(6)
            with self._lock, self._conn() as c:
                c.execute("UPDATE users SET password_hash=?, locked=0, must_change=1 WHERE username=?",
                          (_hash_password(temp), username))
            result = (f"Your password has been reset. Temporary password: **{temp}** - you will be asked "
                      f"to change it at your next login. (In production this would be delivered by "
                      f"email/SMS, not shown in chat.)")
            resolution = "Password reset by automation after OTP verification"
        else:
            with self._lock, self._conn() as c:
                c.execute("UPDATE users SET locked=0 WHERE username=?", (username,))
            result = "Your account has been **unlocked**. You can log in again now."
            resolution = "Account unlocked by automation after OTP verification"
        self._log_action(username, action, resolution)
        tid = self.create_ticket(username, state["original"], "account_access", "medium", 1.0,
                                 "auto_resolved", resolution)
        state.update(flow=None, otp=None)
        return self._reply(f"{result} Ticket **#{tid}** recorded as resolved.",
                           category="account_access", confidence=1.0, priority="medium",
                           ticket_id=tid, automation=action)

    # --------------------------------------------------------------- admin API
    def list_tickets(self, status=None, limit=200):
        q, args = "SELECT * FROM tickets", []
        if status:
            q += " WHERE status=?"
            args.append(status)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def close_ticket(self, ticket_id, note):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._conn() as c:
            n = c.execute("UPDATE tickets SET status='closed', resolution=?, resolved_at=? "
                          "WHERE id=? AND status IN ('escalated','auto_answered')",
                          (note or "Resolved by technician", now, ticket_id)).rowcount
        return n > 0

    def stats(self):
        with self._conn() as c:
            one = lambda q, *a: c.execute(q, a).fetchone()[0]
            total = one("SELECT COUNT(*) FROM tickets")
            by_status = {r[0]: r[1] for r in c.execute("SELECT status, COUNT(*) FROM tickets GROUP BY status")}
            by_cat = {r[0]: r[1] for r in c.execute("SELECT category, COUNT(*) FROM tickets GROUP BY category")}
            by_pri = {r[0]: r[1] for r in c.execute("SELECT priority, COUNT(*) FROM tickets GROUP BY priority")}
            avg_conf = one("SELECT AVG(confidence) FROM tickets")
            res_min = one("SELECT AVG((julianday(resolved_at)-julianday(created_at))*1440) FROM tickets "
                          "WHERE status='auto_resolved'")
            fb_up = one("SELECT COUNT(*) FROM tickets WHERE feedback='helpful'")
            fb_down = one("SELECT COUNT(*) FROM tickets WHERE feedback='not_helpful'")
        done = by_status.get("auto_resolved", 0) + by_status.get("escalated", 0) + by_status.get("closed", 0)
        return {
            "total": total, "by_status": by_status, "by_category": by_cat, "by_priority": by_pri,
            "auto_resolution_rate": round(100 * by_status.get("auto_resolved", 0) / done, 1) if done else 0.0,
            "escalation_rate": round(100 * (by_status.get("escalated", 0) + by_status.get("closed", 0)) / done, 1) if done else 0.0,
            "avg_confidence": round(avg_conf or 0.0, 3),
            "avg_auto_resolution_minutes": round(res_min or 0.0, 2),
            "feedback_helpful": fb_up, "feedback_not_helpful": fb_down,
        }
