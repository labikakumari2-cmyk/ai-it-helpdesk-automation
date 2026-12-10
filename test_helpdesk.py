"""Automated tests: run with  python test_helpdesk.py   (or: python -m pytest)"""
import os
import re
import tempfile
import unittest

os.environ["HELPDESK_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")

import app as app_module  # noqa: E402
from helpdesk import Helpdesk  # noqa: E402


class HelpdeskTests(unittest.TestCase):
    def setUp(self):
        self.bot = Helpdesk(os.path.join(tempfile.mkdtemp(), "t.db"))

    def test_classification_and_kb_answer(self):
        r = self.bot.handle_message("s1", "my vpn is not connecting from home")
        self.assertEqual(r["category"], "network")
        self.assertTrue(r["steps"])
        self.assertTrue(r["needs_feedback"])
        self.assertIsNotNone(r["ticket_id"])

    def test_article_always_comes_from_predicted_category(self):
        # regression: "laptop" in a network issue used to pull in the 'lost or stolen laptop' article
        for q in ["can't get online on my laptop since this morning", "laptop wifi is slow",
                  "my laptop printer is offline", "laptop outlook not sending"]:
            cat, _ = self.bot.classify(q)
            article, _ = self.bot.retrieve(q, cat)
            self.assertEqual(article["category"], cat, q)

    def test_low_confidence_is_escalated(self):
        r = self.bot.handle_message("s2", "what is the capital of france")
        self.assertFalse(r["steps"])
        self.assertEqual(self.bot.get_ticket(r["ticket_id"])["status"], "escalated")

    def test_security_always_high_priority_and_escalated(self):
        r = self.bot.handle_message("s3", "i clicked a suspicious link in a strange email")
        t = self.bot.get_ticket(r["ticket_id"])
        self.assertEqual((t["priority"], t["status"]), ("high", "escalated"))
        self.assertTrue(r["steps"])

    def test_feedback_loop(self):
        r = self.bot.handle_message("s4", "printer is offline")
        self.bot.feedback(r["ticket_id"], True)
        self.assertEqual(self.bot.get_ticket(r["ticket_id"])["status"], "auto_resolved")
        r = self.bot.handle_message("s4", "outlook cannot send emails")
        self.bot.feedback(r["ticket_id"], False)
        self.assertEqual(self.bot.get_ticket(r["ticket_id"])["status"], "escalated")

    def _otp_from(self, reply):
        return re.search(r"\*\*(\d{6})\*\*", reply).group(1)

    def test_password_reset_flow(self):
        r = self.bot.handle_message("s5", "i forgot my password")
        self.assertEqual(r["automation"], "reset_password")
        r = self.bot.handle_message("s5", "rahul01")
        otp = self._otp_from(r["reply"])
        r = self.bot.handle_message("s5", otp)
        self.assertIn("Temporary password", r["reply"])
        self.assertEqual(self.bot.get_ticket(r["ticket_id"])["status"], "auto_resolved")

    def test_wrong_otp_blocks_reset(self):
        self.bot.handle_message("s6", "reset my password")
        self.bot.handle_message("s6", "amit03")
        for _ in range(3):
            r = self.bot.handle_message("s6", "000000")
        self.assertIn("stopped", r["reply"])
        self.assertEqual(self.bot.get_ticket(r["ticket_id"])["status"], "escalated")

    def test_unlock_account(self):
        self.bot.handle_message("s7", "please unlock my account")
        r = self.bot.handle_message("s7", "priya02")
        r = self.bot.handle_message("s7", self._otp_from(r["reply"]))
        self.assertIn("unlocked", r["reply"])
        with self.bot._conn() as c:
            self.assertEqual(c.execute("SELECT locked FROM users WHERE username='priya02'").fetchone()[0], 0)

    def test_hacked_account_is_not_auto_reset(self):
        r = self.bot.handle_message("s8", "i think my account was hacked, reset password")
        self.assertIsNone(r["automation"])

    def test_ticket_status_and_admin_close(self):
        r = self.bot.handle_message("s9", "talk to a human technician please")
        tid = r["ticket_id"]
        self.assertIn("escalated", self.bot.handle_message("s9", f"status of ticket {tid}")["reply"])
        self.assertTrue(self.bot.close_ticket(tid, "fixed"))
        self.assertIn("closed", self.bot.handle_message("s9", f"status of ticket {tid}")["reply"])

    def test_stats(self):
        self.bot.handle_message("a", "wifi is slow")
        s = self.bot.stats()
        self.assertEqual(s["total"], 1)

    def test_flask_endpoints(self):
        c = app_module.app.test_client()
        self.assertEqual(c.get("/").status_code, 200)
        self.assertEqual(c.get("/admin").status_code, 200)
        r = c.post("/api/chat", json={"message": "wifi keeps disconnecting"}).get_json()
        self.assertTrue(r["steps"])
        self.assertEqual(c.post("/api/feedback", json={"ticket_id": r["ticket_id"], "resolved": True}).status_code, 200)
        self.assertGreaterEqual(c.get("/api/stats").get_json()["total"], 1)
        self.assertEqual(c.get("/api/tickets").status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
