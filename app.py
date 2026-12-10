"""Flask web app: chat UI for users + dashboard for IT admins.

Run:  python app.py      then open http://127.0.0.1:5000  (admin: /admin)
"""
import uuid

from flask import Flask, jsonify, render_template, request, session

from helpdesk import CATEGORY_LABELS, Helpdesk

app = Flask(__name__)
app.secret_key = "change-this-secret-in-production"
bot = Helpdesk()


@app.route("/")
def chat_page():
    session.setdefault("sid", uuid.uuid4().hex)
    return render_template("chat.html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    sid = session.setdefault("sid", uuid.uuid4().hex)
    message = (request.get_json(silent=True) or {}).get("message", "")
    return jsonify(bot.handle_message(sid, message))


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    data = request.get_json(silent=True) or {}
    try:
        ticket_id = int(data.get("ticket_id"))
    except (TypeError, ValueError):
        return jsonify({"error": "ticket_id required"}), 400
    return jsonify(bot.feedback(ticket_id, bool(data.get("resolved"))))


@app.route("/admin")
def admin_page():
    return render_template("admin.html", labels=CATEGORY_LABELS)


@app.route("/api/stats")
def api_stats():
    return jsonify(bot.stats())


@app.route("/api/tickets")
def api_tickets():
    return jsonify(bot.list_tickets(request.args.get("status") or None))


@app.route("/api/tickets/<int:ticket_id>/close", methods=["POST"])
def api_close(ticket_id):
    note = (request.get_json(silent=True) or {}).get("note", "")
    ok = bot.close_ticket(ticket_id, note)
    return jsonify({"ok": ok}), (200 if ok else 409)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
