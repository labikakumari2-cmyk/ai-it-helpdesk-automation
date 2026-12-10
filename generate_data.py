"""Generate a synthetic IT-support ticket dataset -> data/tickets.csv

Real helpdesk data is rarely public, so we synthesise tickets from templates,
slot values, polite openers/closers and occasional typos. You can replace
data/tickets.csv with a real dataset (columns: text,category) at any time.

Usage:  python generate_data.py
"""
import csv
import os
import random

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "tickets.csv")

SLOTS = {
    "wifi": ["wifi", "wi-fi", "wireless network", "office wifi", "campus wifi"],
    "place": ["office", "lab", "cabin", "conference room", "library", "hostel",
              "department", "third floor"],
    "sys": ["windows", "company portal", "sso", "erp", "hr portal",
            "student portal", "lms", "domain"],
    "app": ["zoom", "ms office", "excel", "visual studio", "adobe reader", "teams",
            "python", "autocad", "matlab", "chrome", "antivirus"],
    "dev": ["keyboard", "mouse", "monitor", "charger", "headset"],
}

OPENERS = ["", "", "hi, ", "hello, ", "hey team, ", "please help: ",
           "urgent: ", "good morning, ", "since morning ", "issue: "]
CLOSERS = ["", "", "", " please help", " can someone look into this",
           " this is affecting my work", " thanks", " need it fixed asap",
           " it started today", " this keeps happening"]

TEMPLATES = {
    "network": [
        "the {wifi} keeps disconnecting",
        "i cannot connect to the {wifi}",
        "{wifi} is very slow in the {place}",
        "vpn is not connecting from home",
        "vpn error 809 when i try to connect",
        "vpn disconnects every few minutes",
        "no internet access on my laptop",
        "unable to reach the intranet site",
        "ethernet port in the {place} is dead",
        "internet is down in the {place}",
        "dns error while opening websites",
        "the network drive is not accessible",
        "video calls are lagging because of bad network",
        "websites are not loading but wifi shows connected",
    ],
    "account_access": [
        "i forgot my password",
        "need to reset my password",
        "my account is locked after too many login attempts",
        "cannot login to my {sys} account",
        "my password expired and i cannot change it",
        "two factor code is not coming on my phone",
        "unable to sign in to the {sys}",
        "please unlock my account",
        "login says invalid credentials",
        "need access to the shared folder on {sys}",
        "please give me access to the {sys}",
        "mfa app stopped working after i changed my phone",
        "otp is not received while logging in to {sys}",
    ],
    "software": [
        "please install {app} on my laptop",
        "{app} keeps crashing when i open it",
        "my {app} license has expired",
        "unable to update {app}",
        "{app} shows an error on startup",
        "i need a licence for {app}",
        "{app} is freezing and not responding",
        "how do i uninstall {app}",
        "{app} installation failed with an error code",
        "windows update is stuck at 50 percent",
        "{app} is not opening after the latest update",
    ],
    "hardware": [
        "my laptop is not turning on",
        "laptop battery drains very fast",
        "some keyboard keys are not working",
        "screen is flickering all the time",
        "the mouse is not responding",
        "monitor shows no signal",
        "laptop is overheating and the fan is very loud",
        "i need a new {dev}",
        "headset mic is not working on my laptop",
        "usb ports are not detecting any device",
        "blue screen error on my desktop",
        "my laptop screen is cracked",
        "webcam is not detected",
    ],
    "email": [
        "i cannot send emails from outlook",
        "outlook keeps asking for my password",
        "my mailbox is full",
        "not receiving emails from external senders",
        "emails are stuck in the outbox",
        "calendar invites are not syncing to my phone",
        "need to set up my work email on my phone",
        "shared mailbox is not visible in outlook",
        "outlook is not opening and says cannot start",
        "out of office reply is not working",
        "meeting invites are not showing in my calendar",
    ],
    "printer": [
        "the printer is not printing",
        "print job is stuck in the queue",
        "printer shows offline",
        "paper jam in the {place} printer",
        "cannot add the network printer",
        "printer is printing blank pages",
        "scanner is not sending scans to email",
        "prints are faded because toner is low",
        "i need access to the {place} printer",
        "printer is making a noise and jamming",
    ],
    "security": [
        "i received a suspicious phishing email",
        "i clicked a link in a strange email",
        "my laptop may have a virus",
        "antivirus detected malware on my pc",
        "someone logged into my account from another country",
        "i lost my laptop with company data",
        "my files are encrypted and there is a ransom message",
        "i think my account was hacked",
        "found an unknown usb drive in the {place}",
        "got a suspicious login alert",
        "email asking me to share my bank details",
    ],
}


def add_typo(text):
    """Swap two adjacent characters ~12% of the time to mimic real typing errors."""
    if len(text) < 8 or random.random() > 0.12:
        return text
    i = random.randrange(1, len(text) - 2)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def make_ticket(template):
    values = {k: random.choice(v) for k, v in SLOTS.items()}
    body = template.format(**values)
    text = random.choice(OPENERS) + body + random.choice(CLOSERS)
    return add_typo(text.strip())


def main(n_per_class=200, seed=42):
    random.seed(seed)
    rows, seen = [], set()
    for category, templates in TEMPLATES.items():
        count, attempts = 0, 0
        while count < n_per_class and attempts < n_per_class * 50:
            attempts += 1
            text = make_ticket(random.choice(templates))
            if text in seen:
                continue
            seen.add(text)
            rows.append((text, category))
            count += 1
    random.shuffle(rows)
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "category"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} tickets to {DATA_PATH}")


if __name__ == "__main__":
    main()
