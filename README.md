# AI-Based IT Helpdesk Automation

A chatbot that understands IT problems typed in plain English, fixes the common ones
automatically, and escalates everything else to a human technician.

**Tech:** Python, Flask, scikit-learn, sentence-transformers, SQLite, HTML/JS

## Screenshots

|Chat: classified ticket with fix steps|Password-reset automation (OTP)|
|-|-|
|!\[Chat](docs/chat.png)|!\[Password reset](docs/password-reset.png)|

|Admin dashboard|Model comparison / threshold experiment|
|-|-|
|!\[Dashboard](docs/dashboard.png)|!\[Threshold experiment](results/threshold\_experiment.png)|

## Results

Models were compared on a 20% held-out split, 5-fold cross-validation, and a separate set of
28 hand-written tickets whose wording differs from the training data (the more realistic test).

|Model|CV macro-F1|Hand-written accuracy|
|-|-|-|
|TF-IDF + Naive Bayes|0.999|89.3% (25/28)|
|TF-IDF + Logistic Regression|0.999|92.9% (26/28)|
|TF-IDF + Linear SVM|1.000|92.9% (26/28)|
|**Sentence embeddings + Logistic Regression**|0.998|**100% (28/28)**|

Embeddings handle paraphrases ("can't get online" -> network) that keyword-based TF-IDF misses.
Trade-off: about 7 ms per ticket instead of well under 1 ms.

## Limitations (honest notes)

* The training data is **synthetic** (generated from templates), so the near-100% split scores only
show the pipeline works; the 28-sentence hand-written set is small. `prepare\_dataset.py` converts a
real ticket dataset (e.g. from Kaggle) for retraining.
* SMS delivery and the user directory are **simulated** (demo users, OTP shown in chat in demo mode).
* The classifier always picks its closest category, so off-topic text is escalated by the confidence
and knowledge-base similarity gates rather than labelled "unknown".

## Quick start

```bash
pip install -r requirements.txt
python generate\_data.py     # 1) create the synthetic ticket dataset  (data/tickets.csv)
python train.py             # 2) train + compare 3 models, saves models/classifier.joblib
python test\_helpdesk.py     # 3) (optional) run the 12 automated tests
python app.py               # 4) start the app
```

Open **http://127.0.0.1:5000** for the chat and **http://127.0.0.1:5000/admin** for the dashboard.
(If you skip steps 1-2 the app trains itself on first start.)

## Features

|Feature|Where|
|-|-|
|Ticket classification into 7 categories (network, account\_access, software, hardware, email, printer, security)|`train.py`, `helpdesk.classify()`|
|Comparison of 3 ML models (Logistic Regression, Linear SVM, Naive Bayes) with accuracy, macro-F1, 5-fold CV and a hand-written test set|`train.py` -> `models/metrics.json`, `models/report.txt`|
|Knowledge base of 26 troubleshooting articles + TF-IDF cosine-similarity retrieval|`knowledge\_base.json`, `helpdesk.retrieve()`|
|Automatic priority (low / medium / high) from keywords and category|`helpdesk.priority\_of()`|
|Confidence-based escalation to a human (two thresholds: classifier probability and KB similarity)|`helpdesk.handle\_message()`|
|**Real automation**: password reset and account unlock with OTP verification, 3-attempt limit, OTP expiry, hashed passwords (PBKDF2), audit log|`helpdesk.\_continue\_flow()`|
|Security incidents always get immediate steps **and** a high-priority ticket; "hacked account" is never auto-reset|`helpdesk.\_security\_answer()`|
|Feedback loop (thumbs up/down) -> resolved or escalated|`/api/feedback`|
|Ticket status queries ("status of ticket 5"), "talk to a human"|`helpdesk.handle\_message()`|
|Admin dashboard: auto-resolution rate, escalation rate, avg confidence, charts, ticket table, close tickets|`/admin`|

## Architecture

```
 User ──> Chat UI (HTML/JS) ──> Flask API ──> Helpdesk engine
                                                │
              ┌─────────────────────────────────┼───────────────────────────┐
              ▼                                 ▼                           ▼
   Classifier (TF-IDF + LR)          KB retrieval (TF-IDF cosine)     Automation flows
   category + confidence             best article + similarity        reset password / unlock
              └──────────── decision: confident? ──────────────┘      (OTP verified)
                       yes: send steps, ask feedback
                       no : escalate to human
                                │
                                ▼
                       SQLite: users, tickets, action\_log ──> Admin dashboard
```

## Demo script (for your viva)

1. `VPN is not connecting` -> category, confidence, steps, ticket; click 👍.
2. `Reset my password` -> `rahul01` -> type the OTP shown in chat -> temporary password.
3. `please unlock my account` -> `priya02` (this demo user starts locked).
4. `I got a phishing email` -> immediate steps + high-priority ticket.
5. `what is the capital of france` -> low confidence -> escalated.
6. Open `/admin` -> show KPIs, mark an escalated ticket as resolved.
7. Ask `status of ticket 3`.

## Honest notes about the results (mention these - examiners like honesty)

* The dataset is **synthetic** (template-generated), so accuracy on the held-out split is \~100%.
That only shows the pipeline works. The **hand-written test set** (28 sentences with different
wording) is the realistic number (\~90%). To improve it, add real tickets to `data/tickets.csv`
(columns: `text,category`) or more templates in `generate\_data.py`, then re-run `train.py`.
* No real SMS gateway: the OTP is shown in the chat and the server console when `DEMO\_MODE=1`.
Set `DEMO\_MODE=0` to hide it. The password-reset target is a demo user table, not a real directory.
* Tune the confidence behaviour with env variables: `CLF\_THRESHOLD` (default 0.40) and
`SIM\_THRESHOLD` (default 0.08). Higher = more escalations, fewer wrong auto-answers.



## Upgrade the AI: real data + model comparison (for the results chapter)

```bash
# 1. (optional) use a real dataset instead of the synthetic one
python prepare\_dataset.py --input kaggle.csv --label-col Category --show-labels
python prepare\_dataset.py --input kaggle.csv --text-col "Description" --label-col Category --map "Network=network,Password Reset=account\_access"

# 2. (optional) enable the sentence-embedding model
pip install sentence-transformers

# 3. compare all models, create tables + graphs in results/, and deploy the winner
python train\_compare.py --save best
python app.py            # restart the app so it loads the new model
```

`results/` will contain `model\_comparison.md` (paste into the report), a confusion-matrix PNG and
`threshold\_experiment.png` / `.csv` (how the confidence threshold changes the escalation rate and the
accuracy of automatic answers). Use `--hand-test your\_tests.csv` to evaluate on your own realistic
tickets (columns `text,category`) - this is the most credible number to report.

## Ideas to extend (future work chapter)

* Replace TF-IDF classifier with fine-tuned BERT / sentence-transformers embeddings and compare.
* Use an LLM with retrieval (RAG) over the KB to phrase answers conversationally.
* Connect real integrations: Active Directory / LDAP, ServiceNow or Jira ticket APIs, email/SMS.
* Add multilingual support (Hindi/Hinglish tickets) and an admin login.

## Files

```
app.py               Flask server (chat + admin + JSON API)
helpdesk.py          core engine: NLP, retrieval, automation, tickets, stats
train.py             model training and comparison
generate\_data.py     synthetic dataset generator
knowledge\_base.json  troubleshooting articles
templates/           chat.html, admin.html
test\_helpdesk.py     automated tests
train\_compare.py     model comparison, graphs, threshold experiment, deploy best model
prepare\_dataset.py   convert a Kaggle/real ticket CSV into data/tickets.csv
embedder.py          sentence-embedding feature extractor used by train\_compare.py
```


![VPN chat](docs/chat.png)
![Password reset](docs/password-reset.png)
![Dashboard](docs/dashboard.png)
