r"""Convert a real helpdesk-ticket CSV (e.g. from Kaggle) into data/tickets.csv.

Step 1 - look at what categories your dataset has:
    python prepare_dataset.py --input my_kaggle.csv --label-col Category --show-labels

Step 2 - map them onto this project's 7 categories and write data/tickets.csv:
    python prepare_dataset.py --input my_kaggle.csv --text-col Description --label-col Category ^
        --map "Network=network,VPN=network,Password Reset=account_access,Software=software,Hardware=hardware,Email=email,Printer=printer,Security=security"

    (on Mac/Linux use \ instead of ^ for line breaks, or put it all on one line)

Options
    --text-col "Subject,Body"   join several text columns with a space
    --keep-unmapped             keep rows whose label is not in --map (uses the original label as category)
    --max-per-class 1500        cap very large classes so the data stays balanced

Your old file is saved as data/tickets_synthetic.csv before it is replaced.
The 7 project categories are: network, account_access, software, hardware, email, printer, security.
"""
import argparse
import csv
import os
import shutil
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "tickets.csv")
PROJECT_CATEGORIES = ["network", "account_access", "software", "hardware", "email", "printer", "security"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--text-col", default=None, help="column(s) holding the ticket text, comma separated")
    ap.add_argument("--label-col", required=True)
    ap.add_argument("--map", default="", help='"Original=new,Original 2=new"')
    ap.add_argument("--show-labels", action="store_true")
    ap.add_argument("--keep-unmapped", action="store_true")
    ap.add_argument("--max-per-class", type=int, default=0)
    ap.add_argument("--encoding", default="utf-8")
    args = ap.parse_args()

    with open(args.input, newline="", encoding=args.encoding, errors="replace") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        print("Columns found:", reader.fieldnames)
    if args.label_col not in rows[0]:
        raise SystemExit(f"Column '{args.label_col}' not found. Pick one of the columns above.")

    if args.show_labels:
        print("\nLabel counts in your dataset:")
        for label, n in Counter(r[args.label_col] for r in rows).most_common():
            print(f"  {n:6d}  {label}")
        print("\nNow run again with --text-col and --map \"Label=category,...\" using the 7 project categories.")
        return

    if not args.text_col:
        raise SystemExit("Please give --text-col (the column with the ticket text).")
    text_cols = [c.strip() for c in args.text_col.split(",")]
    for c in text_cols:
        if c not in rows[0]:
            raise SystemExit(f"Column '{c}' not found.")

    mapping = {}
    for pair in filter(None, args.map.split(",")):
        k, v = pair.split("=", 1)
        mapping[k.strip().lower()] = v.strip()
    bad = {v for v in mapping.values() if v not in PROJECT_CATEGORIES}
    if bad:
        print(f"Warning: these target categories are not project categories: {bad} "
              f"(the bot's knowledge base only covers {PROJECT_CATEGORIES})")

    out, seen, skipped = [], set(), 0
    per_class = Counter()
    for r in rows:
        text = " ".join((r[c] or "").strip() for c in text_cols).strip()
        raw = (r[args.label_col] or "").strip()
        cat = mapping.get(raw.lower(), raw if args.keep_unmapped else None)
        if not text or not cat or text.lower() in seen:
            skipped += 1
            continue
        if args.max_per_class and per_class[cat] >= args.max_per_class:
            skipped += 1
            continue
        seen.add(text.lower())
        per_class[cat] += 1
        out.append((" ".join(text.split()), cat))

    if not out:
        raise SystemExit("No rows left after mapping - check your --map labels (use --show-labels).")

    if os.path.exists(OUT):
        backup = os.path.join(BASE, "data", "tickets_synthetic.csv")
        if not os.path.exists(backup):
            shutil.copy(OUT, backup)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "category"])
        w.writerows(out)

    print(f"\nWrote {len(out)} tickets to {OUT}  (skipped {skipped} duplicate/empty/unmapped rows)")
    for cat, n in per_class.most_common():
        print(f"  {n:6d}  {cat}")
    print("\nNext: python train_compare.py --save best")


if __name__ == "__main__":
    main()
