"""Runs the three ingest scripts one after another in ONE Python process,
so Python, the libraries and the embedding model are loaded only once."""
import runpy
import sys
import time

STEPS = [("Documents", "ingest_docs.py"),
         ("Email", "ingest_email.py"),
         ("Telegram", "ingest_telegram.py")]

total_start = time.time()
failed = []
for label, script in STEPS:
    start = time.time()
    print(f"\n=== {label} ===", flush=True)
    try:
        runpy.run_path(script, run_name="__main__")
        print(f"--- {label}: done in {time.time() - start:.0f} s", flush=True)
    except Exception as error:
        failed.append(label)
        print(f"--- {label}: FAILED - {error}", flush=True)

print(f"\nAll done in {time.time() - total_start:.0f} s", flush=True)
sys.exit(1 if failed else 0)
