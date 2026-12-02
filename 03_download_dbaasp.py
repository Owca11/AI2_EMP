r"""
Stage 1-2: download DBAASP peptide records.

IMPORTANT, and the reason this script exists:
DBAASP's search endpoint does NOT return MIC values. It returns only
sequences and IDs. To get activity data you must fetch each peptide
individually -- roughly 15,000 separate HTTP requests.

So this script is RESUMABLE. It caches every record to data/raw/<id>.json
and skips what it already has. Kill it and restart it as often as you like.

Usage:
  .venv\Scripts\python.exe 03_download_dbaasp.py --max 200     <- test run first
  .venv\Scripts\python.exe 03_download_dbaasp.py               <- the full thing

Start the full run EARLY. It is the long pole in your schedule.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://dbaasp.org"
RAW = os.path.join("data", "raw")
IDS = os.path.join("data", "peptide_ids.json")
UA = "AMP-screening-student-project/1.0 (PWr AI2 coursework)"

PAGE = 200          # search page size
DELAY = 0.15        # seconds between requests -- be polite, it's a public API
RETRIES = 3


def get_json(url):
    """GET with retries. Returns parsed JSON or None."""
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError,
                json.JSONDecodeError, TimeoutError) as e:
            wait = 2 ** attempt
            print(f"    retry {attempt+1}/{RETRIES} after {type(e).__name__}"
                  f" (waiting {wait}s)", flush=True)
            time.sleep(wait)
    return None


def enumerate_ids(target_group=None):
    """Page through the search endpoint collecting peptide IDs."""
    ids, offset, total = [], 0, None
    while True:
        params = {"limit": PAGE, "offset": offset}
        if target_group:
            params["targetGroup.value"] = target_group
        url = f"{BASE}/peptides?" + urllib.parse.urlencode(params)
        page = get_json(url)
        if page is None:
            print("  search request failed; stopping enumeration here")
            break
        if total is None:
            total = page.get("totalCount")
            print(f"  totalCount reported by DBAASP: {total}")
        rows = page.get("data") or []
        if not rows:
            break
        for row in rows:
            pid = row.get("id")
            if pid is not None:
                ids.append(pid)
        offset += PAGE
        print(f"  enumerated {len(ids)}" + (f" / {total}" if total else ""),
              flush=True)
        if total and len(ids) >= total:
            break
        time.sleep(DELAY)
    return sorted(set(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=None,
                    help="only fetch this many records (for a quick test run)")
    ap.add_argument("--target-group", default=None,
                    help="e.g. 'Gram-' to restrict enumeration. Default: all.")
    ap.add_argument("--refresh-ids", action="store_true",
                    help="re-enumerate IDs even if the cache exists")
    args = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)

    print("=" * 64)
    print("Stage 1: enumerate peptide IDs")
    print("=" * 64)
    if os.path.exists(IDS) and not args.refresh_ids:
        ids = json.load(open(IDS))
        print(f"  using cached id list: {len(ids)} ids ({IDS})")
    else:
        ids = enumerate_ids(args.target_group)
        if not ids:
            print("\nNo IDs retrieved. Check your internet connection and")
            print("whether https://dbaasp.org is reachable in a browser.")
            return 1
        json.dump(ids, open(IDS, "w"))
        print(f"  saved {len(ids)} ids to {IDS}")

    if args.max:
        ids = ids[:args.max]
        print(f"  --max {args.max}: limiting this run to {len(ids)} records")

    print()
    print("=" * 64)
    print("Stage 2: fetch each peptide record (resumable)")
    print("=" * 64)

    have = {f[:-5] for f in os.listdir(RAW) if f.endswith(".json")}
    todo = [i for i in ids if str(i) not in have]
    print(f"  already cached : {len(ids) - len(todo)}")
    print(f"  to fetch       : {len(todo)}")
    if todo:
        est = len(todo) * (DELAY + 0.25) / 60
        print(f"  rough estimate : {est:.0f} min")
    print()

    ok = fail = 0
    t0 = time.time()
    for n, pid in enumerate(todo, 1):
        rec = get_json(f"{BASE}/peptides/{pid}")
        if rec is None:
            fail += 1
        else:
            with open(os.path.join(RAW, f"{pid}.json"), "w") as f:
                json.dump(rec, f)
            ok += 1
        if n % 100 == 0 or n == len(todo):
            rate = n / max(time.time() - t0, 1e-9)
            left = (len(todo) - n) / max(rate, 1e-9) / 60
            print(f"  {n}/{len(todo)}  ok={ok} fail={fail}  "
                  f"{rate:.1f}/s  ~{left:.0f} min left", flush=True)
        time.sleep(DELAY)

    print()
    print("=" * 64)
    print(f"Done. {ok} fetched, {fail} failed, "
          f"{len(os.listdir(RAW))} total records in {RAW}")
    print("=" * 64)
    if fail:
        print("Some failed -- just run this script again, it resumes.")
    print("\nNext: .venv\\Scripts\\python.exe 04_build_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
