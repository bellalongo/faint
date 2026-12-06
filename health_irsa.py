#!/usr/bin/env python3
"""Exit 0 if IRSA's ZTF image-metadata service returns a real table, 1 otherwise.

Used to wait for IRSA to recover before starting a download, e.g.

    until python health_irsa.py; do sleep 120; done && \
        python ztf_download.py targets_pilot.csv --outdir data/ztf_pilot --workers 1 --n-flare 6 --n-baseline 2
"""
import sys
import time

import requests

URL = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
PARAMS = {"POS": "149.08,0.82", "WHERE": "filtercode='zr' AND infobits < 1", "ct": "csv"}

try:
    r = requests.get(URL, params=PARAMS, timeout=90)
    ok = "obsjd" in r.text.split("\n")[0]
    msg = "OK, IRSA returned a table" if ok else "still erroring: " + " ".join(r.text.split())[250:400]
except requests.RequestException as exc:
    ok, msg = False, f"request failed: {type(exc).__name__}"
print(time.strftime("%H:%M:%S"), msg, flush=True)
sys.exit(0 if ok else 1)