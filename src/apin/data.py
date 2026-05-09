"""Synthetic database generator and FIMI/SPMF dataset loaders.

Robust download with automatic redirect handling (including HTTP 300/301/302/303/307/308).
Tries SPMF first, then several mirrors, then FIMI as a last resort.
"""
from __future__ import annotations

import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

def generate_synthetic_db(
    n_items: int,
    m_trans: int,
    n_communities: int = 4,
    p_intra: float = 0.6,
    p_cross: float = 0.05,
    seed: int | None = None,
) -> list[set]:
    """Generate a transaction database with community structure."""
    rng = np.random.default_rng(seed)
    items = list(range(n_items))
    rng.shuffle(items)

    sizes = [n_items // n_communities] * n_communities
    for i in range(n_items % n_communities):
        sizes[i] += 1

    communities: list[list[int]] = []
    start = 0
    for s in sizes:
        communities.append(items[start : start + s])
        start += s

    transactions: list[set] = []
    for _ in range(m_trans):
        c = int(rng.integers(0, n_communities))
        T: set = set()
        for i in communities[c]:
            if rng.random() < p_intra:
                T.add(i)
        for k, comm in enumerate(communities):
            if k == c:
                continue
            for i in comm:
                if rng.random() < p_cross:
                    T.add(i)
        if T:
            transactions.append(T)
    return transactions


SYNTHETIC_CONFIGS = [
    dict(n_items=10,  m_trans=50,   sigma=0.20, name="syn_n10_m50"),
    dict(n_items=20,  m_trans=100,  sigma=0.10, name="syn_n20_m100"),
    dict(n_items=30,  m_trans=200,  sigma=0.10, name="syn_n30_m200"),
    dict(n_items=50,  m_trans=500,  sigma=0.10, name="syn_n50_m500"),
    dict(n_items=75,  m_trans=1000, sigma=0.10, name="syn_n75_m1000"),
    dict(n_items=100, m_trans=2000, sigma=0.05, name="syn_n100_m2000"),
]


# ---------------------------------------------------------------------------
# Real benchmarks: multiple URL candidates per dataset.
# The downloader tries each in order and follows redirects (including 300).
# ---------------------------------------------------------------------------

SPMF1 = "https://www.philippe-fournier-viger.com/spmf/datasets/"
SPMF2 = "http://www.philippe-fournier-viger.com/spmf/datasets/"
GH1 = "https://raw.githubusercontent.com/jrlewi/fimi-mirror/main/"
GH2 = "https://raw.githubusercontent.com/Heroes-of-Time/transaction-datasets/master/"
GH3 = "https://raw.githubusercontent.com/aliakbarbadri/fimi/master/"
FIMI = "http://fimi.uantwerpen.be/data/"

DATASETS: dict[str, dict] = {
    "retail": dict(
        sigma=0.05,
        urls=[
            SPMF1 + "retail.txt",
            SPMF2 + "retail.txt",
            GH1 + "retail.dat",
            GH2 + "retail.dat",
            GH3 + "retail.dat",
            FIMI + "retail.dat",
        ],
    ),
    "mushroom": dict(
        sigma=0.40,
        urls=[
            SPMF1 + "mushroom.txt",
            SPMF2 + "mushroom.txt",
            GH1 + "mushroom.dat",
            GH2 + "mushroom.dat",
            GH3 + "mushroom.dat",
            FIMI + "mushroom.dat",
        ],
    ),
    "chess": dict(
        sigma=0.85,
        urls=[
            SPMF1 + "chess.txt",
            SPMF2 + "chess.txt",
            GH1 + "chess.dat",
            GH2 + "chess.dat",
            GH3 + "chess.dat",
            FIMI + "chess.dat",
        ],
    ),
    "T10I4D100K": dict(
        sigma=0.02,
        urls=[
            SPMF1 + "T10I4D100K.txt",
            SPMF2 + "T10I4D100K.txt",
            GH1 + "T10I4D100K.dat",
            GH2 + "T10I4D100K.dat",
            GH3 + "T10I4D100K.dat",
            FIMI + "T10I4D100K.dat",
        ],
    ),
    "kosarak": dict(
        sigma=0.02,
        urls=[
            SPMF1 + "kosarak.txt",
            SPMF2 + "kosarak.txt",
            GH1 + "kosarak.dat",
            GH2 + "kosarak.dat",
            FIMI + "kosarak.dat",
        ],
    ),
    "BMS-WebView-1": dict(
        sigma=0.005,
        urls=[
            SPMF1 + "BMS1_spmf.txt",
            SPMF2 + "BMS1_spmf.txt",
            GH2 + "BMS1.dat",
            FIMI + "BMS-WebView-1.dat",
        ],
    ),
}

DEFAULT_REAL = ["retail", "mushroom", "chess", "T10I4D100K"]
EXTENDED_REAL = DEFAULT_REAL + ["kosarak", "BMS-WebView-1"]


def _data_dir() -> Path:
    """Find the project's data/ directory."""
    import os

    env = os.environ.get("APIN_DATA")
    if env:
        d = Path(env)
        d.mkdir(parents=True, exist_ok=True)
        return d
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        candidate = parent / "data"
        if candidate.exists():
            return candidate
    fallback = Path("/tmp/apin_data")
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


# ---------------------------------------------------------------------------
# Downloader with manual redirect handling for HTTP 300
# ---------------------------------------------------------------------------

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"
    ),
    "Accept": "text/plain, */*; q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "identity",
}


class _SmartRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Like the default, but also follows HTTP 300 Multiple Choices.

    Per RFC 7231, a 300 response may include a Location header. When present
    we follow it just as we would for a 302.
    """

    def http_error_300(self, req, fp, code, msg, headers):
        if "location" in headers:
            return self.http_error_302(req, fp, code, msg, headers)
        if "uri" in headers:
            from email.message import Message
            m = Message()
            for k, v in headers.items():
                m[k] = v
            m["location"] = headers["uri"]
            return self.http_error_302(req, fp, code, msg, m)
        return None


def _build_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_SmartRedirectHandler())


def _try_download(url: str, target: Path, timeout: int = 60) -> bool:
    """Try one URL. Returns True on success, False on failure."""
    try:
        opener = _build_opener()
        req = urllib.request.Request(url, headers=_HEADERS)
        with opener.open(req, timeout=timeout) as r:
            data = r.read()
        if len(data) < 200:
            print(f"    ! {url}: response too small ({len(data)} bytes)")
            return False
        sample = data[:2000].decode("utf-8", errors="ignore")
        first_real_line = next(
            (ln.strip() for ln in sample.splitlines() if ln.strip()),
            "",
        )
        # An itemset/sequence file's first non-empty line should be digits/spaces (and maybe -)
        if not re.match(r"^[\d\s\-]+$", first_real_line):
            print(
                f"    ! {url}: response doesn't look like transactions "
                f"(first line: {first_real_line[:60]!r})"
            )
            return False
        with open(target, "wb") as f:
            f.write(data)
        return True
    except urllib.error.HTTPError as e:
        print(f"    ! {url}: HTTP {e.code} {e.reason}")
        return False
    except urllib.error.URLError as e:
        print(f"    ! {url}: {e.reason}")
        return False
    except TimeoutError as e:
        print(f"    ! {url}: timeout ({e})")
        return False
    except Exception as e:
        print(f"    ! {url}: unexpected error: {e}")
        return False


def download_dataset(name: str, force: bool = False) -> Path | None:
    """Download a benchmark dataset.

    Tries each URL in DATASETS[name]["urls"] in order, with redirect
    handling (including HTTP 300). Returns the filesystem path on success
    or None if every URL fails. Manually-placed files in data/ (.dat or
    .txt) are picked up before any download.
    """
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset: {name}. Available: {list(DATASETS)}")
    info = DATASETS[name]
    data_dir = _data_dir()

    for ext in (".dat", ".txt"):
        candidate = data_dir / f"{name}{ext}"
        if candidate.exists() and not force and candidate.stat().st_size > 200:
            return candidate

    target = data_dir / f"{name}.dat"
    print(f"Downloading {name} ...")
    for url in info["urls"]:
        print(f"    trying {url}")
        if _try_download(url, target):
            print(
                f"  Saved to {target}, size {target.stat().st_size / 1024:.1f} KB"
            )
            return target

    print(
        f"  All sources failed for {name}.\n"
        f"  Manually place a transaction file at {target} or "
        f"{target.with_suffix('.txt')}.\n"
        f"  Format: one transaction per line, space-separated integers.\n"
        f"  URLs to try in a browser:"
    )
    for url in info["urls"]:
        print(f"    {url}")
    return None


def load_fimi(path: Path | str) -> list[set]:
    """Load a transaction file into a list of sets of int items."""
    transactions: list[set] = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            items: list[int] = []
            for p in parts:
                if not p:
                    continue
                try:
                    v = int(p)
                except ValueError:
                    continue
                if v >= 0:
                    items.append(v)
            if items:
                transactions.append(set(items))
    return transactions
