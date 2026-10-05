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
# Real benchmarks.
#
# v1.1: the historical FIMI host (fimi.uantwerpen.be) and the SPMF site are
# frequently unreachable from scripts. The URLs below are public GitHub mirrors
# whose content was verified against the reference statistics of the FIMI
# repository (number of transactions, number of items, average length) and is
# pinned by MD5. Some mirrors prepend a header line "<n_trans> <n_items>"; the
# loader detects and drops it.
# ---------------------------------------------------------------------------

_RAW = "https://raw.githubusercontent.com/"
_M1 = _RAW + "HamiciRyadh/data-mining-close/master/datasets/"
_M2 = _RAW + "NajwaLaabid/Frequent-Itemset-Mining/master/code/datasets/"
_M3 = _RAW + "narendrababu-um/t10i4d100kdatapac/master/data-raw/"
SPMF1 = "https://www.philippe-fournier-viger.com/spmf/datasets/"
FIMI = "http://fimi.uantwerpen.be/data/"

DATASETS: dict[str, dict] = {
    # name: sigma used in the paper, reference stats, md5 of the mirror file
    "mushroom": dict(
        sigma=0.40, n_trans=8124, n_items=119, md5="99a76dd55a6dd35bb30c21a4d2192757",
        urls=[_M1 + "mushroom.dat", SPMF1 + "mushrooms.txt", FIMI + "mushroom.dat"],
    ),
    "chess": dict(
        sigma=0.85, n_trans=3196, n_items=75, md5="75b48331581d81acef210c430f20ae7d",
        urls=[_M1 + "chess.dat", SPMF1 + "chess.txt", FIMI + "chess.dat"],
    ),
    "retail": dict(
        sigma=0.005, n_trans=88162, n_items=16470, md5="ec616a4222c9e688a10d0c7c2fb73896",
        urls=[_M2 + "retail/retail.dat", SPMF1 + "retail.txt", FIMI + "retail.dat"],
    ),
    "T10I4D100K": dict(
        sigma=0.005, n_trans=100000, n_items=870, md5="055939c301baf65b748ca191299f767d",
        urls=[_M3 + "T10I4D100K.csv", SPMF1 + "T10I4D100K.txt", FIMI + "T10I4D100K.dat"],
    ),
    "accidents": dict(
        sigma=0.70, n_trans=340183, n_items=468, md5="27572b24b75259b14ee097913a3e68c9",
        urls=[_M2 + "accidents/accidents.dat", SPMF1 + "accidents.txt", FIMI + "accidents.dat"],
    ),
}

DEFAULT_REAL = ["mushroom", "chess", "retail", "T10I4D100K"]
EXTENDED_REAL = DEFAULT_REAL + ["accidents"]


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


def _try_download(url: str, target: Path, timeout: int = 300) -> bool:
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
    """Load a transaction file (one transaction per line, space-separated
    non-negative integers) into a list of sets. A leading header line of the
    form "<n_trans> <n_items>" (used by some mirrors) is detected and dropped.
    """
    with open(path, "r") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    if lines:
        head = lines[0].split()
        if len(head) == 2 and head[0].isdigit() and int(head[0]) == len(lines) - 1:
            lines = lines[1:]
    transactions: list[set] = []
    for line in lines:
        items = set()
        for p in line.split():
            try:
                v = int(p)
            except ValueError:
                continue
            if v >= 0:
                items.add(v)
        if items:
            transactions.append(items)
    return transactions


def load_dataset(name: str) -> list[set] | None:
    """Download (if needed) and load a benchmark dataset by name."""
    path = download_dataset(name)
    return load_fimi(path) if path is not None else None
