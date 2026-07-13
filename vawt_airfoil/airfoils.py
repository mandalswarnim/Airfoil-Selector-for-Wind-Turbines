"""Airfoil geometry loading and name resolution.

`get_airfoil` accepts, in order:
  1. Path to a local Selig-format .dat file (as downloaded from airfoiltools.com)
  2. An explicit airfoiltools.com id containing a dash, e.g. "sg6043-il"
  3. A bare name, e.g. "naca0018", "s1046". Bare names are looked up in the
     bundled UIUC database first; anything not found there is resolved against
     the airfoiltools.com catalogue automatically (so "s1046" finds "s1046-il").

Downloads are cached as .dat files in airfoils/, and the airfoiltools catalogue
listing is cached in airfoils/_catalogue.txt.
"""

import difflib
import pathlib
import re
import urllib.error
import urllib.request
import warnings

import aerosandbox as asb
import numpy as np

CACHE_DIR = pathlib.Path("airfoils")
SELIG_URL = "http://airfoiltools.com/airfoil/seligdatfile?airfoil={}"
CATALOGUE_URL = "http://airfoiltools.com/search/airfoils"
CATALOGUE_CACHE = CACHE_DIR / "_catalogue.txt"

# Full-name prefixes people type -> the abbreviation airfoiltools uses.
NAME_ALIASES = {
    "eppler": "e", "wortmann": "fx", "selig": "s", "gottingen": "goe",
    "goettingen": "goe", "clark": "clark", "drela": "ag",
}

_catalogue = None  # cached list of airfoiltools ids, e.g. ["s1046-il", ...]


def load_dat(path) -> asb.Airfoil:
    """Parse a Selig-format .dat file: name on line 1, x/y pairs after."""
    lines = pathlib.Path(path).read_text().strip().splitlines()
    name = lines[0].strip()
    coords = []
    for ln in lines[1:]:
        m = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ln)
        if len(m) >= 2:
            x, y = float(m[0]), float(m[1])
            if -0.5 <= x <= 1.5 and -1.0 <= y <= 1.0:
                coords.append((x, y))
    if len(coords) < 10:
        raise ValueError(f"{path}: parsed only {len(coords)} coordinate pairs")
    return asb.Airfoil(name=name, coordinates=np.array(coords))


def fetch_airfoiltools(airfoil_id: str) -> asb.Airfoil:
    """Download (and cache) a Selig .dat from airfoiltools.com by id."""
    CACHE_DIR.mkdir(exist_ok=True)
    cached = CACHE_DIR / f"{airfoil_id}.dat"
    if not cached.exists():
        url = SELIG_URL.format(airfoil_id)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read().decode("utf-8", errors="replace")
        if "<html" in data[:200].lower() or len(data.strip().splitlines()) < 5:
            raise ValueError(f"airfoiltools has no airfoil with id '{airfoil_id}'")
        cached.write_text(data)
    return load_dat(cached)


def _load_catalogue(refresh=False):
    """Fetch (once, cached) the list of every airfoiltools.com airfoil id.

    Ids may contain internal dashes (e.g. "du06-w-200-dt"); the source suffix
    is the final "-xx" segment.
    """
    global _catalogue
    if _catalogue is not None and not refresh:
        return _catalogue
    CACHE_DIR.mkdir(exist_ok=True)
    if refresh or not CATALOGUE_CACHE.exists():
        req = urllib.request.Request(CATALOGUE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            html = r.read().decode("utf-8", errors="replace")
        # Capture the full id including internal dashes, up to the URL delimiter.
        ids = sorted(set(re.findall(r"airfoil=([a-z0-9][a-z0-9_-]*)", html)))
        ids = [i for i in ids if re.search(r"-[a-z]{2}$", i)]  # keep real ids
        if not ids:
            raise ValueError("could not read the airfoiltools airfoil catalogue")
        CATALOGUE_CACHE.write_text("\n".join(ids))
    _catalogue = CATALOGUE_CACHE.read_text().split()
    return _catalogue


def _base_key(airfoil_id: str) -> str:
    """The comparable key of an id: drop the '-xx' source suffix, keep letters
    and digits only. 'du06-w-200-dt' -> 'du06w200', 'e479-il' -> 'e479'."""
    base = re.sub(r"-[a-z]{2}$", "", airfoil_id)
    return re.sub(r"[^a-z0-9]", "", base)


def _query_key(name: str) -> str:
    """Normalize a user-typed name and expand a full-name prefix alias."""
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    for full, abbr in NAME_ALIASES.items():
        if key.startswith(full) and key[len(full):len(full) + 1].isdigit():
            return abbr + key[len(full):]
    return key


def resolve_airfoiltools_id(name: str) -> str:
    """Find the airfoiltools.com id for a bare airfoil name, e.g.
    's1046' -> 's1046-il', 'eppler479' -> 'e479-il',
    'du06-w-200' -> 'du06-w-200-dt'. Prefers an exact base-name match and the
    '-il' (UIUC) source. Raises ValueError with suggestions if nothing matches.
    """
    key = _query_key(name)
    catalogue = _load_catalogue()
    keyed = [(i, _base_key(i)) for i in catalogue]

    matches = [i for i, k in keyed if k == key]
    if not matches:  # prefix match, e.g. 's1046' -> 's10465-il'
        matches = [i for i, k in keyed if k.startswith(key)]
    if not matches:
        near = difflib.get_close_matches(key, {k for _, k in keyed}, n=3, cutoff=0.6)
        hint = f" Did you mean: {', '.join(near)}?" if near else ""
        raise ValueError(f"no airfoil matching '{name}' on airfoiltools.com.{hint}")
    matches.sort(key=lambda i: (not i.endswith("-il"), len(i)))
    return matches[0]


def get_airfoil(spec: str) -> asb.Airfoil:
    spec = spec.strip()
    p = pathlib.Path(spec)
    if p.suffix.lower() == ".dat" and p.exists():
        return load_dat(p)

    if "-" in spec:
        # Looks like an airfoiltools id. Try it literally (e.g. "sg6043-il"),
        # but if the source suffix is missing/wrong (e.g. "du06-w-200"),
        # resolve it against the catalogue.
        try:
            return fetch_airfoiltools(spec)
        except (ValueError, urllib.error.URLError):
            return fetch_airfoiltools(resolve_airfoiltools_id(spec))

    # Bare name: try the bundled database first.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        af = asb.Airfoil(spec)
    if af.coordinates is not None and len(af.coordinates) >= 10:
        return af

    # Not bundled — resolve against the airfoiltools catalogue and download.
    return fetch_airfoiltools(resolve_airfoiltools_id(spec))
