"""Récupère des images libres de Wikimedia Commons (complément au jeu Kaggle).

    python data/fetch_wikimedia.py --categories "Zellij in Morocco" "Zellij" --limit 400

* Ne garde que les licences compatibles : domaine public, CC0, CC BY, CC BY-SA.
* Télécharge une vignette (1024 px de large par défaut) plutôt que l'original → peu de volume.
* Écrit auteur, URL et licence de CHAQUE image dans data/licenses.csv (exigé par le sujet).
"""
from __future__ import annotations

import argparse
import csv
import html
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "heritage-inpainting-student-project/1.0 (educational use)"}
OK_LICENSES = re.compile(r"^(public domain|pd|cc0|cc[- ]by([- ]sa)?)([- ]\d(\.\d)?)?", re.I)
FIELDS = ["file", "source", "title", "author", "license", "license_url", "url", "page_url"]


def polite_get(url: str, params: dict | None = None, timeout: int = 60) -> requests.Response:
    """GET qui respecte les limites de Wikimedia : en cas de 429/503, attend le délai demandé
    (en-tête Retry-After) ou un délai croissant (5, 10, 20, 40… s, plafonné à 120 s)."""
    for attempt in range(8):
        r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        if r.status_code not in (429, 503):
            return r
        retry = r.headers.get("Retry-After", "")
        wait = int(retry) if retry.isdigit() else min(5 * 2 ** attempt, 120)
        print(f"  [serveur saturé ({r.status_code})] nouvelle tentative dans {wait} s", flush=True)
        time.sleep(wait)
    return r


def api(params: dict) -> dict:
    params = {"format": "json", "formatversion": 2, **params}
    r = polite_get(API, params)
    r.raise_for_status()
    return r.json()


def category_files(category: str, depth: int, seen: set) -> list[str]:
    """Titres des fichiers d'une catégorie (et de ses sous-catégories jusqu'à `depth`)."""
    category = category if category.startswith("Category:") else f"Category:{category}"
    if category in seen:
        return []
    seen.add(category)
    files, cont = [], {}
    while True:
        d = api({"action": "query", "list": "categorymembers", "cmtitle": category,
                 "cmtype": "file|subcat", "cmlimit": 500, **cont})
        for m in d["query"]["categorymembers"]:
            if m["ns"] == 6:
                files.append(m["title"])
            elif m["ns"] == 14 and depth > 0:
                files += category_files(m["title"], depth - 1, seen)
        if "continue" not in d:
            return files
        cont = d["continue"]


def strip_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", nargs="+", default=["Zellij in Morocco", "Zellij"])
    ap.add_argument("--depth", type=int, default=1, help="profondeur des sous-catégories")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "wikimedia"))
    ap.add_argument("--licenses", default=str(ROOT / "data" / "licenses.csv"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seen: set = set()
    titles = []
    for c in args.categories:
        titles += category_files(c, args.depth, seen)
    titles = [t for t in dict.fromkeys(titles) if t.lower().endswith((".jpg", ".jpeg", ".png"))]
    print(f"{len(titles)} fichiers candidats")

    lic_path = Path(args.licenses)
    existing = set()
    if lic_path.exists():
        with open(lic_path, encoding="utf-8") as f:
            existing = {r["title"] for r in csv.DictReader(f)}
    new_file = not lic_path.exists()
    kept = refused = 0
    with open(lic_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i in range(0, len(titles), 50):
            if kept >= args.limit:
                break
            batch = [t for t in titles[i:i + 50] if t not in existing]
            if not batch:
                continue
            time.sleep(1)
            d = api({"action": "query", "titles": "|".join(batch), "prop": "imageinfo",
                     "iiprop": "url|extmetadata|size", "iiurlwidth": args.width})
            for page in d["query"]["pages"]:
                if kept >= args.limit or "imageinfo" not in page:
                    continue
                info = page["imageinfo"][0]
                meta = info.get("extmetadata", {})
                lic = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
                if not OK_LICENSES.match(lic):
                    refused += 1
                    continue
                url = info.get("thumburl") or info["url"]
                ext = Path(url.split("?")[0]).suffix.lower() or ".jpg"
                name = f"wm_{page['pageid']}{ext}"
                r = polite_get(url, timeout=120)
                if r.status_code != 200:
                    print(f"  [ignorée] {page['title']} (HTTP {r.status_code})")
                    continue
                (out / name).write_bytes(r.content)
                w.writerow(dict(file=f"wikimedia/{name}", source="Wikimedia Commons", title=page["title"],
                                author=strip_html(meta.get("Artist", {}).get("value", "inconnu")),
                                license=lic, license_url=meta.get("LicenseUrl", {}).get("value", ""),
                                url=info["url"].split("?")[0], page_url=info.get("descriptionurl", "")))
                f.flush()  # la licence est écrite tout de suite, même si le script est interrompu
                kept += 1
                time.sleep(0.5)  # politesse envers le serveur
    print(f"{kept} images téléchargées dans {out} | {refused} refusées (licence non compatible)")
    print(f"licences : {lic_path}")


if __name__ == "__main__":
    main()
