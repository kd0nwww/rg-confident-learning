"""Phase 6A Zero-Hallucination Official API Bibliography Fetcher (DEC-008).

Queries official Crossref REST API, PubMed E-utilities, and arXiv API directly
(HTTP 200 mandatory) to extract exact verbatim titles, full author lists
(exact given + family names), venues, volumes, issues, pages, years, and DOIs/arXiv IDs.

Hard rules:
- Zero LLM-guessed titles, author initials, or metadata fields.
- Drop duplicate Braverman & Shaffer (2010/2012 -> single 2012 DOI 10.1093/eurpub/ckp232).
- Drop Le Grand (2025) (SvedbergOpen).
- Verify author-surname & topic match on every HTTP 200 record to guard against wrong-DOI collisions.
- Flag any 404, mismatched, or irrelevant entry explicitly as UNVERIFIED_EXCLUDE.

Outputs:
- experiments/verified_bib_manifest.json
- manuscript/references_verified.bib
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_OUT = REPO_ROOT / "experiments" / "verified_bib_manifest.json"
DEFAULT_BIB_OUT = REPO_ROOT / "manuscript" / "references_verified.bib"

USER_AGENT = "RG-Confident-Learning-Research-Audit/1.0 (mailto:research-audit@example.org)"
TIMEOUT_SEC = 20
MAX_RETRIES = 3

# Spec entries: each item defines bib_key, intended paper description, expected surname tokens
# (for anti-collision verification), and ordered lookup strategies (doi / crossref_search / pubmed / arxiv).
CANDIDATE_SPECS: list[dict[str, Any]] = [
    {
        "bib_key": "andersson2025",
        "intended": "Andersson et al. (2025), JBA",
        "expected_surnames": ["andersson"],
        "lookups": [{"api": "crossref_doi", "id": "10.1556/2006.2025.00013"}],
    },
    {
        "bib_key": "andersson2026",
        "intended": "Andersson et al. (2026), EPJ Data Science (fallback Research Square)",
        "expected_surnames": ["andersson"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.1140/epjds/s13688-026-00698-3"},
            {"api": "crossref_doi", "id": "10.21203/rs.3.rs-8889984/v1"},
        ],
    },
    {
        "bib_key": "griffiths2016",
        "intended": "Auer & Griffiths (2016/2017) Should voluntary self-exclusion by gamblers be used as a proxy measure for problem gambling",
        "expected_surnames": ["griffiths"],
        "expected_title_tokens": ["self-exclusion", "proxy"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.15406/mojamt.2016.02.00019"},
            {
                "api": "crossref_search",
                "query": "Should voluntary self-exclusion by gamblers be used as a proxy measure for problem gambling",
            },
        ],
    },
    {
        "bib_key": "auer2024",
        "intended": "Auer & Griffiths (2024), IJMHA",
        "expected_surnames": ["auer", "griffiths"],
        "lookups": [{"api": "crossref_doi", "id": "10.1007/s11469-023-01056-4"}],
    },
    {
        "bib_key": "auer2026",
        "intended": "Auer & Griffiths (2026), IJMHA",
        "expected_surnames": ["auer", "griffiths"],
        "lookups": [{"api": "crossref_doi", "id": "10.1007/s11469-025-01602-2"}],
    },
    {
        "bib_key": "bates2024",
        "intended": "Bates, Hastie, & Tibshirani (2024), JASA — Cross-validation uncertainty",
        "expected_surnames": ["bates", "hastie", "tibshirani"],
        "lookups": [{"api": "crossref_doi", "id": "10.1080/01621459.2023.2197686"}],
    },
    {
        "bib_key": "braverman2012",
        "intended": "Braverman & Shaffer (2012), Eur. J. Public Health (single merged entry)",
        "expected_surnames": ["braverman", "shaffer"],
        "lookups": [{"api": "crossref_doi", "id": "10.1093/eurpub/ckp232"}],
    },
    {
        "bib_key": "braverman2013",
        "intended": "Braverman, LaPlante, Nelson, & Shaffer (2013), Psych. Addict. Behav.",
        "expected_surnames": ["braverman", "shaffer"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.1037/a0030847"},
            {
                "api": "crossref_search",
                "query": "Braverman LaPlante Nelson Shaffer 2013 Psychology of Addictive Behaviors internet gamblers",
            },
        ],
    },
    {
        "bib_key": "catania2021",
        "intended": "Catania & Griffiths (2021), IJERPH",
        "expected_surnames": ["catania", "griffiths"],
        "lookups": [{"api": "crossref_doi", "id": "10.3390/ijerph18042000"}],
    },
    {
        "bib_key": "challetbouju2020",
        "intended": "Challet-Bouju et al. (2020), JGS 36(4):1215-1238",
        "expected_surnames": ["challet-bouju"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.1007/s10899-019-09912-w"},
            {
                "api": "crossref_search",
                "query": "Challet-Bouju 2020 Journal of Gambling Studies online lottery gambling tracking",
            },
        ],
    },
    {
        "bib_key": "chibane2025",
        "intended": "Chibane et al. (2025), arXiv:2511.02738",
        "expected_surnames": ["chibane"],
        "lookups": [{"api": "arxiv", "id": "2511.02738"}],
    },
    {
        "bib_key": "edson2025",
        "intended": "Edson et al. (2025), JGS",
        "expected_surnames": ["edson"],
        "lookups": [{"api": "crossref_doi", "id": "10.1007/s10899-025-10391-1"}],
    },
    {
        "bib_key": "elkan2008",
        "intended": "Elkan & Noto (2008), KDD",
        "expected_surnames": ["elkan", "noto"],
        "lookups": [{"api": "crossref_doi", "id": "10.1145/1401890.1401920"}],
    },
    {
        "bib_key": "finkenwirth2021",
        "intended": "Finkenwirth et al. (2021), IGS 21(2):220-237",
        "expected_surnames": ["finkenwirth", "clark"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.1080/14459795.2021.1883705"},
            {
                "api": "crossref_search",
                "query": "Finkenwirth MacDonald Deng Lesch Clark 2021 International Gambling Studies self-exclusion",
            },
        ],
    },
    {
        "bib_key": "ghaharian2026",
        "intended": "Ghaharian et al. (2026), JGS (fallback arXiv:2511.21658)",
        "expected_surnames": ["ghaharian"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.1007/s10899-026-10483-6"},
            {"api": "arxiv", "id": "2511.21658"},
        ],
    },
    {
        "bib_key": "gray2012",
        "intended": "Gray, LaPlante, & Shaffer (2012), Psych. Addict. Behav.",
        "expected_surnames": ["gray", "laplante", "shaffer"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.1037/a0027545"},
            {
                "api": "crossref_search",
                "query": "Gray LaPlante Shaffer 2012 Psychology of Addictive Behaviors Behavioral Characteristics responsible gambling",
            },
        ],
    },
    {
        "bib_key": "heirene2026",
        "intended": "Heirene et al. (2026), JBA",
        "expected_surnames": ["heirene"],
        "lookups": [{"api": "crossref_doi", "id": "10.1556/2006.2025.00525"}],
    },
    {
        "bib_key": "hopfgartner2023",
        "intended": "Hopfgartner et al. (2023), JGS",
        "expected_surnames": ["hopfgartner"],
        "lookups": [{"api": "crossref_doi", "id": "10.1007/s10899-022-10149-z"}],
    },
    {
        "bib_key": "idrees2026",
        "intended": "Idrees et al. (2026), Research Square",
        "expected_surnames": ["idrees"],
        "lookups": [{"api": "crossref_doi", "id": "10.21203/rs.3.rs-11432555/v1"}],
    },
    {
        "bib_key": "jiao2024",
        "intended": "Jiao et al. (2024), arXiv:2403.15962",
        "expected_surnames": ["jiao"],
        "lookups": [
            {"api": "arxiv", "id": "2403.15962"},
            {"api": "arxiv", "id": "2403.15966"},
        ],
    },
    {
        "bib_key": "kumar2024",
        "intended": "Kumar & Lambert (2024), PeerJ CS (PULSNAR)",
        "expected_surnames": ["kumar", "lambert"],
        "lookups": [{"api": "crossref_doi", "id": "10.7717/peerj-cs.2451"}],
    },
    {
        "bib_key": "kumar2025",
        "intended": "Kumar et al. (2025), IEEE JBHI",
        "expected_surnames": ["kumar"],
        "lookups": [{"api": "crossref_doi", "id": "10.1109/JBHI.2024.3515805"}],
    },
    {
        "bib_key": "labrie2007",
        "intended": "LaBrie et al. (2007), JGS",
        "expected_surnames": ["labrie"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.1007/s10899-007-9067-3"},
            {
                "api": "crossref_search",
                "query": "LaBrie LaPlante Nelson Schumann Shaffer 2007 Assessing the playing field internet sports gambling",
            },
        ],
    },
    {
        "bib_key": "lundberg2020",
        "intended": "Lundberg et al. (2020), Nature Machine Intelligence",
        "expected_surnames": ["lundberg"],
        "lookups": [{"api": "crossref_doi", "id": "10.1038/s42256-019-0138-9"}],
    },
    {
        "bib_key": "luo2025",
        "intended": "Luo, Quan, & Xu (2025) Robust-GBDT Knowledge and Information Systems",
        "expected_surnames": ["luo"],
        "expected_title_tokens": ["robust-gbdt"],
        "lookups": [
            {"api": "crossref_doi", "id": "10.1007/s10115-025-02521-5"},
            {
                "api": "crossref_search",
                "query": "Robust-GBDT Leveraging robust loss for noisy and imbalanced classification with GBDT",
            },
        ],
    },
    {
        "bib_key": "luquiens2018",
        "intended": "Luquiens et al. (2018), BMJ Open",
        "expected_surnames": ["luquiens"],
        "lookups": [{"api": "crossref_doi", "id": "10.1136/bmjopen-2018-022541"}],
    },
    {
        "bib_key": "morampudi2026",
        "intended": "Morampudi et al. (2026), Algorithms",
        "expected_surnames": ["morampudi"],
        "lookups": [{"api": "crossref_doi", "id": "10.3390/a19090730"}],
    },
    {
        "bib_key": "murch2024chbr",
        "intended": "Murch, Kairouz, & French (2024), CHB Reports",
        "expected_surnames": ["murch"],
        "lookups": [{"api": "crossref_doi", "id": "10.1016/j.chbr.2024.100427"}],
    },
    {
        "bib_key": "murch2025igs",
        "intended": "Murch, Kairouz, & French (2025), IGS",
        "expected_surnames": ["murch"],
        "lookups": [{"api": "crossref_doi", "id": "10.1080/14459795.2024.2412051"}],
    },
    {
        "bib_key": "nadeau2003",
        "intended": "Nadeau & Bengio (2003), Machine Learning — Corrected repeated-CV t-test",
        "expected_surnames": ["nadeau", "bengio"],
        "lookups": [{"api": "crossref_doi", "id": "10.1023/A:1024068626366"}],
    },
    {
        "bib_key": "nelson2022",
        "intended": "Nelson et al. (2022), Psych. Addict. Behav.",
        "expected_surnames": ["nelson"],
        "lookups": [{"api": "crossref_doi", "id": "10.1037/adb0000829"}],
    },
    {
        "bib_key": "nelson2024",
        "intended": "Nelson et al. (2024), JGS (PMID 38592617)",
        "expected_surnames": ["nelson"],
        "lookups": [
            {"api": "pubmed_pmid", "id": "38592617"},
            {"api": "crossref_doi", "id": "10.1007/s10899-024-10294-7"},
        ],
    },
    {
        "bib_key": "northcutt2021",
        "intended": "Northcutt, Jiang, & Chuang (2021), JAIR",
        "expected_surnames": ["northcutt", "jiang", "chuang"],
        "lookups": [{"api": "crossref_doi", "id": "10.1613/jair.1.12125"}],
    },
    {
        "bib_key": "perrot2022",
        "intended": "Perrot et al. (2022), JBA",
        "expected_surnames": ["perrot"],
        "lookups": [{"api": "crossref_doi", "id": "10.1556/2006.2022.00063"}],
    },
    {
        "bib_key": "sandor2024",
        "intended": "Sandor & Bako (2024), JGS",
        "expected_surnames": ["sandor", "sándor", "bako", "bakó"],
        "any_surname_match": True,
        "lookups": [{"api": "crossref_doi", "id": "10.1007/s10899-024-10297-4"}],
    },
    {
        "bib_key": "su2026",
        "intended": "Su et al. (2026), arXiv:2605.04671",
        "expected_surnames": ["su"],
        "lookups": [{"api": "arxiv", "id": "2605.04671"}],
    },
    {
        "bib_key": "trerotola2026",
        "intended": "Trerotola, Calvaresi, & Parente (2025/2026), LNCS — verify cleanlab relevance!",
        "expected_surnames": ["trerotola"],
        "check_cleanlab_relevance": True,
        "lookups": [{"api": "crossref_doi", "id": "10.1007/978-3-032-21811-7_16"}],
    },
    {
        "bib_key": "ukhov2021",
        "intended": "Ukhov et al. (2021), JGS",
        "expected_surnames": ["ukhov"],
        "lookups": [{"api": "crossref_doi", "id": "10.1007/s10899-020-09964-z"}],
    },
    {
        "bib_key": "zhang2018",
        "intended": "Zhang & Sabuncu (2018) Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels",
        "expected_surnames": ["zhang", "sabuncu"],
        "expected_title_tokens": ["generalized cross entropy"],
        "lookups": [
            {"api": "arxiv", "id": "1805.07836"},
            {
                "api": "crossref_search",
                "query": "Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels Zhang Sabuncu",
            },
        ],
    },
]

EXPLICIT_DROPS: list[dict[str, str]] = [
    {
        "bib_key": "braverman2010",
        "reason": "Duplicate of braverman2012 (same paper; merged to single official DOI 10.1093/eurpub/ckp232 per DEC-008).",
    },
    {
        "bib_key": "legrand2025",
        "reason": "Explicitly dropped per DEC-008 (low-tier SvedbergOpen venue).",
    },
]


def _http_get(url: str, accept: str = "application/json") -> tuple[int, str]:
    """Perform HTTP GET with polite User-Agent, timeout, and exponential retry."""
    headers = {"User-Agent": USER_AGENT, "Accept": accept}
    last_status = 0
    last_body = ""
    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
                status = int(resp.getcode())
                body = resp.read().decode("utf-8", errors="replace")
                return status, body
        except urllib.error.HTTPError as e:
            last_status = int(e.code)
            try:
                last_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                last_body = str(e)
            if last_status in (404, 400, 410):
                return last_status, last_body
            time.sleep(1.0 * (attempt + 1))
        except Exception as e:
            last_status = 0
            last_body = f"{type(e).__name__}: {e}"
            time.sleep(1.0 * (attempt + 1))
    return last_status, last_body


def _clean_text(s: str) -> str:
    """Clean XML/HTML tags and collapse whitespace without altering wording."""
    if not s:
        return ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_crossref_year(msg: dict[str, Any]) -> int | None:
    """Extract canonical publication year from Crossref work JSON (print > journal-issue > published > issued)."""
    jissue = msg.get("journal-issue") or {}
    candidates = [
        msg.get("published-print", {}).get("date-parts"),
        jissue.get("published-print", {}).get("date-parts"),
        jissue.get("published-online", {}).get("date-parts"),
        msg.get("published", {}).get("date-parts"),
        msg.get("issued", {}).get("date-parts"),
        msg.get("published-online", {}).get("date-parts"),
        msg.get("created", {}).get("date-parts"),
    ]
    for part in candidates:
        if part and isinstance(part, list) and part[0] and isinstance(part[0][0], int):
            return int(part[0][0])
    return None


def _parse_crossref_work(msg: dict[str, Any], http_status: int, api_label: str) -> dict[str, Any]:
    titles = msg.get("title") or []
    title = _clean_text(titles[0]) if titles else ""
    subtitles = msg.get("subtitle") or []
    if subtitles and _clean_text(subtitles[0]) and _clean_text(subtitles[0]).lower() not in title.lower():
        title = f"{title}: {_clean_text(subtitles[0])}"

    authors_raw = msg.get("author") or []
    authors: list[dict[str, str]] = []
    for a in authors_raw:
        fam = _clean_text(a.get("family", ""))
        giv = _clean_text(a.get("given", ""))
        if fam or giv:
            authors.append({"given": giv, "family": fam})
        elif a.get("name"):
            authors.append({"given": "", "family": _clean_text(a["name"])})

    container = msg.get("container-title") or []
    venue = _clean_text(container[0]) if container else ""
    cr_type = str(msg.get("type", "")).lower()
    if cr_type in ("proceedings-article",):
        entry_type = "inproceedings"
    elif cr_type in ("book-chapter", "book-section"):
        entry_type = "incollection"
    elif cr_type in ("posted-content",):
        entry_type = "misc"
    else:
        entry_type = "article"

    volume = _clean_text(str(msg.get("volume", "")))
    issue = _clean_text(str(msg.get("issue", "")))
    page = _clean_text(str(msg.get("page", "")))
    if not page and msg.get("article-number"):
        page = _clean_text(str(msg.get("article-number", "")))
    publisher = _clean_text(str(msg.get("publisher", "")))
    doi = _clean_text(str(msg.get("DOI", "")))
    year = _extract_crossref_year(msg)
    abstract = _clean_text(str(msg.get("abstract", "")))

    return {
        "http_status": http_status,
        "source_api": api_label,
        "entry_type": entry_type,
        "crossref_type": cr_type,
        "exact_title": title,
        "exact_authors": authors,
        "venue": venue,
        "volume": volume,
        "number": issue,
        "pages": page,
        "year": year,
        "publisher": publisher,
        "doi": doi,
        "arxiv_id": "",
        "pmid": "",
        "abstract_snippet": abstract[:600] if abstract else "",
    }


def fetch_crossref_doi(doi: str) -> tuple[int, dict[str, Any] | None, str]:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
    status, body = _http_get(url)
    if status != 200:
        return status, None, f"HTTP {status} for Crossref DOI {doi}"
    try:
        data = json.loads(body)
        msg = data["message"]
        return status, _parse_crossref_work(msg, status, "crossref_rest_api"), ""
    except Exception as e:
        return status, None, f"Parse error for Crossref DOI {doi}: {e}"


def fetch_crossref_search(query: str, expected_surnames: list[str], expected_title_tokens: list[str] | None = None) -> tuple[int, dict[str, Any] | None, str]:
    qs = urllib.parse.urlencode({"query.bibliographic": query, "rows": 5})
    url = f"https://api.crossref.org/works?{qs}"
    status, body = _http_get(url)
    if status != 200:
        return status, None, f"HTTP {status} for Crossref search '{query}'"
    try:
        items = json.loads(body).get("message", {}).get("items", [])
    except Exception as e:
        return status, None, f"Parse error for Crossref search '{query}': {e}"

    for item in items:
        rec = _parse_crossref_work(item, status, "crossref_search_api")
        if _record_matches_expected(rec, expected_surnames, expected_title_tokens, any_surname=False):
            # Re-fetch by exact DOI to get canonical HTTP 200 DOI record!
            if rec["doi"]:
                d_st, d_rec, d_err = fetch_crossref_doi(rec["doi"])
                if d_st == 200 and d_rec is not None:
                    d_rec["source_api"] = "crossref_rest_api (via_search_doi)"
                    return d_st, d_rec, ""
            return status, rec, ""
    return status, None, f"No matching candidate in Crossref search '{query}'"


def fetch_pubmed_pmid(pmid: str) -> tuple[int, dict[str, Any] | None, str]:
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={urllib.parse.quote(pmid)}&retmode=json"
    status, body = _http_get(url)
    if status != 200:
        return status, None, f"HTTP {status} for PubMed PMID {pmid}"
    try:
        data = json.loads(body)
        item = data.get("result", {}).get(str(pmid))
        if not item or "error" in item:
            return 404, None, f"PubMed PMID {pmid} not found"
        title = _clean_text(str(item.get("title", ""))).rstrip(".")
        authors: list[dict[str, str]] = []
        for a in item.get("authors", []):
            name = _clean_text(str(a.get("name", "")))
            parts = name.split(" ")
            if len(parts) >= 2:
                authors.append({"given": " ".join(parts[1:]), "family": parts[0]})
            elif name:
                authors.append({"given": "", "family": name})
        doi = ""
        for aid in item.get("articleids", []):
            if aid.get("idtype") == "doi":
                doi = _clean_text(str(aid.get("value", "")))
                break
        # If PubMed gives a DOI, also fetch Crossref for full given names!
        if doi:
            cr_st, cr_rec, _ = fetch_crossref_doi(doi)
            if cr_st == 200 and cr_rec is not None:
                cr_rec["pmid"] = str(pmid)
                cr_rec["source_api"] = "pubmed_eutils+crossref_rest_api"
                return cr_st, cr_rec, ""
        pubdate = str(item.get("pubdate", ""))
        m_yr = re.search(r"(19|20)\d{2}", pubdate)
        year = int(m_yr.group(0)) if m_yr else None
        return status, {
            "http_status": status,
            "source_api": "pubmed_eutils_api",
            "entry_type": "article",
            "crossref_type": "pubmed",
            "exact_title": title,
            "exact_authors": authors,
            "venue": _clean_text(str(item.get("fulljournalname") or item.get("source") or "")),
            "volume": _clean_text(str(item.get("volume", ""))),
            "number": _clean_text(str(item.get("issue", ""))),
            "pages": _clean_text(str(item.get("pages", ""))),
            "year": year,
            "publisher": "",
            "doi": doi,
            "arxiv_id": "",
            "pmid": str(pmid),
            "abstract_snippet": "",
        }, ""
    except Exception as e:
        return status, None, f"Parse error for PubMed PMID {pmid}: {e}"


def fetch_arxiv_id(arxiv_id: str) -> tuple[int, dict[str, Any] | None, str]:
    url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}"
    status, body = _http_get(url, accept="application/atom+xml")
    if status != 200:
        return status, None, f"HTTP {status} for arXiv {arxiv_id}"
    try:
        ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        root = ET.fromstring(body)
        entries = root.findall("atom:entry", ns)
        if not entries:
            return 404, None, f"arXiv {arxiv_id} returned 0 entries"
        entry = entries[0]
        title_el = entry.find("atom:title", ns)
        title = _clean_text(title_el.text if title_el is not None and title_el.text else "")
        if not title or title.lower() == "error":
            return 404, None, f"arXiv {arxiv_id} invalid/missing entry"
        authors: list[dict[str, str]] = []
        for a_el in entry.findall("atom:author", ns):
            n_el = a_el.find("atom:name", ns)
            full = _clean_text(n_el.text if n_el is not None and n_el.text else "")
            if full:
                parts = full.split(" ")
                if len(parts) >= 2:
                    authors.append({"given": " ".join(parts[:-1]), "family": parts[-1]})
                else:
                    authors.append({"given": "", "family": full})
        if not authors:
            return 404, None, f"arXiv {arxiv_id} has 0 authors"
        pub_el = entry.find("atom:published", ns)
        pub_txt = pub_el.text if pub_el is not None and pub_el.text else ""
        m_yr = re.search(r"(19|20)\d{2}", pub_txt)
        year = int(m_yr.group(0)) if m_yr else None
        sum_el = entry.find("atom:summary", ns)
        abstract = _clean_text(sum_el.text if sum_el is not None and sum_el.text else "")
        doi_el = entry.find("arxiv:doi", ns)
        doi = _clean_text(doi_el.text if doi_el is not None and doi_el.text else "")
        jref_el = entry.find("arxiv:journal_ref", ns)
        jref = _clean_text(jref_el.text if jref_el is not None and jref_el.text else "")
        return status, {
            "http_status": status,
            "source_api": "arxiv_api",
            "entry_type": "misc",
            "crossref_type": "arxiv_preprint",
            "exact_title": title,
            "exact_authors": authors,
            "venue": jref,
            "volume": "",
            "number": "",
            "pages": "",
            "year": year,
            "publisher": "",
            "doi": doi,
            "arxiv_id": arxiv_id,
            "pmid": "",
            "abstract_snippet": abstract[:600],
        }, ""
    except Exception as e:
        return status, None, f"Parse error for arXiv {arxiv_id}: {e}"


def _norm_ascii(s: str) -> str:
    return re.sub(r"[^a-z0-9\s-]", "", s.lower())


def _record_matches_expected(
    rec: dict[str, Any],
    expected_surnames: list[str],
    expected_title_tokens: list[str] | None = None,
    any_surname: bool = False,
) -> bool:
    fam_str = " ".join(a.get("family", "") for a in rec.get("exact_authors", [])).lower()
    fam_ascii = _norm_ascii(fam_str)
    if expected_surnames:
        if any_surname:
            ok_auth = any((s.lower() in fam_str) or (_norm_ascii(s) in fam_ascii) for s in expected_surnames)
        else:
            ok_auth = all((s.lower() in fam_str) or (_norm_ascii(s) in fam_ascii) for s in expected_surnames)
        if not ok_auth:
            return False
    if expected_title_tokens:
        t_low = rec.get("exact_title", "").lower()
        if not all(tok.lower() in t_low for tok in expected_title_tokens):
            return False
    return True


def _latex_escape(text: str) -> str:
    """Minimal safe escaping for BibTeX field values while preserving exact UTF-8/wording."""
    s = text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    return s


def _protect_title_caps(title: str) -> str:
    """Preserve uppercase acronyms / exact title casing via braces on acronyms/proper terms."""
    # Wrap standalone all-caps acronyms (2+ letters) or mixed-case tokens (e.g., TreeSHAP, PULSNAR, PlayNow.com)
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("{") and tok.endswith("}"):
            return tok
        if re.search(r"[A-Z]{2,}|[a-z][A-Z]", tok):
            return "{" + tok + "}"
        return tok

    escaped = _latex_escape(title)
    return re.sub(r"\b[A-Za-z0-9.-]+\b", _repl, escaped)


def _format_bibtex_authors(authors: list[dict[str, str]]) -> str:
    parts = []
    for a in authors:
        fam = _latex_escape(a.get("family", "").strip())
        giv = _latex_escape(a.get("given", "").strip())
        # Normalize Crossref deposit quirk where a single middle initial is prefixed to family (e.g., "D Griffiths")
        m_mid = re.match(r"^([A-Z]\.?)\s+([A-Za-z][A-Za-z'-]+)$", fam)
        if m_mid and giv:
            giv = f"{giv} {m_mid.group(1)}"
            fam = m_mid.group(2)
        if fam and giv:
            parts.append(f"{fam}, {giv}")
        elif fam:
            parts.append("{" + fam + "}")
        elif giv:
            parts.append(giv)
    return " and ".join(parts)


def format_bibtex_entry(bib_key: str, rec: dict[str, Any]) -> str:
    etype = rec["entry_type"]
    fields: list[tuple[str, str]] = []
    fields.append(("author", _format_bibtex_authors(rec["exact_authors"])))
    fields.append(("title", _protect_title_caps(rec["exact_title"])))

    if etype == "article" and rec.get("venue"):
        fields.append(("journal", _latex_escape(rec["venue"])))
    elif etype in ("inproceedings", "incollection") and rec.get("venue"):
        fields.append(("booktitle", _latex_escape(rec["venue"])))
    elif etype == "misc" and rec.get("venue"):
        fields.append(("howpublished", _latex_escape(rec["venue"])))

    if rec.get("volume"):
        fields.append(("volume", _latex_escape(rec["volume"])))
    if rec.get("number"):
        fields.append(("number", _latex_escape(rec["number"])))
    if rec.get("pages"):
        pages = rec["pages"].replace("–", "--").replace("—", "--")
        if re.match(r"^\d+-\d+$", pages):
            pages = pages.replace("-", "--")
        fields.append(("pages", _latex_escape(pages)))
    if rec.get("year"):
        fields.append(("year", str(rec["year"])))
    if rec.get("publisher") and etype in ("inproceedings", "incollection"):
        fields.append(("publisher", _latex_escape(rec["publisher"])))
    if rec.get("doi"):
        fields.append(("doi", rec["doi"]))
    if rec.get("arxiv_id"):
        fields.append(("eprint", rec["arxiv_id"]))
        fields.append(("archivePrefix", "arXiv"))
    if rec.get("pmid"):
        fields.append(("note", f"PMID: {rec['pmid']}"))

    lines = [f"@{etype}{{{bib_key},"]
    for idx, (k, v) in enumerate(fields):
        comma = "," if idx < len(fields) - 1 else ""
        lines.append(f"  {k:<13} = {{{v}}}{comma}")
    lines.append("}")
    return "\n".join(lines)


def run_verification(
    manifest_out: Path = DEFAULT_MANIFEST_OUT,
    bib_out: Path = DEFAULT_BIB_OUT,
) -> dict[str, Any]:
    """Fetch, verify, audit, and emit verified_bib_manifest.json and references_verified.bib."""
    records_manifest: list[dict[str, Any]] = []
    included_bibs: list[str] = []
    seen_dois: dict[str, str] = {}

    for idx, spec in enumerate(CANDIDATE_SPECS, start=1):
        bib_key = spec["bib_key"]
        print(f"[Bib {idx:02d}/{len(CANDIDATE_SPECS)}] Verifying {bib_key} ({spec['intended']}) ...", flush=True)
        attempts: list[dict[str, Any]] = []
        chosen: dict[str, Any] | None = None
        status_label = "UNVERIFIED_EXCLUDE"
        exclusion_reason = ""

        for lk in spec["lookups"]:
            api = lk["api"]
            if api == "crossref_doi":
                st, rec, err = fetch_crossref_doi(lk["id"])
            elif api == "crossref_search":
                st, rec, err = fetch_crossref_search(
                    lk["query"],
                    spec.get("expected_surnames", []),
                    spec.get("expected_title_tokens"),
                )
            elif api == "pubmed_pmid":
                st, rec, err = fetch_pubmed_pmid(lk["id"])
            elif api == "arxiv":
                st, rec, err = fetch_arxiv_id(lk["id"])
            else:
                raise ValueError(f"Unknown API {api}")

            att_info: dict[str, Any] = {
                "api": api,
                "target": lk.get("id") or lk.get("query"),
                "http_status": st,
                "error": err,
            }
            if rec is not None:
                att_info["returned_title"] = rec["exact_title"]
                att_info["returned_authors"] = [
                    f"{a['given']} {a['family']}".strip() for a in rec["exact_authors"]
                ]
                att_info["returned_year"] = rec["year"]
                att_info["returned_doi"] = rec["doi"]
                matched = _record_matches_expected(
                    rec,
                    spec.get("expected_surnames", []),
                    spec.get("expected_title_tokens"),
                    any_surname=bool(spec.get("any_surname_match", False)),
                )
                att_info["surname_and_title_match"] = matched
                attempts.append(att_info)
                if st == 200 and matched:
                    chosen = rec
                    break
            else:
                att_info["surname_and_title_match"] = False
                attempts.append(att_info)
            time.sleep(0.20)

        # Special relevance check for Trerotola (DEC-008: verify if cleanlab is actually used; drop if irrelevant)
        cleanlab_check: dict[str, Any] | None = None
        if chosen is not None and spec.get("check_cleanlab_relevance"):
            blob = (chosen.get("exact_title", "") + " " + chosen.get("abstract_snippet", "")).lower()
            has_cleanlab = "cleanlab" in blob or "confident learning" in blob
            has_shap = "shap" in blob or "explainab" in blob or "xai" in blob
            cleanlab_check = {
                "mentions_cleanlab_or_cl_in_metadata": has_cleanlab,
                "mentions_shap_or_xai_in_metadata": has_shap,
                "abstract_present": bool(chosen.get("abstract_snippet")),
                "title": chosen.get("exact_title", ""),
            }
            if not has_cleanlab:
                status_label = "UNVERIFIED_EXCLUDE"
                exclusion_reason = (
                    "Excluded per DEC-008 relevance gate: official Crossref metadata/title "
                    f"('{chosen['exact_title']}') does not verify cleanlab/confident-learning usage."
                )
                chosen = None

        if chosen is not None:
            doi_low = chosen.get("doi", "").lower()
            if doi_low and doi_low in seen_dois:
                status_label = "DUPLICATE_EXCLUDE"
                exclusion_reason = f"Duplicate DOI {chosen['doi']} already included under {seen_dois[doi_low]}"
                chosen = None
            else:
                if doi_low:
                    seen_dois[doi_low] = bib_key
                status_label = "VERIFIED_INCLUDE"
                included_bibs.append(format_bibtex_entry(bib_key, chosen))
        elif not exclusion_reason:
            last_st = attempts[-1]["http_status"] if attempts else 0
            exclusion_reason = (
                f"Failed API verification across {len(attempts)} lookup(s); last HTTP status={last_st}. "
                "Flagged UNVERIFIED_EXCLUDE (zero guessing permitted)."
            )

        rec_out: dict[str, Any] = {
            "bib_key": bib_key,
            "intended": spec["intended"],
            "status": status_label,
            "exclusion_reason": exclusion_reason,
            "http_status": chosen["http_status"] if chosen else (attempts[0]["http_status"] if attempts else 0),
            "source_api": chosen["source_api"] if chosen else (attempts[0]["api"] if attempts else ""),
            "exact_title": chosen["exact_title"] if chosen else "",
            "exact_authors": [
                f"{a['given']} {a['family']}".strip() for a in chosen["exact_authors"]
            ] if chosen else [],
            "venue": chosen["venue"] if chosen else "",
            "volume": chosen["volume"] if chosen else "",
            "number": chosen["number"] if chosen else "",
            "pages": chosen["pages"] if chosen else "",
            "year": chosen["year"] if chosen else None,
            "doi": chosen["doi"] if chosen else "",
            "arxiv_id": chosen["arxiv_id"] if chosen else "",
            "pmid": chosen["pmid"] if chosen else "",
            "attempts": attempts,
        }
        if cleanlab_check is not None:
            rec_out["cleanlab_relevance_check"] = cleanlab_check
        records_manifest.append(rec_out)
        print(
            f"    -> {status_label} (HTTP {rec_out['http_status']}, api={rec_out['source_api']}) "
            f"{rec_out['exact_title'][:75] or exclusion_reason[:75]}",
            flush=True,
        )

    verified = [r for r in records_manifest if r["status"] == "VERIFIED_INCLUDE"]
    excluded = [r for r in records_manifest if r["status"] != "VERIFIED_INCLUDE"]

    manifest_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "Zero-Hallucination API-Verified Bibliography (DEC-008): 100% HTTP 200 from Crossref/PubMed/arXiv.",
        "counts": {
            "candidates_queried": len(CANDIDATE_SPECS),
            "verified_included": len(verified),
            "unverified_or_excluded": len(excluded),
            "explicit_policy_drops": len(EXPLICIT_DROPS),
        },
        "explicit_drops": EXPLICIT_DROPS,
        "entries": records_manifest,
    }

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    bib_header = "\n".join(
        [
            "% Auto-generated by src/fetch_verified_bib.py (DEC-008 / Phase 6A).",
            "% 100% HTTP-200 verified directly from official Crossref REST API, PubMed E-utilities, and arXiv API.",
            "% Zero LLM-paraphrased titles or guessed author names.",
            f"% Verified included entries: {len(verified)} | Generated UTC: {manifest_payload['generated_at_utc']}",
            "",
        ]
    )
    bib_out.parent.mkdir(parents=True, exist_ok=True)
    bib_out.write_text(bib_header + "\n\n".join(included_bibs) + "\n", encoding="utf-8")
    print(
        f"[Bib] Complete: {len(verified)} VERIFIED_INCLUDE, {len(excluded)} EXCLUDED -> {manifest_out} & {bib_out}",
        flush=True,
    )
    return manifest_payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch 100% API-verified BibTeX from Crossref/PubMed/arXiv.")
    ap.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_OUT)
    ap.add_argument("--bib-out", type=Path, default=DEFAULT_BIB_OUT)
    args = ap.parse_args(argv)
    run_verification(manifest_out=args.manifest_out, bib_out=args.bib_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
