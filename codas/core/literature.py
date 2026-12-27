"""Where CoDaS can look up published work, and a probe of which sources answer from this machine.

Only query text ever leaves the machine: a short phrase about constructs and outcomes, never data. The
All of Us data use agreement forbids giving any tool access that could export participant-level data, and
the Workbench monitors outbound traffic, so every request is counted (``EGRESS``) and capped
(``CODAS_LITERATURE_MAX_REQUESTS`` per process).

Sources, and why each is or is not used:

* Europe PMC, Crossref, OpenAlex, NCBI E-utilities (PubMed), Semantic Scholar: open bibliographic APIs that
  return identifiers (PMID, DOI), titles, journals, years, publication types and citation counts, and allow
  caching. These are what a citation can point to.
* Nature and the other Springer Nature journals: their papers are indexed by DOI in Crossref, OpenAlex and
  Europe PMC (the probe checks the Nature Portfolio DOI prefix 10.1038 through Crossref). Springer Nature's
  own Metadata API needs a key; it is probed only when SPRINGER_NATURE_API_KEY is set (a workspace secret).
* Google Search grounding (Gemini on Vertex): web context for the agents' reasoning. Its terms forbid
  caching the results and harvesting the links, so its replies are never stored or reused, and its redirect
  links are not citations.
* Google Scholar: not used. It has no API, and its terms forbid automated queries.

What the agents cite comes from Europe PMC (search, with hit counts, publication types and citation counts)
and Crossref (looking a DOI up). Each retrieved paper has a key, ``PMID:<id>`` or ``DOI:<doi>``, that the
agents write as a citation token (``[PMID:...]``); a token that is not among the papers a run retrieved is
not a citation. How established a construct is for an outcome is counted (``evidence``), not judged.
Responses are cached on disk (these APIs allow it), so a repeated query is not sent again.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

# A fixed, generic probe query and a known published DOI: they say nothing about any analysis.
PROBE_QUERY = "wearable"
KNOWN_DOI = "10.1038/s41591-022-02012-w"
MAX_REQUESTS = int(os.getenv("CODAS_LITERATURE_MAX_REQUESTS", "3000"))
TIMEOUT_S = float(os.getenv("CODAS_LITERATURE_TIMEOUT_S", "15"))
_USER_AGENT = "CoDaS-literature/1.0"
# Bytes sent and received by every literature request in this process (request line and headers are
# estimated from the URL and the headers sent).
EGRESS = {"requests": 0, "sent_bytes": 0, "received_bytes": 0}


@dataclass(frozen=True)
class Provider:
    name: str
    probe_url: str
    key_env: str | None = None  # the provider needs this environment variable (an API key)


PROVIDERS = (
    Provider("Europe PMC", "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&format=json&pageSize=1"),
    Provider("Crossref", "https://api.crossref.org/works?query={q}&rows=1"),
    Provider("Crossref (Nature Portfolio DOIs, 10.1038)",
             "https://api.crossref.org/works?query={q}&filter=prefix:10.1038&rows=1"),
    Provider("OpenAlex", "https://api.openalex.org/works?search={q}&per-page=1"),
    Provider("NCBI E-utilities (PubMed)",
             "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={q}&retmax=1&retmode=json"),
    Provider("Semantic Scholar", "https://api.semanticscholar.org/graph/v1/paper/search?query={q}&limit=1&fields=title"),
    Provider("Springer Nature Metadata API", "https://api.springernature.com/meta/v2/json?q={q}&p=1&api_key={key}",
             key_env="SPRINGER_NATURE_API_KEY"),
    # The query forms the evidence search uses: title-or-abstract fields with a review filter, and looking a
    # published paper up by its DOI (the All of Us step-count paper, Master et al. 2022).
    Provider("Europe PMC, fielded query with a review filter",
             "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%28TITLE%3A%22{q}%22%20OR%20ABSTRACT%3A"
             "%22{q}%22%29%20AND%20PUB_TYPE%3A%22review%22&format=json&pageSize=1"),
    Provider("Europe PMC, lookup by DOI",
             "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI%3A%22" + KNOWN_DOI.replace("/", "%2F")
             + "%22&format=json&pageSize=1"),
    Provider("Crossref, lookup by DOI", "https://api.crossref.org/works/" + KNOWN_DOI),
)
NOT_USED = {"Google Scholar": "not used: no API, and its terms forbid automated queries"}


class EgressLimit(RuntimeError):
    """This process has made as many literature requests as it may."""


def _urlopen(url: str, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https hosts
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read() if exc.fp else b""


def get(url: str, *, opener: Callable[[str, float], tuple[int, bytes]] | None = None,
        timeout: float = TIMEOUT_S) -> tuple[int, bytes]:
    """One counted GET. Raises EgressLimit past MAX_REQUESTS; network errors propagate."""
    if EGRESS["requests"] >= MAX_REQUESTS:
        raise EgressLimit(f"{MAX_REQUESTS} literature requests already made in this run")
    EGRESS["requests"] += 1
    EGRESS["sent_bytes"] += len(url) + len(_USER_AGENT) + 64
    status, body = (opener or _urlopen)(url, timeout)
    EGRESS["received_bytes"] += len(body)
    return status, body


def probe(*, opener: Callable[[str, float], tuple[int, bytes]] | None = None, grounding: Any = None,
          timeout: float = 10.0) -> list[dict[str, Any]]:
    """Which literature sources answer from here: one tiny query per source.

    ``grounding`` is a callable returning a ``core.gemini.GroundedResponse`` for a query (the notebook
    passes ``gemini.generate_grounded_reply``); without it Google Search grounding is not probed. Returns
    one row per source: whether it answered, the HTTP status, the latency and the bytes received, or why
    it was not tried."""
    rows: list[dict[str, Any]] = []
    for p in PROVIDERS:
        row: dict[str, Any] = {"source": p.name, "reachable": False, "status": None, "latency_ms": None,
                               "received_bytes": None, "note": ""}
        key = os.getenv(p.key_env, "").strip() if p.key_env else ""
        if p.key_env and not key:
            row["note"] = f"needs {p.key_env} (not set); Nature papers are found by DOI through the open indexes"
            rows.append(row)
            continue
        started = time.monotonic()
        try:
            status, body = get(p.probe_url.format(q=PROBE_QUERY, key=key), opener=opener, timeout=timeout)
            row.update(status=status, received_bytes=len(body), reachable=200 <= status < 300,
                       note="" if 200 <= status < 300 else "answered with an error status")
        except EgressLimit as exc:
            row["note"] = str(exc)
        except Exception as exc:  # noqa: BLE001 - a probe reports any failure, it never raises
            row["note"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        row["latency_ms"] = round((time.monotonic() - started) * 1000)
        rows.append(row)
    if grounding is not None:
        row = {"source": "Google Search grounding (Gemini, Vertex)", "reachable": False, "status": None,
               "latency_ms": None, "received_bytes": None, "note": ""}
        started = time.monotonic()
        try:
            reply = grounding("Cohort studies of wearable step counts and all-cause mortality")
            row["reachable"] = bool(reply.text and reply.sources)
            row["note"] = (f"{len(reply.sources)} web sources via {reply.model}; web context only (its terms "
                           "forbid caching or harvesting the links)" if reply.sources else
                           (reply.error or "answered without sources")[:160])
        except Exception as exc:  # noqa: BLE001
            row["note"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        row["latency_ms"] = round((time.monotonic() - started) * 1000)
        rows.append(row)
    rows += [{"source": name, "reachable": None, "status": None, "latency_ms": None, "received_bytes": None,
              "note": why} for name, why in NOT_USED.items()]
    return rows

# --- Papers a citation can point to: Europe PMC search, Crossref lookup, evidence counts, citation tokens ----

# How the evidence on a construct and an outcome is classed, from counts alone.
ESTABLISHED_PAPERS = int(os.getenv("CODAS_NOVELTY_ESTABLISHED_PAPERS", "10"))
ESTABLISHED_REVIEWS = int(os.getenv("CODAS_NOVELTY_ESTABLISHED_REVIEWS", "1"))
NOT_ASSESSED = "not assessed"
_MAX_QUERY = 300
_EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_OPENALEX = "https://api.openalex.org/works"
_CROSSREF = "https://api.crossref.org/works"
_NCBI_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_NCBI_BIOC = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json"
_EUROPE_PMC_UNREACHABLE = False  # set per-process when ebi.ac.uk resets/blocks connections so OpenAlex is used directly
_REVIEW_TYPES = ('"review"', '"systematic review"', '"meta-analysis"')
_RETRY_STATUS = {429, 500, 502, 503, 504}
_PAUSE_S = float(os.getenv("CODAS_LITERATURE_PAUSE_S", "0.2"))  # between requests to one service
_sleep = time.sleep  # tests replace it
# A citation in agent text: [PMID:12345678] or [DOI:10.1038/s41591-022-02012-w]. Any bracketed PMID or DOI
# counts as one, well formed or not, so a made-up key is caught by the store check rather than ignored.
TOKEN = re.compile(r"\[((?:PMID|DOI):[^\]\s]+)\]")
_LONG_DIGITS = re.compile(r"\d{5,}")
_SMALL_COUNT = re.compile(r"\b([1-9]|1\d|20)(\s+)(people|persons|participants|patients|subjects|cases|individuals)\b",
                          re.IGNORECASE)


class Unreachable(RuntimeError):
    """A bibliographic service did not answer usefully (network, HTTP error, or the request cap)."""


@dataclass(frozen=True)
class Paper:
    """One retrieved paper, as a citation can point to it."""

    source: str
    title: str
    pmid: str | None = None
    doi: str | None = None
    journal: str | None = None
    year: int | None = None
    pub_types: tuple[str, ...] = ()
    cited_by: int | None = None
    abstract: str | None = None
    pmcid: str | None = None

    @property
    def key(self) -> str | None:
        """The citation token's content: ``PMID:<id>`` when there is a PubMed id, else ``DOI:<doi>``."""
        return f"PMID:{self.pmid}" if self.pmid else f"DOI:{self.doi}" if self.doi else None

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "source": self.source, "title": self.title, "pmid": self.pmid, "doi": self.doi,
                "pmcid": self.pmcid, "journal": self.journal, "year": self.year, "pub_types": list(self.pub_types),
                "cited_by": self.cited_by, "abstract": self.abstract}


TOP_JOURNALS: tuple[str, ...] = (
    "Nature", "Nature Medicine", "Nature Biomedical Engineering", "Nature Communications",
    "Nature Aging", "Nature Genetics", "Science", "Science Translational Medicine", "Cell",
    "New England Journal of Medicine", "Lancet", "The Lancet", "The Lancet Digital Health",
    "JAMA", "Circulation", "European Heart Journal", "Journal of the American College of Cardiology",
    "npj Digital Medicine", "Diabetes Care", "Sleep", "BMJ", "Journal of Clinical Investigation",
)

# Canonical print/electronic ISSNs for flagship clinical, biological, and digital-medicine journals
# so OpenAlex fallback enforces ``top_journals_only=True`` natively via ``primary_location.source.issn``.
TOP_JOURNAL_ISSNS: tuple[str, ...] = (
    "0028-0836", "1476-4687",  # Nature
    "1078-8956", "1546-170X",  # Nature Medicine
    "2157-846X",               # Nature Biomedical Engineering
    "2041-1723",               # Nature Communications
    "2662-8465",               # Nature Aging
    "1061-4036", "1546-1718",  # Nature Genetics
    "0036-8075", "1095-9203",  # Science
    "1946-6234", "1946-6242",  # Science Translational Medicine
    "0092-8674", "1097-4172",  # Cell
    "0028-4793", "1533-4406",  # NEJM
    "0140-6736", "1474-547X",  # The Lancet
    "2589-7500",               # The Lancet Digital Health
    "0098-7484", "1538-3598",  # JAMA
    "0009-7322", "1524-4539",  # Circulation
    "0195-668X", "1522-9645",  # European Heart Journal
    "0735-1097", "1558-3597",  # JACC
    "2398-6352",               # npj Digital Medicine
    "0149-5992", "1935-5548",  # Diabetes Care
    "0161-8105", "1550-9109",  # Sleep
    "0959-8138", "1756-1833",  # BMJ
    "0021-9738", "1558-8238",  # Journal of Clinical Investigation
)

_NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_NCBI_IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"


def sanitize(query: str) -> str:
    """A query as it may leave the machine: digit runs of five or more removed (an identifier or a count), a
    count of 1-20 next to a word for people masked, whitespace collapsed, at most 300 characters."""
    text = _SMALL_COUNT.sub(r"[1-20]\2\3", _LONG_DIGITS.sub(" ", str(query)))
    return " ".join(text.split())[:_MAX_QUERY]


class Cache:
    """Responses of the open bibliographic APIs on disk, so a repeated query is not sent again (these APIs
    allow it; Google Search grounding replies are never cached)."""

    def __init__(self, path: Any = None):
        from pathlib import Path

        self.path = Path(path) if path else None
        self._data: dict[str, Any] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                    self._data[entry["url"]] = entry["body"]
                except (ValueError, KeyError, TypeError):
                    continue

    def get(self, url: str) -> Any:
        return self._data.get(url)

    def put(self, url: str, body: Any) -> None:
        self._data[url] = body
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"url": url, "body": body}) + "\n")


def _get_json(url: str, cache: Cache | None = None, opener: Any = None, retries: int = 2,
              timeout: float | None = None) -> Any:
    """A counted GET of a JSON body, from the cache when it holds the URL; retries on 429 and 5xx."""
    cached = cache.get(url) if cache else None
    if cached is not None:
        return cached
    for attempt in range(retries + 1):
        try:
            status, body = get(url, opener=opener, timeout=timeout or TIMEOUT_S)
        except EgressLimit as exc:
            raise Unreachable(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - network errors: the service is unreachable from here
            raise Unreachable(f"{type(exc).__name__}: {str(exc)[:120]}") from exc
        if 200 <= status < 300:
            break
        if status not in _RETRY_STATUS or attempt == retries:
            raise Unreachable(f"HTTP {status}")
        _sleep(2.0 ** attempt)
    try:
        data = json.loads(body.decode("utf-8"))
    except ValueError as exc:
        raise Unreachable("the answer was not JSON") from exc
    if cache:
        cache.put(url, data)
    _sleep(_PAUSE_S)
    return data


def _year(value: Any) -> int | None:
    try:
        return int(str(value)[:4])
    except (TypeError, ValueError):
        return None


def _europe_pmc_paper(r: dict[str, Any], abstract_chars: int | None = None) -> Paper:
    types = (r.get("pubTypeList") or {}).get("pubType") if isinstance(r.get("pubTypeList"), dict) else None
    if isinstance(types, str):
        types = [types]
    if not types and r.get("pubType"):
        types = [t.strip() for t in str(r["pubType"]).split(";") if t.strip()]
    journal = r.get("journalTitle") or ((r.get("journalInfo") or {}).get("journal") or {}).get("title")
    abstract = r.get("abstractText")
    cited = str(r.get("citedByCount", ""))
    pmcid = str(r["pmcid"]).strip() if r.get("pmcid") else None
    clean_abs = re.sub(r"<[^>]+>", "", abstract).strip() if abstract else None
    if clean_abs and abstract_chars is not None:
        clean_abs = clean_abs[:abstract_chars]
    return Paper(source="Europe PMC", title=re.sub(r"<[^>]+>", "", str(r.get("title") or "")).strip(),
                 pmid=str(r["pmid"]) if r.get("pmid") else None, doi=r.get("doi") or None, journal=journal,
                 year=_year(r.get("pubYear")), pub_types=tuple(types or ()),
                 cited_by=int(cited) if cited.isdigit() else None,
                 abstract=clean_abs, pmcid=pmcid)


def europe_pmc(query: str, *, page_size: int = 15, sort: str | None = None, abstracts: bool = False,
               cache: Cache | None = None, opener: Any = None, abstract_chars: int | None = None
               ) -> tuple[int, list[Paper]]:
    """(hit count, papers) for a Europe PMC query in its own syntax (TITLE:, ABSTRACT:, PUB_TYPE:, DOI:);
    abstracts cut at ``abstract_chars`` (None keeps them whole)."""
    params = {"query": query, "format": "json", "pageSize": str(page_size),
              "resultType": "core" if abstracts else "lite"}
    if sort:
        params["sort"] = sort
    data = _get_json(f"{_EUROPE_PMC}?{urllib.parse.urlencode(params)}", cache, opener)
    results = (data.get("resultList") or {}).get("result") or []
    return int(data.get("hitCount") or 0), [_europe_pmc_paper(r, abstract_chars) for r in results]


def _crossref_paper(item: dict[str, Any]) -> Paper:
    parts = ((item.get("published") or item.get("published-print") or item.get("published-online")
              or item.get("issued") or {}).get("date-parts") or [[None]])[0]
    return Paper(source="Crossref", title=" ".join(item.get("title") or []).strip(), doi=item.get("DOI"),
                 journal=" ".join(item.get("container-title") or []) or None, year=_year(parts[0] if parts else None),
                 pub_types=(item["type"],) if item.get("type") else (), cited_by=item.get("is-referenced-by-count"))


def crossref(query: str, *, rows: int = 5, cache: Cache | None = None, opener: Any = None) -> tuple[int, list[Paper]]:
    """(total, papers) for a free-text bibliographic query in Crossref (title, authors, journal, year)."""
    params = {"query.bibliographic": query, "rows": str(rows)}
    data = _get_json(f"{_CROSSREF}?{urllib.parse.urlencode(params)}", cache, opener)
    message = data.get("message") or {}
    return int(message.get("total-results") or 0), [_crossref_paper(i) for i in message.get("items") or []]


def _reconstruct_abstract(inv: Any, max_chars: int | None = None) -> str | None:
    """Reconstruct plain-text abstract from OpenAlex's ``abstract_inverted_index``."""
    if not isinstance(inv, dict) or not inv:
        return None
    pairs: list[tuple[int, str]] = []
    for word, positions in inv.items():
        if isinstance(positions, list):
            for pos in positions:
                if isinstance(pos, int):
                    pairs.append((pos, str(word)))
    if not pairs:
        return None
    pairs.sort(key=lambda x: x[0])
    text = " ".join(w for _, w in pairs).strip()
    return text[:max_chars] if (max_chars is not None and text) else (text or None)


def _openalex_paper(work: dict[str, Any], abstract_chars: int | None = None) -> Paper:
    ids = work.get("ids") or {}
    raw_pmid = str(ids.get("pmid") or "").strip()
    m_pmid = re.search(r"(\d+)$", raw_pmid)
    pmid = m_pmid.group(1) if m_pmid else None
    raw_pmcid = str(ids.get("pmcid") or "").strip()
    m_pmcid = re.search(r"(PMC\d+)", raw_pmcid, flags=re.IGNORECASE)
    pmcid = m_pmcid.group(1).upper() if m_pmcid else None
    raw_doi = str(work.get("doi") or ids.get("doi") or "").strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", raw_doi, flags=re.IGNORECASE) or None
    journal = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
    wtype = str(work.get("type") or "").strip()
    cited = work.get("cited_by_count")
    return Paper(
        source="OpenAlex",
        title=re.sub(r"<[^>]+>", "", str(work.get("title") or work.get("display_name") or "")).strip(),
        pmid=pmid,
        doi=doi,
        journal=journal,
        year=_year(work.get("publication_year")),
        pub_types=(wtype,) if wtype else (),
        cited_by=int(cited) if isinstance(cited, (int, float)) else None,
        abstract=_reconstruct_abstract(work.get("abstract_inverted_index"), abstract_chars),
        pmcid=pmcid,
    )


def openalex(query: str, *, page_size: int = 15, sort: str | None = None, review_only: bool = False,
             abstracts: bool = False, cache: Cache | None = None, opener: Any = None,
             abstract_chars: int | None = None, top_journals_only: bool = False) -> tuple[int, list[Paper]]:
    """(hit count, papers) for a bibliographic search in OpenAlex (fallback when Europe PMC is unreachable)."""
    params: dict[str, str] = {"search": sanitize(query), "per-page": str(page_size)}
    if sort:
        params["sort"] = sort
    filters: list[str] = []
    if review_only:
        filters.append("type:review")
    if top_journals_only:
        filters.append("primary_location.source.issn:" + "|".join(TOP_JOURNAL_ISSNS))
    if sort and "publication_year" in sort:
        filters.append("publication_year:>1900")
    if filters:
        params["filter"] = ",".join(filters)
    data = _get_json(f"{_OPENALEX}?{urllib.parse.urlencode(params)}", cache, opener)
    total = int((data.get("meta") or {}).get("count") or 0)
    results = data.get("results") or []
    return total, [_openalex_paper(w, abstract_chars if abstracts else 0) for w in results]


def _is_transient_http(exc_or_msg: Any) -> bool:
    """True for transient HTTP rate-limit (429) or 5xx errors where the network route itself is alive."""
    msg = str(exc_or_msg or "").strip()
    return msg.startswith("HTTP 429") or msg.startswith("HTTP 5")


def _top_journal_clause() -> str:
    return "(" + " OR ".join(f'JOURNAL:"{j}"' for j in TOP_JOURNALS) + ")"


def pubmed_eutils(query: str, *, page_size: int = 15, sort: str | None = None,
                  abstracts: bool = True, cache: Cache | None = None, opener: Any = None,
                  abstract_chars: int | None = None) -> tuple[int, list[Paper]]:
    """NCBI PubMed E-utilities search + XML abstract fetch fallback when Europe PMC & OpenAlex fail."""
    import xml.etree.ElementTree as ET

    params: dict[str, str] = {
        "db": "pubmed",
        "term": sanitize(query),
        "retmax": str(max(1, min(int(page_size or 15), 50))),
        "retmode": "json",
    }
    if sort == "P_PDATE_D desc":
        params["sort"] = "pub_date"
    es = _get_json(f"{_NCBI_ESEARCH}?{urllib.parse.urlencode(params)}", cache, opener)
    es_res = es.get("esearchresult") or {}
    total = int(es_res.get("count") or 0)
    id_list = [str(i).strip() for i in (es_res.get("idlist") or []) if str(i).strip()]
    if not id_list:
        return total, []
    ef_params = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(id_list), "retmode": "xml"})
    url = f"{_NCBI_EFETCH}?{ef_params}"
    status, body = get(url, opener=opener, timeout=TIMEOUT_S)
    if not (200 <= status < 300 and body):
        raise Unreachable(f"HTTP {status} from PubMed efetch")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise Unreachable("PubMed efetch XML parse error") from exc
    papers: list[Paper] = []
    for art in root.findall(".//PubmedArticle"):
        pmid_el = art.find(".//MedlineCitation/PMID")
        pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else None
        title_el = art.find(".//Article/ArticleTitle")
        title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
        journal_el = art.find(".//Article/Journal/Title")
        journal = journal_el.text.strip() if journal_el is not None and journal_el.text else None
        year_el = art.find(".//Article/Journal/JournalIssue/PubDate/Year")
        year = _year(year_el.text) if year_el is not None and year_el.text else None
        doi = None
        pmcid = None
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            kind = str(aid.attrib.get("IdType") or "").lower()
            if kind == "doi" and aid.text:
                doi = aid.text.strip()
            elif kind == "pmc" and aid.text:
                pmcid = aid.text.strip().upper()
        abs_text = None
        if abstracts:
            parts = []
            for ab in art.findall(".//Article/Abstract/AbstractText"):
                lbl = str(ab.attrib.get("Label") or "").strip()
                txt = " ".join("".join(ab.itertext()).split())
                if txt:
                    parts.append(f"{lbl}: {txt}" if lbl else txt)
            joined = " ".join(parts).strip()
            if joined:
                abs_text = joined[:abstract_chars] if abstract_chars is not None else joined
        ptypes = tuple(
            pt.text.strip() for pt in art.findall(".//Article/PublicationTypeList/PublicationType") if pt.text
        )
        papers.append(Paper(
            source="PubMed",
            title=title,
            pmid=pmid,
            doi=doi,
            journal=journal,
            year=year,
            pub_types=ptypes,
            cited_by=None,
            abstract=abs_text,
            pmcid=pmcid,
        ))
    return total, papers


def search(query: str, *, page_size: int = 15, sort: str | None = None, abstracts: bool = True,
           cache: Cache | None = None, opener: Any = None, abstract_chars: int | None = None,
           top_journals_only: bool = False) -> tuple[int, list[Paper]]:
    """Search Europe PMC first, falling back seamlessly to OpenAlex -> PubMed E-utilities -> Crossref.
    Abstracts are kept unabridged by default (``abstract_chars=None``). Set ``top_journals_only=True``
    to focus on flagship clinical, biological, and digital-medicine journals."""
    global _EUROPE_PMC_UNREACHABLE
    epmc_query = f"({query}) AND {_top_journal_clause()}" if top_journals_only else query
    if opener is not None or not _EUROPE_PMC_UNREACHABLE:
        try:
            return europe_pmc(epmc_query, page_size=page_size, sort=sort, abstracts=abstracts,
                              cache=cache, opener=opener, abstract_chars=abstract_chars)
        except Unreachable as exc:
            if opener is None and not _is_transient_http(exc):
                _EUROPE_PMC_UNREACHABLE = True
    oa_sort = ("cited_by_count:desc" if sort == "CITED desc"
               else ("publication_year:desc" if sort == "P_PDATE_D desc"
                     else ("publication_year:asc" if sort == "P_PDATE_D asc" else None)))
    try:
        hits, papers = openalex(query, page_size=page_size, sort=oa_sort, abstracts=abstracts,
                                cache=cache, opener=opener, abstract_chars=abstract_chars,
                                top_journals_only=top_journals_only)
        if top_journals_only and not papers:
            hits, papers = openalex(query, page_size=page_size, sort=oa_sort, abstracts=abstracts,
                                    cache=cache, opener=opener, abstract_chars=abstract_chars,
                                    top_journals_only=False)
        return hits, papers
    except Unreachable:
        pass
    try:
        return pubmed_eutils(query, page_size=page_size, sort=sort, abstracts=abstracts,
                             cache=cache, opener=opener, abstract_chars=abstract_chars)
    except Unreachable:
        return crossref(sanitize(query), rows=min(page_size, 15), cache=cache, opener=opener)


def _extract_jats_sections(xml_bytes: bytes, *, max_chars: int = 5500) -> dict[str, str]:
    """Parse Europe PMC JATS full-text XML into high-value Results, Discussion/Limitations, and Methods excerpts."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return {}

    def _clean(elem: Any) -> str:
        txt = " ".join(" ".join(elem.itertext()).split())
        return txt.strip()

    buckets: dict[str, list[str]] = {
        "results": [],
        "discussion_limitations": [],
        "methods": [],
        "introduction": [],
    }
    for sec in root.iter("sec"):
        title_el = sec.find("title")
        heading = (_clean(title_el) if title_el is not None else "").lower()
        sec_type = str(sec.attrib.get("sec-type") or "").lower()
        tag = f"{sec_type} {heading}"
        # Collect direct paragraph text (avoid double-counting deeply nested subsections)
        paras = [_clean(p) for p in sec.findall("p") if _clean(p)]
        if not paras:
            continue
        body = " ".join(paras)
        if any(k in tag for k in ("limitation", "discussion", "conclusion", "interpretation")):
            buckets["discussion_limitations"].append(f"[{heading or 'discussion'}] {body}")
        elif any(k in tag for k in ("result", "finding")):
            buckets["results"].append(f"[{heading or 'results'}] {body}")
        elif any(k in tag for k in ("method", "cohort", "participant", "statistical", "study design")):
            buckets["methods"].append(f"[{heading or 'methods'}] {body}")
        elif any(k in tag for k in ("intro", "background")):
            buckets["introduction"].append(f"[{heading or 'intro'}] {body}")

    # Budget characters prioritizing Results & Discussion/Limitations (where paradoxes and blind spots live)
    budgets = {
        "results": int(max_chars * 0.40),
        "discussion_limitations": int(max_chars * 0.35),
        "methods": int(max_chars * 0.17),
        "introduction": int(max_chars * 0.08),
    }
    out: dict[str, str] = {}
    for name, cap in budgets.items():
        joined = "\n".join(buckets[name]).strip()
        if joined:
            out[name] = joined[:cap]
    return out


def _openalex_lookup_work(kind_u: str, val: str, *, cache: Cache | None = None,
                          opener: Any = None) -> Paper | None:
    """Resolve a single paper by PMID, DOI, or PMCID via OpenAlex when Europe PMC is unreachable."""
    if kind_u == "PMID":
        url = f"{_OPENALEX}/pmid:{urllib.parse.quote(val, safe='')}"
    elif kind_u == "DOI":
        url = f"{_OPENALEX}/https://doi.org/{urllib.parse.quote(val, safe='/')}"
    elif kind_u == "PMCID":
        url = f"{_OPENALEX}/pmcid:{urllib.parse.quote(val, safe='')}"
    else:
        return None
    try:
        data = _get_json(url, cache, opener)
        if isinstance(data, dict) and (data.get("id") or data.get("title")):
            return _openalex_paper(data, abstract_chars=None)
    except Unreachable:
        pass
    return None


def _resolve_pmcid_ncbi(kind_u: str, val: str, *, cache: Cache | None = None,
                        opener: Any = None) -> str | None:
    """Resolve a PMID or DOI to a PMCID via NCBI's PMC ID Converter API."""
    if kind_u == "PMCID":
        return val.upper()
    if kind_u not in {"PMID", "DOI"}:
        return None
    params = urllib.parse.urlencode({"ids": val, "format": "json"})
    try:
        data = _get_json(f"{_NCBI_IDCONV}?{params}", cache, opener)
        recs = data.get("records") or []
        if recs and isinstance(recs[0], dict) and recs[0].get("pmcid"):
            return str(recs[0]["pmcid"]).strip().upper()
    except Exception:  # noqa: BLE001
        pass
    return None


def _extract_bioc_sections(bioc_bytes: bytes, *, max_chars: int = 24000) -> dict[str, str]:
    """Parse NCBI PMC BioC JSON into structured Results, Discussion/Limitations, Methods, and Intro."""
    try:
        payload = json.loads(bioc_bytes.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    buckets: dict[str, list[str]] = {
        "results": [], "discussion_limitations": [], "methods": [], "introduction": [],
    }
    docs = []
    if isinstance(payload, list):
        for col in payload:
            if isinstance(col, dict):
                docs.extend(col.get("documents") or [])
    elif isinstance(payload, dict):
        docs.extend(payload.get("documents") or [])
    for doc in docs:
        for p in (doc.get("passages") or []):
            inf = p.get("infons") or {}
            stype = str(inf.get("section_type") or inf.get("type") or "").lower()
            text = str(p.get("text") or "").strip()
            if not text or len(text) < 20:
                continue
            if any(k in stype for k in ("discuss", "limit", "conclu")):
                buckets["discussion_limitations"].append(text)
            elif "result" in stype:
                buckets["results"].append(text)
            elif "method" in stype:
                buckets["methods"].append(text)
            elif "intro" in stype:
                buckets["introduction"].append(text)
    budgets = {
        "results": int(max_chars * 0.40),
        "discussion_limitations": int(max_chars * 0.35),
        "methods": int(max_chars * 0.17),
        "introduction": int(max_chars * 0.08),
    }
    out: dict[str, str] = {}
    for name, cap in budgets.items():
        joined = "\n".join(buckets[name]).strip()
        if joined:
            out[name] = joined[:cap]
    return out


def fetch_fulltext_sections(key: str, *, cache: Cache | None = None, opener: Any = None,
                            max_chars: int = 24000) -> dict[str, Any]:
    """Retrieve unabridged abstract and (when Open Access on Europe PMC or NCBI PMC) structured Results,
    Discussion/Limitations, and Methods sections for a paper identified by ``PMID:<id>``, ``DOI:<doi>``,
    or ``PMCID:<id>``."""
    global _EUROPE_PMC_UNREACHABLE
    raw = str(key or "").strip()
    if not raw:
        return {"error": "empty paper key"}
    kind, sep, value = raw.partition(":")
    kind_u = kind.strip().upper()
    val = value.strip() if sep else raw
    if kind_u not in {"PMID", "DOI", "PMCID"}:
        return {"error": f"unsupported paper key format {raw!r}; use PMID:..., DOI:..., or PMCID:..."}
    cache_key = f"fulltext_sections::{kind_u}:{val}"
    if cache is not None:
        cached = cache.get(cache_key)
        if isinstance(cached, dict):
            return cached

    paper: Paper | None = None
    pmcid: str | None = val.upper() if kind_u == "PMCID" else None
    epmc_ok = (opener is not None) or (not _EUROPE_PMC_UNREACHABLE)
    if epmc_ok:
        epmc_q = (f"EXT_ID:{val} AND SRC:MED" if kind_u == "PMID"
                  else (f'DOI:"{val}"' if kind_u == "DOI" else f"PMCID:{val}"))
        try:
            _, papers = europe_pmc(epmc_q, page_size=1, abstracts=True,
                                   abstract_chars=None, cache=cache, opener=opener)
            paper = papers[0] if papers else None
        except Unreachable as exc:
            if opener is None and not _is_transient_http(exc):
                _EUROPE_PMC_UNREACHABLE = True
            epmc_ok = False
    if paper is None:
        paper = _openalex_lookup_work(kind_u, val, cache=cache, opener=opener)
    if paper and paper.pmcid:
        pmcid = paper.pmcid
    if not pmcid and kind_u in {"PMID", "DOI"}:
        pmcid = _resolve_pmcid_ncbi(kind_u, val, cache=cache, opener=opener)

    result: dict[str, Any] = {
        "key": (paper.key if paper else raw),
        "title": paper.title if paper else None,
        "journal": paper.journal if paper else None,
        "year": paper.year if paper else None,
        "cited_by": paper.cited_by if paper else None,
        "pmcid": pmcid,
        "open_access_fulltext": False,
        "abstract": paper.abstract if paper else None,
        "sections": {},
    }
    if pmcid:
        xml_urls: list[str] = []
        if epmc_ok:
            xml_urls.append(
                f"https://www.ebi.ac.uk/europepmc/webservices/rest/{urllib.parse.quote(pmcid, safe='')}/fullTextXML"
            )
        xml_urls.append(
            f"{_NCBI_EFETCH}?{urllib.parse.urlencode({'db': 'pmc', 'id': pmcid, 'retmode': 'xml'})}"
        )
        last_err = ""
        for url in xml_urls:
            try:
                status, body = get(url, opener=opener, timeout=TIMEOUT_S)
                if 200 <= status < 300 and body and b"<article" in body[:4000]:
                    sections = _extract_jats_sections(body, max_chars=max_chars)
                    if sections:
                        result["open_access_fulltext"] = True
                        result["sections"] = sections
                        result["fulltext_source"] = "europe_pmc" if "ebi.ac.uk" in url else "ncbi_pmc"
                        break
            except Exception as exc:  # noqa: BLE001 - graceful fallback across XML hosts / abstract
                last_err = f"{type(exc).__name__}"
        if not result["open_access_fulltext"]:
            bioc_url = f"{_NCBI_BIOC}/{urllib.parse.quote(pmcid, safe='')}/unicode"
            try:
                status, body = get(bioc_url, opener=opener, timeout=TIMEOUT_S)
                if 200 <= status < 300 and body:
                    sections = _extract_bioc_sections(body, max_chars=max_chars)
                    if sections:
                        result["open_access_fulltext"] = True
                        result["sections"] = sections
                        result["fulltext_source"] = "ncbi_bioc"
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}"
        if not result["open_access_fulltext"] and last_err:
            result["fulltext_note"] = f"Open-access XML/BioC unavailable ({last_err}); using full abstract."
    if not result["open_access_fulltext"] and "fulltext_note" not in result:
        result["fulltext_note"] = (
            "Paywalled or non-PMC article; full unabridged abstract returned instead of XML full text."
        )
    if cache is not None:
        cache.put(cache_key, result)
    return result


def lookup(key: str, *, cache: Cache | None = None, opener: Any = None) -> Paper | None:
    """The paper behind ``PMID:<id>`` (Europe PMC, OpenAlex fallback) or ``DOI:<doi>`` (Crossref), or None
    when it is not registered. Raises Unreachable when the service does not answer."""
    global _EUROPE_PMC_UNREACHABLE
    kind, _, value = key.partition(":")
    if kind == "PMID":
        if opener is not None or not _EUROPE_PMC_UNREACHABLE:
            try:
                _total, papers = europe_pmc(f"EXT_ID:{value} AND SRC:MED", page_size=1, cache=cache, opener=opener)
                return papers[0] if papers else None
            except Unreachable:
                if opener is None:
                    _EUROPE_PMC_UNREACHABLE = True
        try:
            work = _get_json(f"{_OPENALEX}/pmid:{urllib.parse.quote(value.strip(), safe='')}", cache, opener, retries=1)
        except Unreachable as exc:
            if str(exc) == "HTTP 404":
                return None
            raise
        return _openalex_paper(work) if isinstance(work, dict) and work.get("id") else None
    try:
        data = _get_json(f"{_CROSSREF}/{urllib.parse.quote(value.strip(), safe='/')}", cache, opener, retries=1)
    except Unreachable as exc:
        if str(exc) == "HTTP 404":
            return None
        raise
    return _crossref_paper(data.get("message") or {})


def _any_of(terms: list[str]) -> str:
    quoted = [t.replace('"', "").strip() for t in terms if t and t.strip()]
    return "(" + " OR ".join(f'TITLE:"{t}" OR ABSTRACT:"{t}"' for t in quoted) + ")"


def evidence(construct: str, synonyms: list[str], outcome_terms: list[str], *, cache: Cache | None = None,
             opener: Any = None) -> dict[str, Any]:
    """How much has been published on a construct and an outcome together, counted in Europe PMC: papers
    naming both in the title or abstract, how many are reviews or meta-analyses, the earliest year, and the
    most cited. Novelty is classed from these counts alone: ``established`` (at least ESTABLISHED_REVIEWS
    reviews or ESTABLISHED_PAPERS papers), ``emerging`` (fewer), ``unexplored`` (none); ``not assessed``
    when the service does not answer, never a guess. Only the terms leave the machine."""
    global _EUROPE_PMC_UNREACHABLE
    terms = list(dict.fromkeys(sanitize(t) for t in [construct, *synonyms] if t))
    outcome = list(dict.fromkeys(sanitize(t) for t in outcome_terms if t))
    query = f"{_any_of(terms)} AND {_any_of(outcome)}"
    out: dict[str, Any] = {"construct": construct, "terms": terms, "outcome_terms": outcome, "query": query}
    used_openalex = False
    try:
        if opener is None and _EUROPE_PMC_UNREACHABLE:
            raise Unreachable("Europe PMC unreachable earlier in this run")
        total, top = europe_pmc(query, page_size=3, sort="CITED desc", cache=cache, opener=opener)
        reviews = 0
        first: list[Paper] = []
        if total:
            reviews, _ = europe_pmc(f"{query} AND ({' OR '.join('PUB_TYPE:' + t for t in _REVIEW_TYPES)})",
                                    page_size=1, cache=cache, opener=opener)
            _, first = europe_pmc(query, page_size=1, sort="P_PDATE_D asc", cache=cache, opener=opener)
    except Unreachable as exc:
        if opener is None and not _is_transient_http(exc):
            _EUROPE_PMC_UNREACHABLE = True
        plain_query = sanitize(" ".join([terms[0] if terms else construct, outcome[0] if outcome else ""]))
        try:
            total, top = openalex(plain_query, page_size=3, sort="cited_by_count:desc", cache=cache, opener=opener)
            reviews, first = 0, []
            if total:
                reviews, _ = openalex(plain_query, page_size=1, review_only=True, cache=cache, opener=opener)
                _, first = openalex(plain_query, page_size=1, sort="publication_year:asc", cache=cache, opener=opener)
            used_openalex = True
            out["query"] = plain_query
            out["source"] = "OpenAlex"
        except Unreachable as oa_exc:
            if _is_transient_http(exc) or _is_transient_http(oa_exc):
                try:
                    total, top = crossref(plain_query, rows=3, cache=cache, opener=opener)
                    reviews = sum(1 for p in top if any("review" in str(pt).lower() for pt in p.pub_types))
                    years = [p.year for p in top if p.year is not None]
                    novelty = ("established" if reviews >= ESTABLISHED_REVIEWS or total >= ESTABLISHED_PAPERS * 3
                               else "emerging" if total else "unexplored")
                    return {**out, "query": plain_query, "source": "Crossref", "papers": total, "reviews": reviews,
                            "earliest_year": min(years) if years else None,
                            "top_cited": [p.as_dict() for p in top if p.key], "novelty": novelty}
                except Unreachable:
                    pass
            return {**out, "novelty": NOT_ASSESSED, "error": str(oa_exc or exc)}
    novelty = ("established" if reviews >= ESTABLISHED_REVIEWS or total >= ESTABLISHED_PAPERS
               else "emerging" if total else "unexplored")
    return {**out, "papers": total, "reviews": reviews, "earliest_year": first[0].year if first else None,
            "top_cited": [p.as_dict() for p in top if p.key], "novelty": novelty,
            **({"source": "OpenAlex"} if used_openalex else {})}


# A sentence that states an effect with its interval: a ratio or coefficient named, and a 95% interval or a
# range of two decimals.
_EFFECT_WORDS = re.compile(r"\b(?:a?HRs?|hazard ratios?|a?ORs?|odds ratios?|RRs?|relative risks?|risk ratios?|IRRs?|"
                           r"beta|coefficients?|correlation)\b|\u03b2", re.IGNORECASE)
_INTERVAL = re.compile(r"95\s*%\s*(?:CI|confidence interval)|\d\.\d+\s*(?:-|\u2013|to)\s*\d\.\d+", re.IGNORECASE)


def effect_statements(abstract: str, terms: list[str], limit: int = 2,
                      groups: list[list[str]] | None = None) -> list[str]:
    """Sentences of ``abstract`` that state an effect with its interval and name one of ``terms``, quoted as
    written (at most ``limit``). With ``groups`` (e.g. the exposure's terms and the outcome's), a sentence must
    name a term of at least one group, and those naming more groups come first. A sentence naming none is
    never quoted: an abstract's other effects (a drug trial, another risk factor) are not this pair's."""
    sentences = [x.strip() for x in re.split(r"(?<=[.;])\s+(?=[A-Z(])", abstract or "") if x.strip()]
    found = [x for x in sentences if len(x) <= 500 and _EFFECT_WORDS.search(x) and _INTERVAL.search(x)]
    groups = [g for g in (groups or [terms]) if any(g)]
    named = lambda x, g: any(t and t.lower() in x.lower() for t in g)  # noqa: E731
    scored = [(sum(named(x, g) for g in groups), i, x) for i, x in enumerate(found)]
    return list(dict.fromkeys(x for k, _, x in sorted(scored, key=lambda r: (-r[0], r[1])) if k))[:limit]


def published_effects(query: str, terms: list[str], *, papers: int = 3, cache: Cache | None = None,
                      opener: Any = None, groups: list[list[str]] | None = None) -> list[dict[str, Any]]:
    """What the most cited papers matching ``query`` state as effects, quoted from their abstracts (sentences
    naming ``terms``, or the ``groups`` as in ``effect_statements``): each with the paper's key, title,
    journal and year. Only the query leaves the machine."""
    _, top = search(query, page_size=papers, sort="CITED desc", abstracts=True, cache=cache, opener=opener,
                    abstract_chars=None)
    return [{"key": p.key, "title": p.title, "journal": p.journal, "year": p.year, "statement": sentence}
            for p in top if p.key for sentence in effect_statements(p.abstract or "", terms, groups=groups)]


def tokens(text: str) -> list[str]:
    """The citation tokens in ``text`` (``PMID:...`` and ``DOI:...``), in order, without repeats."""
    return list(dict.fromkeys(m.group(1).rstrip(".,;") for m in TOKEN.finditer(str(text or ""))))


def references_markdown(keys: list[str], store: dict[str, dict[str, Any]]) -> str:
    """A numbered reference list for ``keys`` from the run's literature store (unknown keys are skipped)."""
    lines = []
    for key in keys:
        paper = store.get(key)
        if not paper:
            continue
        where = ", ".join(str(x) for x in (paper.get("journal"), paper.get("year")) if x)
        link = f"https://doi.org/{paper['doi']}" if paper.get("doi") else f"https://europepmc.org/article/MED/{paper['pmid']}"
        lines.append(f"{len(lines) + 1}. {paper.get('title') or key}. {where}. [{key}]({link})")
    return "\n".join(lines)


def load_terms(path: Any) -> dict[str, Any]:
    """The construct-synonym catalog (``constructs``: name -> synonyms, column patterns, phenotype names by
    source kind; ``outcomes``: name -> search terms)."""
    from pathlib import Path

    return json.loads(Path(path).read_text(encoding="utf-8"))


def constructs_of(columns: list[str], terms: dict[str, Any], kinds: dict[str, str] | None = None) -> dict[str, str]:
    """Each column -> the first construct of the catalog that names it: an intraday phenotype
    ``<prefix>_<name>`` by its source kind and name (``kinds``: prefix -> kind), any column by a shell-style
    pattern of names. Columns no construct names are left out."""
    import fnmatch

    out: dict[str, str] = {}
    for column in columns:
        phenotype = next(((kinds[p], column[len(p) + 1:]) for p in sorted(kinds or {}, key=len, reverse=True)
                          if column.startswith(p + "_")), None)
        for construct, entry in (terms.get("constructs") or {}).items():
            by_kind = (entry.get("phenotypes") or {}).get(phenotype[0], []) if phenotype else []
            if (phenotype and phenotype[1] in by_kind) or any(
                    fnmatch.fnmatchcase(column, pattern) for pattern in entry.get("columns") or []):
                out[column] = construct
                break
    return out


def evidence_matrix(constructs: list[str], outcome_terms: list[str], terms: dict[str, Any], *,
                    cache: Cache | None = None, opener: Any = None) -> dict[str, dict[str, Any]]:
    """``evidence`` for each construct with the outcome. When the first construct cannot be assessed (the
    service is unreachable) the others are not tried: each is ``not assessed`` with the same reason."""
    out: dict[str, dict[str, Any]] = {}
    for construct in constructs:
        entry = (terms.get("constructs") or {}).get(construct) or {}
        result = evidence(construct, entry.get("synonyms") or [], outcome_terms, cache=cache, opener=opener)
        out[construct] = result
        if result["novelty"] == NOT_ASSESSED and len(out) == 1 and not _is_transient_http(result.get("error")):
            for rest in constructs[1:]:
                out[rest] = {"construct": rest, "novelty": NOT_ASSESSED, "error": result.get("error")}
            break
    return out


def evidence_digest(matrix: dict[str, dict[str, Any]], columns_of: dict[str, list[str]], limit: int = 2) -> str:
    """The evidence matrix as text for the agents: per construct its columns, novelty class, counts and the
    most cited papers with their citation keys."""
    lines = []
    for construct, e in matrix.items():
        cols = ", ".join(columns_of.get(construct, [])[:6]) or "no column"
        if e.get("novelty") == NOT_ASSESSED:
            lines.append(f"- {construct} ({cols}): not assessed ({e.get('error') or 'no answer'})")
            continue
        top = "; ".join(f"[{p['key']}] {str(p.get('title') or '')[:100]} ({p.get('journal')}, {p.get('year')}; "
                        f"cited {p.get('cited_by')})" for p in (e.get("top_cited") or [])[:limit])
        lines.append(f"- {construct} ({cols}): {e['novelty']}: {e.get('papers')} papers with the outcome, "
                     f"{e.get('reviews')} reviews or meta-analyses, earliest {e.get('earliest_year')}"
                     + (f". Most cited: {top}" if top else ""))
    return "\n".join(lines)


# --- checking a bibliography written from abstracts --------------------------------------------------------

_DOI_IN_TEXT = re.compile(r"\b(10\.\d{4,9}/[^\s)\]|>\"'<]+)", re.IGNORECASE)


def references_in(text: str) -> list[dict[str, str]]:
    """Every distinct DOI in a Markdown text, with the line it appears on (what the citation says)."""
    found: dict[str, str] = {}
    for line in str(text).splitlines():
        for match in _DOI_IN_TEXT.finditer(line):
            found.setdefault(match.group(1).rstrip(".,;:").lower(), line.strip())
    return [{"doi": doi, "context": context} for doi, context in found.items()]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", re.sub(r"<[^>]+>", " ", str(text or "")).lower()))


def verify_references(items: list[dict[str, str]], *, cache: Cache | None = None,
                      opener: Any = None) -> list[dict[str, Any]]:
    """Look each DOI up in Crossref: whether it is registered, its title, journal and year, and how much of
    that title the citation's own line contains (a low share means the DOI may belong to another paper).
    After the first unanswered lookup the rest are reported as not checked."""
    rows: list[dict[str, Any]] = []
    reachable = True
    for item in items:
        row: dict[str, Any] = {"doi": item["doi"], "cited_as": item["context"][:160]}
        if not reachable:
            rows.append({**row, "status": "not checked"})
            continue
        try:
            paper = lookup(f"DOI:{item['doi']}", cache=cache, opener=opener)
        except Unreachable as exc:
            reachable = False
            rows.append({**row, "status": "not checked", "note": str(exc)})
            continue
        if paper is None:
            rows.append({**row, "status": "not found"})
            continue
        title = _words(paper.title)
        share = round(len(title & _words(item["context"])) / len(title), 2) if title else None
        rows.append({**row, "status": "found", "title": paper.title, "journal": paper.journal, "year": paper.year,
                     "title_in_citation": share})
    return rows
