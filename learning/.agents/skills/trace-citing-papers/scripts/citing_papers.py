#!/usr/bin/env python3
"""Collect forward citations from OpenAlex; optionally enrich arXiv metadata."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

OPENALEX = "https://api.openalex.org"
ARXIV = "https://export.arxiv.org/api/query"
FIELDS = (
    "id,doi,title,publication_date,publication_year,type,authorships,"
    "abstract_inverted_index,primary_location,locations,referenced_works,"
    "cited_by_count,ids"
)
ARXIV_PATTERN = r"(?:\d{4}\.\d{4,5}|[a-z][a-z.-]+/\d{7})(?:v\d+)?"
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
CSV_COLUMNS = (
    "openalex_id", "openalex_url", "paper_url", "paper_url_source",
    "arxiv_url", "arxiv_urls", "title", "doi", "authors", "authors_source",
    "abstract", "abstract_source", "reported_venues", "preprint_sources",
    "repository_sources", "arxiv_journal_reference",
    "publication_date", "first_arxiv_submission", "last_arxiv_update",
    "arxiv_ids", "links", "cites_seed_ids", "quality_notes",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def chunks(values, size=100):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def work_id(value):
    match = re.fullmatch(r"(?:https?://(?:api\.)?openalex\.org/(?:works/)?)?(W\d+)",
                         str(value or ""), flags=re.I)
    return match.group(1).upper() if match else None


def arxiv_id(value):
    text = str(value or "").strip()
    if text.lower().startswith(("arxiv:", "10.48550/arxiv.")):
        text = re.sub(r"^(?:arxiv:|10\.48550/arxiv\.)", "", text, flags=re.I)
    elif re.match(r"https?://(?:export\.)?arxiv\.org/", text, re.I):
        text = re.sub(r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/", "",
                      text, flags=re.I).split("?")[0].split("#")[0]
        text = re.sub(r"\.pdf$", "", text, flags=re.I)
    else:
        return None
    if re.fullmatch(ARXIV_PATTERN, text, re.I):
        return re.sub(r"v\d+$", "", text, flags=re.I).lower()
    return None


def classify(value):
    text = value.strip()
    wid = work_id(text)
    if wid:
        return "openalex", wid
    bare = re.fullmatch(ARXIV_PATTERN, text, re.I)
    aid = arxiv_id("arxiv:" + text) if bare else arxiv_id(text)
    if aid:
        return "arxiv", aid
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "",
                 text, flags=re.I)
    if re.fullmatch(r"10\.\d{4,9}/\S+", doi, re.I):
        aid = arxiv_id(doi)
        return ("arxiv", aid) if aid else ("doi", doi.lower())
    return "title", re.sub(r"^title:\s*", "", text, flags=re.I)


def title_key(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value or "").casefold()
                   if c.isalnum())


class APIError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class Client:
    """Cache only successful GETs; cache identity excludes authentication."""

    def __init__(self, root, resume=False, opener=None, sleeper=time.sleep):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.resume = resume
        self.key = os.environ.get("OPENALEX_API_KEY", "").strip()
        self.opener = opener or urllib.request.urlopen
        self.sleep = sleeper
        self.last_request = {}
        self.receipts = {}

    def redact(self, text):
        return text.replace(self.key, "[REDACTED]") if self.key else text

    def get_text(self, url):
        cache = self.root / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        if self.resume and cache.exists():
            stored = json.loads(cache.read_text(encoding="utf-8"))
            if stored.get("source_url") != url:
                raise APIError("Cache request identity mismatch")
            self.receipts[url] = stored["retrieved_at"]
            return stored["body"]
        host = urllib.parse.urlsplit(url).hostname
        interval = 3.0 if host == "export.arxiv.org" else 0.2
        headers = {"User-Agent": "TraceCitingPapers/1.0"}
        if host == "api.openalex.org" and self.key:
            headers["Authorization"] = "Bearer " + self.key
        for attempt in range(5):
            elapsed = time.monotonic() - self.last_request.get(host, 0)
            if elapsed < interval:
                self.sleep(interval - elapsed)
            self.last_request[host] = time.monotonic()
            try:
                request = urllib.request.Request(url, headers=headers)
                with self.opener(request, timeout=45) as response:
                    body = self.redact(response.read().decode("utf-8"))
                stamp = now()
                write_json(cache, {"source_url": url, "retrieved_at": stamp,
                                   "body": body})
                self.receipts[url] = stamp
                return body
            except urllib.error.HTTPError as exc:
                body = self.redact(exc.read().decode("utf-8", errors="replace"))
                message = f"HTTP {exc.code} for {url}: {body[:1200]}"
                retry = exc.code == 429 or 500 <= exc.code < 600
                if "daily_budget" in body:
                    retry = False
                delay = 2 ** attempt
                after = exc.headers.get("Retry-After")
                if after:
                    try:
                        delay = max(delay, float(after))
                    except ValueError:
                        try:
                            target = parsedate_to_datetime(after)
                            delay = max(delay, (target - datetime.now(timezone.utc)).total_seconds())
                        except (ValueError, TypeError):
                            pass
                if not retry or attempt == 4 or delay > 60:
                    raise APIError(message, exc.code) from None
                self.sleep(delay)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt == 4:
                    raise APIError(f"Request failed for {url}: {self.redact(str(exc))}") from None
                self.sleep(2 ** attempt)
        raise APIError("Retry limit reached")

    def json(self, path="/works", **params):
        url = OPENALEX + path
        if params:
            url += "?" + urllib.parse.urlencode(sorted(params.items()))
        try:
            return json.loads(self.get_text(url))
        except json.JSONDecodeError as exc:
            raise APIError(f"Invalid JSON for {url}: {exc}") from None


def fetch_pages(client, expression, per_page=100):
    """Return partial rows alongside an explicit completeness result."""
    cursor, seen_cursors, rows, seen_ids = "*", set(), [], set()
    counts, duplicates, pages, error = [], [], 0, None
    exhausted = False
    while True:
        if cursor in seen_cursors:
            error = "Repeated cursor"
            break
        seen_cursors.add(cursor)
        try:
            response = client.json(filter=expression, corpus="all", select=FIELDS,
                                   per_page=per_page, cursor=cursor)
            result = response.get("results")
            meta = response.get("meta")
            if not isinstance(result, list) or not isinstance(meta, dict):
                raise APIError("Response has no valid results/meta")
            count = meta.get("count")
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise APIError("Response has no valid result count")
            counts.append(count)
            pages += 1
            for work in result:
                wid = work_id(work.get("id"))
                if not wid:
                    raise APIError("Result has no valid OpenAlex work ID")
                if wid in seen_ids:
                    duplicates.append(wid)
                else:
                    seen_ids.add(wid)
                    rows.append(work)
            if duplicates:
                raise APIError("Citation pages overlap; stop rather than follow duplicate pages")
            next_cursor = meta.get("next_cursor")
            if next_cursor is not None and next_cursor in seen_cursors:
                raise APIError("Repeated cursor")
            # Once every advertised ID is received, no empty request is needed.
            if next_cursor is None or not result or len(seen_ids) == count:
                exhausted = True
                break
            if not isinstance(next_cursor, str) or not next_cursor:
                raise APIError("Invalid next_cursor")
            cursor = next_cursor
        except (APIError, AttributeError, TypeError) as exc:
            error = str(exc)
            break
    if exhausted and (len(set(counts)) != 1 or len(rows) != counts[0] or duplicates):
        error = "Downloaded IDs do not reconcile with stable meta.count, or pages overlap"
    return rows, {
        "filter": expression, "pages": pages, "api_counts": counts,
        "downloaded_unique_ids": len(rows), "duplicate_page_ids": duplicates,
        "complete": exhausted and error is None, "error": error,
    }


def arxiv_metadata(client, identifiers):
    records, errors = {}, []
    for batch in chunks(sorted(set(identifiers)), 50):
        url = ARXIV + "?" + urllib.parse.urlencode({
            "id_list": ",".join(batch), "max_results": len(batch)})
        try:
            root = ET.fromstring(client.get_text(url))
            for entry in root.findall("a:entry", ATOM):
                record_url = entry.findtext("a:id", "", ATOM)
                aid = arxiv_id(record_url)
                if not aid or aid not in batch:
                    continue
                text = lambda tag: " ".join(entry.findtext(tag, "", ATOM).split())
                records[aid] = {
                    "id": aid, "title": text("a:title"),
                    "abstract": text("a:summary"),
                    "authors": [a.findtext("a:name", "", ATOM)
                                for a in entry.findall("a:author", ATOM)],
                    "first_submitted": text("a:published"),
                    "last_updated": text("a:updated"),
                    "journal_reference": text("x:journal_ref"),
                    "doi": text("x:doi"), "record_url": record_url,
                    "source_url": url,
                }
            missing = [aid for aid in batch if aid not in records]
            if missing:
                errors.append({"arxiv_ids": missing, "error": "No matching arXiv entries returned"})
        except (APIError, ET.ParseError) as exc:
            errors.append({"arxiv_ids": batch, "error": str(exc)})
    return records, errors


def filter_value(value):
    # DOI commas/spaces otherwise change OpenAlex filter meaning.
    if any(c in value for c in ('"', "|")):
        raise APIError("Identifier contains unsupported filter characters")
    return '"' + value + '"' if any(c in value for c in (",", " ", "+")) else value


def candidates(work):
    return {"id": work.get("id"), "title": work.get("title"),
            "doi": work.get("doi"), "publication_date": work.get("publication_date"),
            "authors": [(a.get("author") or {}).get("display_name")
                        for a in work.get("authorships") or []]}


def resolve_seeds(client, inputs, use_arxiv=True):
    seeds = [{"input": value, "kind": classify(value)[0], "value": classify(value)[1],
              "work": None, "aliases": [], "error": None} for value in inputs]
    metadata, metadata_errors = arxiv_metadata(
        client, [s["value"] for s in seeds if s["kind"] == "arxiv"]
    ) if use_arxiv else ({}, [])
    for kind in ("openalex", "doi", "arxiv"):
        group = [s for s in seeds if s["kind"] == kind]
        for batch in chunks(group):
            values = [s["value"] if kind == "openalex" else
                      "https://doi.org/" + (s["value"] if kind == "doi" else
                                           "10.48550/arxiv." + s["value"]) for s in batch]
            field = "openalex_id" if kind == "openalex" else "doi"
            try:
                rows, report = fetch_pages(
                    client, field + ":" + "|".join(filter_value(v) for v in values))
                by_id = {work_id(w.get("id")): w for w in rows}
                by_doi = {str(w.get("doi") or "").lower(): w for w in rows}
            except APIError:
                by_id, by_doi = {}, {}
            for seed, value in zip(batch, values):
                work = by_id.get(value) if kind == "openalex" else by_doi.get(value.lower())
                if work is None:
                    try:
                        work = client.json("/works/" + urllib.parse.quote(value, safe=""),
                                           select=FIELDS)
                        if not work_id(work.get("id")):
                            raise APIError("Singleton response has no work ID")
                    except (APIError, AttributeError) as exc:
                        seed["error"] = str(exc)
                        continue
                seed["work"] = work
                seed["aliases"] = sorted({work_id(work["id"])} |
                                         ({seed["value"]} if kind == "openalex" else set()))
                seed["error"] = None
    for seed in seeds:
        if seed["work"]:
            continue
        title = seed["value"] if seed["kind"] == "title" else (
            metadata.get(seed["value"], {}).get("title") if seed["kind"] == "arxiv" else None)
        if not title:
            continue
        try:
            response = client.json(search=title, corpus="all", per_page=10, select=FIELDS)
            found = response.get("results")
            if not isinstance(found, list):
                raise APIError("Title search returned no valid results")
            exact = [w for w in found if title_key(w.get("title")) == title_key(title)]
            seed["candidates"] = [candidates(w) for w in found]
            if len(exact) == 1 and work_id(exact[0].get("id")):
                seed["work"] = exact[0]
                seed["aliases"] = [work_id(exact[0]["id"])]
                seed["resolution"] = "unique exact title in returned search candidates"
                seed["error"] = None
            else:
                seed["error"] = "Title unresolved or ambiguous; supply a DOI or OpenAlex ID"
        except (APIError, AttributeError) as exc:
            seed["error"] = str(exc)
    return seeds, metadata, metadata_errors


def abstract_text(index):
    if index is None or index == {}:
        return None, "missing"
    if not isinstance(index, dict):
        return None, "invalid inverted abstract"
    positions = {}
    for word, offsets in index.items():
        if not isinstance(word, str) or not isinstance(offsets, list):
            return None, "invalid inverted abstract"
        for offset in offsets:
            if (not isinstance(offset, int) or isinstance(offset, bool) or offset < 0
                    or offset in positions):
                return None, "invalid or overlapping abstract positions"
            positions[offset] = word
    if not positions or max(positions) + 1 != len(positions):
        return None, "incomplete abstract positions"
    return " ".join(positions[i] for i in range(len(positions))), "reported by OpenAlex"


def work_locations(work):
    locations = list(work.get("locations") or [])
    primary = work.get("primary_location")
    if primary and primary not in locations:
        locations.insert(0, primary)
    return locations


def work_arxiv_ids(work):
    urls = [work.get("doi")] + list((work.get("ids") or {}).values())
    for location in work_locations(work):
        urls.extend([location.get("landing_page_url"), location.get("pdf_url")])
    found = set()
    for url in urls:
        if not url:
            continue
        doi = re.sub(r"^https?://doi\.org/", "", str(url), flags=re.I)
        aid = arxiv_id(doi) or arxiv_id(url)
        if aid:
            found.add(aid)
    return sorted(found)


def doi_url(value):
    if not value:
        return None
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "",
                 str(value).strip(), flags=re.I)
    return "https://doi.org/" + doi if re.fullmatch(r"10\.\d{4,9}/\S+", doi, re.I) else None


def normalize_work(work, cited_seeds, metadata):
    abstract, abstract_status = abstract_text(work.get("abstract_inverted_index"))
    aid_list = work_arxiv_ids(work)
    matched = [metadata[aid] for aid in aid_list if aid in metadata]
    arxiv = matched[0] if len(matched) == 1 else None
    notes = []
    if len(aid_list) > 1:
        notes.append("Multiple arXiv identifiers; inspect versions")
        arxiv = None
    authors = [(a.get("author") or {}).get("display_name") or a.get("raw_author_name") or ""
               for a in work.get("authorships") or []]
    if not authors or any(not name for name in authors):
        notes.append("Indexed author names are missing")
    if len(authors) >= 100:
        notes.append("Indexed authors may be truncated")
    if abstract is None:
        notes.append("OpenAlex abstract: " + abstract_status)
    elif len(abstract.split()) < 20:
        notes.append("Short indexed abstract; inspect source text")
    if arxiv and arxiv.get("abstract"):
        abstract, abstract_status = arxiv["abstract"], "arXiv"
    if arxiv and arxiv.get("authors"):
        authors = arxiv["authors"]
    venues, preprints, repositories, links = [], [], [], []
    for location in work_locations(work):
        source = location.get("source") or {}
        name = source.get("display_name")
        if name:
            is_preprint = source.get("is_preprint_repository")
            is_preprint = is_preprint or any(x in name.lower() for x in (
                "arxiv", "biorxiv", "medrxiv", "ssrn", "research square"))
            target = (preprints if is_preprint else repositories
                      if source.get("type") == "repository" else venues)
            if name not in target:
                target.append(name)
        for key in ("landing_page_url", "pdf_url"):
            if location.get(key) and location[key] not in links:
                links.append(location[key])
    arxiv_urls = ["https://arxiv.org/abs/" + aid for aid in aid_list]
    arxiv_url = arxiv_urls[0] if len(arxiv_urls) == 1 else None
    canonical_doi = doi_url(work.get("doi"))
    for url in arxiv_urls + ([canonical_doi] if canonical_doi else []):
        if url not in links:
            links.append(url)
    if arxiv_url:
        paper_url, paper_url_source = arxiv_url, "arXiv"
    elif canonical_doi:
        paper_url, paper_url_source = canonical_doi, "DOI"
    elif links:
        paper_url, paper_url_source = links[0], "OpenAlex location"
    else:
        paper_url = work["id"]
        paper_url_source = "OpenAlex record; paper URL not retrieved"
        notes.append("Only the OpenAlex record URL is available")
    if not venues:
        notes.append("Publication venue not established by retrieved metadata")
    return {
        "openalex_id": work_id(work["id"]), "openalex_url": work["id"],
        "paper_url": paper_url, "paper_url_source": paper_url_source,
        "arxiv_url": arxiv_url, "arxiv_urls": arxiv_urls,
        "title": work.get("title"), "doi": work.get("doi"), "authors": authors,
        "authors_source": "arXiv" if arxiv and arxiv.get("authors") else "OpenAlex",
        "abstract": abstract, "abstract_source": abstract_status,
        "reported_venues": venues, "preprint_sources": preprints,
        "repository_sources": repositories,
        "arxiv_journal_reference": arxiv.get("journal_reference") if arxiv else None,
        "publication_date": work.get("publication_date"),
        "first_arxiv_submission": arxiv.get("first_submitted") if arxiv else None,
        "last_arxiv_update": arxiv.get("last_updated") if arxiv else None,
        "arxiv_ids": aid_list, "arxiv": arxiv, "links": links,
        "cites_seed_ids": sorted(cited_seeds), "quality_notes": notes,
        "openalex_record": work,
    }


def collect(client, inputs, use_arxiv=True, per_page=100):
    seeds, metadata, metadata_errors = resolve_seeds(client, inputs, use_arxiv)
    canonical, aliases = {}, {}
    for seed in seeds:
        if seed["work"]:
            wid = work_id(seed["work"]["id"])
            canonical[wid] = seed["work"]
            for alias in seed["aliases"]:
                aliases[alias] = wid
    works, edges, batches = {}, set(), []
    for batch in chunks(sorted(canonical)):
        rows, report = fetch_pages(client, "cites:" + "|".join(batch), per_page)
        report["seed_ids"] = batch
        unmapped = []
        for work in rows:
            wid = work_id(work["id"])
            works[wid] = work
            refs = {aliases.get(work_id(ref)) for ref in work.get("referenced_works") or []}
            matched = refs.intersection(batch)
            if not matched:
                unmapped.append(wid)
            for seed_id in matched:
                edges.add((wid, seed_id))
        report["unmapped_work_ids"] = unmapped
        if unmapped:
            report["complete"] = False
            report["error"] = "Returned works could not be mapped to the supplied seed IDs"
        batches.append(report)
    if use_arxiv:
        identifiers = {aid for w in list(works.values()) + list(canonical.values())
                       for aid in work_arxiv_ids(w)}
        extra, errors = arxiv_metadata(client, identifiers.difference(metadata))
        metadata.update(extra)
        metadata_errors.extend(errors)
    for seed in seeds:
        identifiers = work_arxiv_ids(seed["work"]) if seed["work"] else []
        if seed["kind"] == "arxiv" and seed["value"] not in identifiers:
            identifiers.append(seed["value"])
        seed["arxiv_records"] = [metadata[aid] for aid in identifiers if aid in metadata]
    by_citing = defaultdict(set)
    for citing, cited in edges:
        by_citing[citing].add(cited)
    seed_counts = Counter(cited for _, cited in edges)
    papers = [normalize_work(w, by_citing[wid], metadata) for wid, w in works.items()]
    papers.sort(key=lambda p: (p["first_arxiv_submission"] or p["publication_date"] or "9999",
                               p["openalex_id"]))
    complete = all(s["work"] is not None for s in seeds) and all(b["complete"] for b in batches)
    coverage = {
        "citation_provider": "OpenAlex", "corpus": "all", "completed_at": now(),
        "citation_collection_complete": complete,
        "meaning_of_complete": "All results of these OpenAlex queries, not all citations in existence",
        "input_count": len(inputs), "resolved_unique_seed_count": len(canonical),
        "downloaded_unique_work_count": len(papers), "citation_edge_count": len(edges),
        "batches": batches, "unresolved_inputs": [
            {"input": s["input"], "error": s["error"]} for s in seeds if not s["work"]],
        "per_seed": [
            {"openalex_id": wid, "title": work.get("title"),
             "reported_cited_by_count": work.get("cited_by_count"),
             "downloaded_citing_work_count": seed_counts[wid]}
            for wid, work in canonical.items()],
        "metadata_errors": metadata_errors,
        "missing_abstract_work_ids": [p["openalex_id"] for p in papers if not p["abstract"]],
        "missing_submission_date_work_ids": [
            p["openalex_id"] for p in papers if not p["first_arxiv_submission"]],
        "successful_requests": [
            {"source_url": url, "retrieved_at": stamp}
            for url, stamp in sorted(client.receipts.items())],
    }
    return seeds, papers, sorted(edges), coverage


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False)
                             if isinstance(row.get(key), (dict, list)) else row.get(key)
                             for key in columns})


def markdown_text(value):
    # Preserve text without allowing source metadata to inject Markdown blocks.
    text = " ".join(str(value or "").split())
    def escaped(part):
        return re.sub(r"([\\`*_{}\[\]<>#|])", r"\\\1", part)
    parts, start = [], 0
    for match in re.finditer(r"\\href\{(https?://[^{}\s]+)\}\{([^{}]*)\}", text):
        parts.append(escaped(text[start:match.start()]))
        parts.append("[" + escaped(match.group(2)) + "](" + markdown_url(match.group(1)) + ")")
        start = match.end()
    parts.append(escaped(text[start:]))
    return "".join(parts)


def markdown_url(value):
    if not value:
        return "Not retrieved"
    # Autolinks preserve underscores; encode characters that can break the link.
    url = urllib.parse.quote(str(value), safe=":/?#[]@!$&'()*+,;=%_-~")
    return "<" + url + ">"


def export(root, seeds, papers, edges, coverage):
    write_json(root / "seeds.json", seeds)
    write_json(root / "citing_papers.json", papers)
    write_json(root / "coverage.json", coverage)
    write_csv(root / "citing_papers.csv", papers, CSV_COLUMNS)
    write_csv(root / "citation_edges.csv",
              [{"citing_openalex_id": citing, "cited_seed_openalex_id": cited}
               for citing, cited in edges], ["citing_openalex_id", "cited_seed_openalex_id"])
    lines = ["# Papers citing the supplied papers", "",
             "Citation provider: OpenAlex. See coverage.json for query completion and errors.",
             "Dates: original arXiv submission when retrieved, otherwise reported publication date.",
             "Venue labels are reported metadata. Missing metadata means not retrieved.", ""]
    for number, paper in enumerate(papers, 1):
        lines.extend([
            f"## {number}. {markdown_text(paper['title'] or 'Title missing')}", "",
            f"Paper URL ({markdown_text(paper['paper_url_source'])}): {markdown_url(paper['paper_url'])}",
            f"arXiv URL: {markdown_url(paper['arxiv_url'])}",
            f"arXiv URLs: {'; '.join(markdown_url(url) for url in paper['arxiv_urls']) or 'Not retrieved'}",
            f"OpenAlex: {markdown_url(paper['openalex_url'])}",
            f"DOI: {markdown_url(doi_url(paper['doi']))}",
            f"Authors ({paper['authors_source']}): {markdown_text('; '.join(paper['authors']))}",
            f"Cites supplied papers: {', '.join(paper['cites_seed_ids']) or 'Unmapped; inspect coverage'}",
            f"First arXiv submission: {paper['first_arxiv_submission'] or 'Not retrieved'}",
            f"Last arXiv update: {paper['last_arxiv_update'] or 'Not retrieved'}",
            f"OpenAlex publication date: {paper['publication_date'] or 'Not retrieved'}",
            f"Reported venues: {markdown_text('; '.join(paper['reported_venues']) or 'Not retrieved')}",
            f"arXiv journal reference: {markdown_text(paper['arxiv_journal_reference'] or 'Not retrieved')}",
            f"Preprint sources: {markdown_text('; '.join(paper['preprint_sources']) or 'Not retrieved')}",
            f"Repository sources: {markdown_text('; '.join(paper['repository_sources']) or 'Not retrieved')}",
            f"Links: {'; '.join(markdown_url(url) for url in paper['links']) or 'Not retrieved'}", "",
            f"Abstract ({paper['abstract_source']}):",
            markdown_text(paper["abstract"] or "Not retrieved"), "",
            "Metadata notes: " + markdown_text("; ".join(paper["quality_notes"]) or "None"), "",
        ])
    (root / "citing_papers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="append", default=[],
                        help="Repeat for multiple papers; DOI, arXiv, OpenAlex ID, or exact title")
    parser.add_argument("--input", type=Path, help="UTF-8 text with 1 paper per line")
    parser.add_argument("--out", type=Path, required=True, help="New output folder")
    parser.add_argument("--resume", action="store_true", help="Reuse successful requests from this run")
    parser.add_argument("--no-arxiv", action="store_true", help="Skip optional arXiv metadata")
    args = parser.parse_args(argv)
    inputs = list(args.paper)
    if args.input:
        inputs.extend(line.strip() for line in args.input.read_text(encoding="utf-8").splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    if not inputs or any(not value.strip() for value in inputs):
        parser.error("Supply at least 1 nonempty paper with --paper or --input")
    config = {"script_version": 1, "inputs": inputs, "arxiv_enrichment": not args.no_arxiv,
              "citation_provider": "OpenAlex", "corpus": "all", "per_page": 100}
    root = args.out
    manifest = root / "run.json"
    if args.resume:
        if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")).get("config") != config:
            parser.error("Resume requires a matching run.json; use a new folder for changed inputs/options")
    elif root.exists() and any(root.iterdir()):
        parser.error("Output folder is not empty; use --resume or choose a new folder")
    root.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        write_json(manifest, {"config": config, "started_at": now()})
    client = Client(root / "raw", resume=args.resume)
    seeds, papers, edges, coverage = collect(client, inputs, not args.no_arxiv)
    export(root, seeds, papers, edges, coverage)
    print(json.dumps({k: coverage[k] for k in (
        "citation_collection_complete", "resolved_unique_seed_count",
        "downloaded_unique_work_count", "citation_edge_count")}, indent=2))
    print("Outputs: " + str(root.resolve()))
    return 0 if coverage["citation_collection_complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
