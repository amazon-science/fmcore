"""Offline behavior tests. Run: python3 -m unittest discover -s scripts -v"""

import csv
from contextlib import redirect_stderr, redirect_stdout
import io
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import tempfile
import shutil
import subprocess
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse

import citing_papers as c


def work(number, refs=(), **extra):
    result = {
        "id": f"https://openalex.org/W{number}",
        "title": f"Paper {number}", "doi": None,
        "publication_date": "2026-01-01", "publication_year": 2026,
        "type": "article", "authorships": [{"author": {"display_name": "A. Author"}}],
        "abstract_inverted_index": {"An": [0], "abstract.": [1]},
        "primary_location": None, "locations": [],
        "referenced_works": [f"https://openalex.org/W{n}" for n in refs],
        "cited_by_count": 0, "ids": {},
    }
    result.update(extra)
    return result


class FakeClient:
    def __init__(self, handler):
        self.handler = handler
        self.receipts = {}
        self.calls = []

    def json(self, path="/works", **params):
        self.calls.append((path, params))
        return self.handler(path, params)


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CitationTests(unittest.TestCase):
    def test_20_seeds_shared_citations_and_pagination(self):
        def handler(path, params):
            expression = params["filter"]
            if expression.startswith("openalex_id:"):
                self.assertEqual(len(expression.split("|")), 20)
                return {"meta": {"count": 20, "next_cursor": None},
                        "results": [work(n) for n in range(1, 21)]}
            self.assertEqual(expression, "cites:" + "|".join(sorted(
                f"W{n}" for n in range(1, 21))))
            if params["cursor"] == "*":
                return {"meta": {"count": 3, "next_cursor": "next"},
                        "results": [work(101, (1, 2)), work(102, (2, 20))]}
            return {"meta": {"count": 3, "next_cursor": "last"},
                    "results": [work(103, (3,))]}
        client = FakeClient(handler)
        seeds, papers, edges, coverage = c.collect(
            client, [f"W{n}" for n in range(1, 21)], False, per_page=2)
        self.assertTrue(coverage["citation_collection_complete"])
        self.assertEqual(len(seeds), 20)
        self.assertEqual(len(papers), 3)
        self.assertEqual(set(edges), {("W101", "W1"), ("W101", "W2"),
                                     ("W102", "W2"), ("W102", "W20"), ("W103", "W3")})
        self.assertEqual(coverage["batches"][0]["pages"], 2)
        self.assertEqual(next(x for x in coverage["per_seed"] if x["openalex_id"] == "W2")
                         ["downloaded_citing_work_count"], 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c.export(root, seeds, papers, edges, coverage)
            with (root / "citation_edges.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 5)
            with (root / "citing_papers.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
            self.assertEqual(len(json.loads((root / "citing_papers.json").read_text())), 3)

    def test_101_seeds_are_chunked_and_merged(self):
        def handler(path, params):
            field, values = params["filter"].split(":", 1)
            ids = values.split("|")
            self.assertLessEqual(len(ids), 100)
            if field == "openalex_id":
                rows = [work(int(wid[1:])) for wid in ids]
            else:
                rows = [work(900, (1, 99))]
            return {"meta": {"count": len(rows), "next_cursor": None}, "results": rows}
        _, papers, edges, coverage = c.collect(
            FakeClient(handler), [f"W{n}" for n in range(1, 102)], False)
        self.assertTrue(coverage["citation_collection_complete"])
        self.assertEqual(len(papers), 1)
        self.assertEqual(set(edges), {("W900", "W1"), ("W900", "W99")})
        self.assertEqual(papers[0]["cites_seed_ids"], ["W1", "W99"])

    def test_auth_failure_preserves_first_page(self):
        def handler(path, params):
            if params["cursor"] != "*":
                raise c.APIError("HTTP 401: API key needed", 401)
            return {"meta": {"count": 3, "next_cursor": "next"},
                    "results": [work(11), work(12)]}
        rows, report = c.fetch_pages(FakeClient(handler), "cites:W1", 2)
        self.assertEqual(len(rows), 2)
        self.assertFalse(report["complete"])
        self.assertIn("401", report["error"])

    def test_repeated_cursor_overlap_and_count_changes_are_incomplete(self):
        for mode in ("cursor", "overlap", "count"):
            def handler(path, params):
                if params["cursor"] == "*":
                    return {"meta": {"count": 3, "next_cursor": "next"},
                            "results": [work(11), work(12)]}
                return {"meta": {"count": 4 if mode == "count" else 3,
                                 "next_cursor": "next" if mode == "cursor" else None},
                        "results": [work(11 if mode == "overlap" else 13)]}
            _, report = c.fetch_pages(FakeClient(handler), "cites:W1", 2)
            self.assertFalse(report["complete"], mode)
            self.assertIsNotNone(report["error"], mode)

    def test_zero_citations_are_complete_only_after_success(self):
        client = FakeClient(lambda *_: {"meta": {"count": 0, "next_cursor": None}, "results": []})
        rows, report = c.fetch_pages(client, "cites:W1")
        self.assertEqual(rows, [])
        self.assertTrue(report["complete"])
        bad = FakeClient(lambda *_: {"message": "Service unavailable"})
        _, report = c.fetch_pages(bad, "cites:W1")
        self.assertFalse(report["complete"])

    def test_unmapped_results_keep_record_and_fail_coverage(self):
        def handler(path, params):
            rows = [work(1)] if params["filter"].startswith("openalex_id") else [work(11)]
            return {"meta": {"count": 1, "next_cursor": None}, "results": rows}
        _, papers, edges, coverage = c.collect(FakeClient(handler), ["W1"], False)
        self.assertEqual(len(papers), 1)
        self.assertEqual(edges, [])
        self.assertFalse(coverage["citation_collection_complete"])

    def test_alias_and_duplicate_seed_inputs_share_canonical_work(self):
        def handler(path, params):
            if path != "/works":
                return work(2)
            if params["filter"].startswith("openalex_id"):
                rows = [work(2)]
            else:
                self.assertEqual(params["filter"], "cites:W2")
                rows = [work(11, (1,))]
            return {"meta": {"count": 1, "next_cursor": None}, "results": rows}
        seeds, papers, edges, coverage = c.collect(FakeClient(handler), ["W1", "W2"], False)
        self.assertEqual(seeds[0]["aliases"], ["W1", "W2"])
        self.assertTrue(coverage["citation_collection_complete"])
        self.assertEqual(edges, [("W11", "W2")])
        self.assertEqual(len(papers), 1)

    def test_ambiguous_title_is_not_arbitrarily_selected(self):
        first = work(1, title="An exact title")
        second = work(2, title="An exact title")
        client = FakeClient(lambda *_: {"results": [first, second]})
        seeds, papers, _, coverage = c.collect(client, ["An exact title"], False)
        self.assertIsNone(seeds[0]["work"])
        self.assertEqual(len(seeds[0]["candidates"]), 2)
        self.assertEqual(papers, [])
        self.assertFalse(coverage["citation_collection_complete"])

    def test_abstract_reconstruction_checks_missing_and_overlapping_positions(self):
        self.assertEqual(c.abstract_text({"last": [1], "First": [0]})[0], "First last")
        self.assertIsNone(c.abstract_text({"a": [0], "b": [0]})[0])
        self.assertIsNone(c.abstract_text({"a": [0], "b": [2]})[0])
        self.assertIsNone(c.abstract_text({"a": [-1]})[0])
        self.assertIsNone(c.abstract_text(None)[0])

    def test_arxiv_dates_and_mislabeled_preprint_source(self):
        xml = """<feed xmlns="http://www.w3.org/2005/Atom">
        <entry><id>http://arxiv.org/abs/2510.21652v2</id><title>The title</title>
        <published>2025-10-24T17:10:26Z</published><updated>2026-04-20T00:00:00Z</updated>
        <summary>The actual abstract.</summary><author><name>Actual Author</name></author>
        </entry></feed>"""
        class XMLClient:
            def get_text(self, url):
                self.url = url
                return xml
        client = XMLClient()
        metadata, errors = c.arxiv_metadata(client, ["2510.21652"])
        self.assertEqual(errors, [])
        self.assertIn("max_results=1", client.url)
        result = c.normalize_work(work(1, doi="https://doi.org/10.48550/arxiv.2510.21652",
                                     publication_date="2026-04-20",
                                     locations=[{"source": {"display_name": "arXiv",
                                                            "type": "journal"}}]),
                                  {"W2"}, metadata)
        self.assertEqual(result["first_arxiv_submission"], "2025-10-24T17:10:26Z")
        self.assertEqual(result["publication_date"], "2026-04-20")
        self.assertEqual(result["abstract"], "The actual abstract.")
        self.assertEqual(result["authors"], ["Actual Author"])
        self.assertEqual(result["reported_venues"], [])
        self.assertEqual(result["preprint_sources"], ["arXiv"])

    def test_arxiv_batches_include_all_ids_and_separate_cache_identity(self):
        urls = []
        class XMLClient:
            def get_text(self, url):
                urls.append(url)
                ids = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["id_list"][0].split(",")
                return '<feed xmlns="http://www.w3.org/2005/Atom">' + "".join(
                    f"<entry><id>https://arxiv.org/abs/{aid}</id></entry>" for aid in ids
                ) + "</feed>"
        ids = [f"2601.{n:05}" for n in range(51)]
        metadata, errors = c.arxiv_metadata(XMLClient(), ids)
        self.assertEqual(len(metadata), 51)
        self.assertEqual(errors, [])
        self.assertEqual(len(urls), 2)
        self.assertNotEqual(urls[0], urls[1])

    def test_identifiers_include_versions_old_arxiv_and_doi_commas(self):
        self.assertEqual(c.classify("https://arxiv.org/pdf/2510.21652v3.pdf"), ("arxiv", "2510.21652"))
        self.assertEqual(c.classify("arxiv:hep-th/9901001v2"), ("arxiv", "hep-th/9901001"))
        self.assertEqual(c.classify("10.48550/arXiv.2510.21652"), ("arxiv", "2510.21652"))
        self.assertEqual(c.classify("https://openalex.org/W123"), ("openalex", "W123"))
        self.assertEqual(c.filter_value("https://doi.org/10.5675/hywa_2012,4_3"),
                         '"https://doi.org/10.5675/hywa_2012,4_3"')

    def test_retry_cache_and_key_redaction(self):
        attempts, waits, requests = [], [], []
        def opener(request, timeout):
            requests.append(request)
            attempts.append(1)
            if len(attempts) == 1:
                raise urllib.error.HTTPError(request.full_url, 429, "Rate", {"Retry-After": "1"},
                                             io.BytesIO(b'{"reason":"requests_per_second"}'))
            return Response(b'{"test":"SECRET"}')
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                os.environ, {"OPENALEX_API_KEY": "SECRET"}):
            root = Path(directory)
            client = c.Client(root, opener=opener, sleeper=waits.append)
            self.assertEqual(client.json("/works/W1"), {"test": "[REDACTED]"})
            self.assertEqual(len(attempts), 2)
            self.assertTrue(waits)
            self.assertEqual(requests[-1].get_header("Authorization"), "Bearer SECRET")
            self.assertNotIn("SECRET", requests[-1].full_url)
            self.assertNotIn("SECRET", next(root.iterdir()).read_text())
            resumed = c.Client(root, resume=True, opener=lambda *_a, **_k: self.fail("Network used"))
            self.assertEqual(resumed.json("/works/W1"), {"test": "[REDACTED]"})
            client.get_text("https://export.arxiv.org/api/query?id_list=2510.21652")
            self.assertIsNone(requests[-1].get_header("Authorization"))

    def test_daily_budget_and_long_retry_after_stop(self):
        for body, headers in ((b'{"reason":"daily_budget"}', {}),
                              (b'{"reason":"requests_per_second"}', {"Retry-After": "300"})):
            calls = []
            def opener(request, timeout):
                calls.append(1)
                raise urllib.error.HTTPError(request.full_url, 429, "Rate", headers, io.BytesIO(body))
            with tempfile.TemporaryDirectory() as directory:
                client = c.Client(Path(directory), opener=opener, sleeper=lambda *_: None)
                with self.assertRaises(c.APIError):
                    client.json()
                self.assertEqual(len(calls), 1)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_resume_rejects_changed_inputs_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c.write_json(root / "run.json", {"config": {"inputs": ["W1"]}})
            with patch.object(c, "collect", side_effect=AssertionError("Network should not run")):
                with self.assertRaises(SystemExit) as caught, redirect_stderr(io.StringIO()):
                    c.main(["--paper", "W2", "--out", directory, "--resume"])
                self.assertEqual(caught.exception.code, 2)

    def test_missing_author_and_arxiv_authors_without_abstract(self):
        record = work(1, doi="https://doi.org/10.48550/arxiv.2510.21652",
                      authorships=[{"author": None, "raw_author_name": None}])
        result = c.normalize_work(record, {"W2"}, {})
        self.assertEqual(result["authors"], [""])
        metadata = {"2510.21652": {"authors": ["Retrieved Author"], "abstract": ""}}
        result = c.normalize_work(record, {"W2"}, metadata)
        self.assertEqual(result["authors"], ["Retrieved Author"])
        self.assertEqual(result["authors_source"], "arXiv")
        self.assertEqual(result["abstract_source"], "reported by OpenAlex")
        with tempfile.TemporaryDirectory() as directory:
            c.export(Path(directory), [], [result], [], {})
            c.export(Path(directory), [], [], [], {})
            with (Path(directory) / "citing_papers.csv").open() as stream:
                self.assertEqual(next(csv.reader(stream)), list(c.CSV_COLUMNS))

    def test_partial_cli_run_resumes_to_complete_outputs(self):
        requests = []
        def opener(request, timeout):
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
            requests.append(query)
            if query["filter"][0].startswith("openalex_id"):
                rows, count, cursor = [work(1)], 1, None
            elif query["cursor"][0] == "*":
                rows, count, cursor = [work(n, (1,)) for n in range(101, 201)], 101, "next"
            elif not request.get_header("Authorization"):
                raise urllib.error.HTTPError(request.full_url, 401, "Key required", {},
                                             io.BytesIO(b"Cursor requires a key"))
            else:
                rows, count, cursor = [work(201, (1,))], 101, None
            return Response(json.dumps({"meta": {"count": count, "next_cursor": cursor},
                                        "results": rows}).encode())
        with tempfile.TemporaryDirectory() as directory, patch(
                "urllib.request.urlopen", side_effect=opener), redirect_stdout(io.StringIO()):
            root = Path(directory)
            argv = ["--paper", "W1", "--out", directory, "--no-arxiv"]
            with patch.dict(os.environ, {"OPENALEX_API_KEY": ""}):
                self.assertEqual(c.main(argv), 2)
            partial = json.loads((root / "coverage.json").read_text())
            self.assertFalse(partial["citation_collection_complete"])
            self.assertEqual(partial["downloaded_unique_work_count"], 100)
            before = len(requests)
            with patch.dict(os.environ, {"OPENALEX_API_KEY": "TEST-KEY"}):
                self.assertEqual(c.main(argv + ["--resume"]), 0)
            self.assertEqual(len(requests) - before, 1)
            completed = json.loads((root / "coverage.json").read_text())
            self.assertTrue(completed["citation_collection_complete"])
            self.assertEqual(completed["downloaded_unique_work_count"], 101)
            self.assertEqual(completed["citation_edge_count"], 101)
            with (root / "citing_papers.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 101)
            for file in root.rglob("*"):
                if file.is_file():
                    self.assertNotIn("TEST-KEY", file.read_text())

    def test_earlier_first_submission_is_kept(self):
        paper = c.normalize_work(work(1, publication_date="2024-01-01"), {"W2"}, {})
        self.assertEqual(paper["cites_seed_ids"], ["W2"])
        self.assertEqual(paper["publication_date"], "2024-01-01")

    def test_arxiv_doi_alone_exports_paper_and_arxiv_urls_in_all_formats(self):
        paper = c.normalize_work(
            work(1, doi="https://doi.org/10.48550/arxiv.2510.21652"), {"W2"}, {})
        expected = "https://arxiv.org/abs/2510.21652"
        self.assertEqual(paper["paper_url"], expected)
        self.assertEqual(paper["arxiv_url"], expected)
        self.assertEqual(paper["arxiv_urls"], [expected])
        self.assertIn(expected, paper["links"])
        self.assertIsNone(paper["first_arxiv_submission"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c.export(root, [], [paper], [], {})
            with (root / "citing_papers.csv").open() as stream:
                row = next(csv.DictReader(stream))
            saved = json.loads((root / "citing_papers.json").read_text())[0]
            for value in (row, saved):
                self.assertEqual(value["paper_url"], expected)
                self.assertEqual(value["arxiv_url"], expected)
            self.assertIn(expected, (root / "citing_papers.md").read_text())

    def test_primary_location_only_retains_arxiv_id_and_link(self):
        primary = {"landing_page_url": "https://arxiv.org/abs/2510.21652v2",
                   "source": {"display_name": "arXiv", "type": "repository"}}
        paper = c.normalize_work(work(1, primary_location=primary), {"W2"}, {})
        self.assertEqual(paper["arxiv_ids"], ["2510.21652"])
        self.assertEqual(paper["arxiv_url"], "https://arxiv.org/abs/2510.21652")
        self.assertIn(primary["landing_page_url"], paper["links"])

    def test_repository_label_does_not_establish_preprint_status(self):
        locations = [
            {"source": {"display_name": "Nature Biotechnology", "type": "journal"}},
            {"source": {"display_name": "PubMed", "type": "repository"}},
            {"source": {"display_name": "NOAA Institutional Repository", "type": "repository"}},
            {"source": {"display_name": "arXiv", "type": "repository"}},
            {"source": {"display_name": "medRxiv", "type": "journal"}},
            {"source": {"display_name": "Explicit preprint server",
                        "type": "repository", "is_preprint_repository": True}},
        ]
        paper = c.normalize_work(work(1, locations=locations), {"W2"}, {})
        self.assertEqual(paper["reported_venues"], ["Nature Biotechnology"])
        self.assertEqual(paper["repository_sources"], ["PubMed", "NOAA Institutional Repository"])
        self.assertEqual(paper["preprint_sources"], ["arXiv", "medRxiv", "Explicit preprint server"])

    def test_journal_reference_is_visible_in_csv_and_markdown(self):
        reference = "Journal of Example Research, 2026, 4(2), 17"
        metadata = {"2510.21652": {"journal_reference": reference}}
        paper = c.normalize_work(work(1, doi="10.48550/arxiv.2510.21652"), {"W2"}, metadata)
        self.assertEqual(paper["arxiv_journal_reference"], reference)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c.export(root, [], [paper], [], {})
            with (root / "citing_papers.csv").open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["arxiv_journal_reference"], reference)
            self.assertIn(reference, (root / "citing_papers.md").read_text())

    def test_paper_url_fallback_is_labelled_and_multiple_arxiv_ids_are_preserved(self):
        paper = c.normalize_work(work(1, doi="10.1234/paper_1"), {"W2"}, {})
        self.assertEqual(paper["paper_url"], "https://doi.org/10.1234/paper_1")
        self.assertEqual(paper["paper_url_source"], "DOI")
        paper = c.normalize_work(work(1), {"W2"}, {})
        self.assertEqual(paper["paper_url"], "https://openalex.org/W1")
        self.assertIn("paper URL not retrieved", paper["paper_url_source"])
        locations = [{"landing_page_url": "https://arxiv.org/abs/" + aid}
                     for aid in ("2510.21652", "2602.06855")]
        paper = c.normalize_work(work(1, locations=locations), {"W2"}, {})
        self.assertIsNone(paper["arxiv_url"])
        self.assertEqual(len(paper["arxiv_urls"]), 2)
        self.assertTrue(set(paper["arxiv_urls"]).issubset(paper["links"]))

    @unittest.skipUnless(shutil.which("pandoc"), "Pandoc unavailable; rendered-link check skipped")
    def test_rendered_markdown_preserves_urls_with_underscores(self):
        urls = [
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/example.html",
            "https://repository.library.noaa.gov/view/noaa/77442/noaa_77442_DS1.pdf",
            "https://doi.org/10.1234/paper_1",
        ]
        paper = c.normalize_work(work(1, doi=urls[-1], locations=[
            {"landing_page_url": urls[0], "pdf_url": urls[1]}]), {"W2"}, {})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c.export(root, [], [paper], [], {})
            html = subprocess.run(
                [shutil.which("pandoc"), "-f", "gfm", "-t", "html", str(root / "citing_papers.md")],
                check=True, capture_output=True, text=True).stdout
        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.hrefs = []
            def handle_starttag(self, tag, attrs):
                if tag == "a":
                    self.hrefs.append(dict(attrs).get("href"))
        parsed = Links()
        parsed.feed(html)
        self.assertTrue(set(urls).issubset(parsed.hrefs))
        self.assertFalse(any("\\" in href for href in parsed.hrefs))

    @unittest.skipUnless(shutil.which("pandoc"), "Pandoc unavailable; rendered-link check skipped")
    def test_latex_abstract_link_renders_without_altering_raw_abstract(self):
        url = "https://github.com/EigenTom/ReviewGrounder"
        abstract = r"Code is available \href{" + url + r"}{here}."
        metadata = {"2604.14261": {"abstract": abstract}}
        paper = c.normalize_work(work(1, doi="10.48550/arxiv.2604.14261"), {"W2"}, metadata)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c.export(root, [], [paper], [], {})
            saved = json.loads((root / "citing_papers.json").read_text())[0]
            with (root / "citing_papers.csv").open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(saved["abstract"], abstract)
            self.assertEqual(row["abstract"], abstract)
            html = subprocess.run(
                [shutil.which("pandoc"), "-f", "gfm", "-t", "html", str(root / "citing_papers.md")],
                check=True, capture_output=True, text=True).stdout
        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.hrefs = []
            def handle_starttag(self, tag, attrs):
                if tag == "a":
                    self.hrefs.append(dict(attrs).get("href"))
        parsed = Links()
        parsed.feed(html)
        self.assertIn(url, parsed.hrefs)
        self.assertFalse(any("\\}" in href or "{here}" in href for href in parsed.hrefs))


if __name__ == "__main__":
    unittest.main()
