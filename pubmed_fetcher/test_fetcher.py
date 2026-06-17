import json
import sys
import os
import unittest
from unittest.mock import patch, MagicMock
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
import fetcher


MOCK_SEARCH_JSON = {
    "esearchresult": {
        "count": "2",
        "idlist": ["12345678", "87654321"],
    }
}

MOCK_FETCH_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345678</PMID>
      <Article>
        <Journal>
          <Title>Journal of Nephrology</Title>
        </Journal>
        <ArticleTitle>IgA Nephropathy: Recent Advances in Pathogenesis</ArticleTitle>
        <Abstract>
          <AbstractText>This article reviews recent advances in IgA nephropathy research.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author>
            <LastName>Smith</LastName>
            <ForeName>John</ForeName>
          </Author>
          <Author>
            <LastName>Doe</LastName>
            <ForeName>Jane</ForeName>
          </Author>
        </AuthorList>
      </Article>
      <MedlineJournalInfo/>
    </MedlineCitation>
    <PubmedData>
      <History>
        <PubMedPubDate PubStatus="pubmed">
          <PubDate>
            <Year>2023</Year>
            <Month>05</Month>
          </PubDate>
        </PubMedPubDate>
      </History>
    </PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>87654321</PMID>
      <Article>
        <Journal>
          <Title>Kidney International</Title>
        </Journal>
        <ArticleTitle>Treatment of IgA Nephropathy: A Systematic Review</ArticleTitle>
        <Abstract>
          <AbstractText>Systematic review of treatment strategies for IgA nephropathy.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author>
            <LastName>Brown</LastName>
            <ForeName>Alice</ForeName>
          </Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

MOCK_EMPTY_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
</PubmedArticleSet>
"""

MOCK_PARTIAL_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>99999999</PMID>
      <Article>
        <ArticleTitle>Article with no abstract or journal</ArticleTitle>
        <AuthorList>
          <Author>
            <ForeName>NoLastName</ForeName>
          </Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


class TestBuildDateRange(unittest.TestCase):
    def test_returns_two_strings(self):
        start, end = fetcher.build_date_range()
        self.assertIsInstance(start, str)
        self.assertIsInstance(end, str)

    def test_date_format(self):
        start, end = fetcher.build_date_range()
        datetime.strptime(start, "%Y/%m/%d")
        datetime.strptime(end, "%Y/%m/%d")

    def test_start_before_end(self):
        start, end = fetcher.build_date_range()
        self.assertLess(start, end)

    def test_span_is_approximately_5_years(self):
        start, end = fetcher.build_date_range()
        s = datetime.strptime(start, "%Y/%m/%d")
        e = datetime.strptime(end, "%Y/%m/%d")
        days = (e - s).days
        self.assertGreater(days, 364 * 5 - 2)
        self.assertLess(days, 366 * 5 + 2)


class TestSearchPubMed(unittest.TestCase):
    def _make_mock_response(self, payload):
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = payload
        return mock

    @patch("fetcher.requests.get")
    def test_returns_pmid_list(self, mock_get):
        mock_get.return_value = self._make_mock_response(MOCK_SEARCH_JSON)
        ids = fetcher.search_pubmed("IgA Nephropathy", "2021/01/01", "2026/01/01")
        self.assertEqual(ids, ["12345678", "87654321"])

    @patch("fetcher.requests.get")
    def test_correct_endpoint_called(self, mock_get):
        mock_get.return_value = self._make_mock_response(MOCK_SEARCH_JSON)
        fetcher.search_pubmed("IgA Nephropathy", "2021/01/01", "2026/01/01")
        url = mock_get.call_args[0][0]
        self.assertIn("esearch.fcgi", url)

    @patch("fetcher.requests.get")
    def test_empty_results(self, mock_get):
        empty = {"esearchresult": {"count": "0", "idlist": []}}
        mock_get.return_value = self._make_mock_response(empty)
        ids = fetcher.search_pubmed("IgA Nephropathy", "2021/01/01", "2026/01/01")
        self.assertEqual(ids, [])

    @patch("fetcher.requests.get")
    def test_http_error_propagates(self, mock_get):
        import requests as req
        mock = MagicMock()
        mock.raise_for_status.side_effect = req.exceptions.HTTPError("403")
        mock_get.return_value = mock
        with self.assertRaises(req.exceptions.HTTPError):
            fetcher.search_pubmed("IgA Nephropathy", "2021/01/01", "2026/01/01")


class TestFetchDetails(unittest.TestCase):
    def _make_mock_response(self, text):
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.text = text
        return mock

    @patch("fetcher.requests.get")
    def test_returns_list_of_dicts(self, mock_get):
        mock_get.return_value = self._make_mock_response(MOCK_FETCH_XML)
        articles = fetcher.fetch_details(["12345678", "87654321"])
        self.assertIsInstance(articles, list)
        self.assertEqual(len(articles), 2)

    @patch("fetcher.requests.get")
    def test_correct_endpoint_called(self, mock_get):
        mock_get.return_value = self._make_mock_response(MOCK_FETCH_XML)
        fetcher.fetch_details(["12345678"])
        url = mock_get.call_args[0][0]
        self.assertIn("efetch.fcgi", url)

    @patch("fetcher.requests.get")
    def test_pmids_joined_in_params(self, mock_get):
        mock_get.return_value = self._make_mock_response(MOCK_FETCH_XML)
        fetcher.fetch_details(["12345678", "87654321"])
        params = mock_get.call_args[1]["params"]
        self.assertIn("12345678", params["id"])
        self.assertIn("87654321", params["id"])


class TestParseXml(unittest.TestCase):
    def test_parse_two_articles(self):
        articles = fetcher.parse_xml(MOCK_FETCH_XML)
        self.assertEqual(len(articles), 2)

    def test_first_article_fields(self):
        articles = fetcher.parse_xml(MOCK_FETCH_XML)
        a = articles[0]
        self.assertEqual(a["pmid"], "12345678")
        self.assertEqual(a["title"], "IgA Nephropathy: Recent Advances in Pathogenesis")
        self.assertEqual(a["journal"], "Journal of Nephrology")
        self.assertIn("advances", a["abstract"].lower())
        self.assertEqual(a["authors"], ["Smith John", "Doe Jane"])

    def test_second_article_fields(self):
        articles = fetcher.parse_xml(MOCK_FETCH_XML)
        a = articles[1]
        self.assertEqual(a["pmid"], "87654321")
        self.assertEqual(a["journal"], "Kidney International")
        self.assertEqual(a["authors"], ["Brown Alice"])

    def test_empty_xml_returns_empty_list(self):
        articles = fetcher.parse_xml(MOCK_EMPTY_XML)
        self.assertEqual(articles, [])

    def test_missing_fields_handled_gracefully(self):
        articles = fetcher.parse_xml(MOCK_PARTIAL_XML)
        self.assertEqual(len(articles), 1)
        a = articles[0]
        self.assertEqual(a["pmid"], "99999999")
        self.assertIsNone(a["abstract"])
        self.assertIsNone(a["journal"])
        self.assertIsNone(a["pub_year"])
        # Author with no LastName should be excluded
        self.assertEqual(a["authors"], [])

    def test_year_and_month_extracted(self):
        articles = fetcher.parse_xml(MOCK_FETCH_XML)
        self.assertEqual(articles[0]["pub_year"], "2023")
        self.assertEqual(articles[0]["pub_month"], "05")


class TestRunIntegration(unittest.TestCase):
    @patch("fetcher.requests.get")
    def test_run_writes_results_json(self, mock_get):
        search_mock = MagicMock()
        search_mock.raise_for_status = MagicMock()
        search_mock.json.return_value = MOCK_SEARCH_JSON

        fetch_mock = MagicMock()
        fetch_mock.raise_for_status = MagicMock()
        fetch_mock.text = MOCK_FETCH_XML

        mock_get.side_effect = [search_mock, fetch_mock]

        import tempfile, os
        orig_dir = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            os.chdir(tmpdir)
            try:
                fetcher.run()
                self.assertTrue(os.path.exists("results.json"))
                with open("results.json") as f:
                    data = json.load(f)
                self.assertEqual(len(data), 2)
                self.assertEqual(data[0]["pmid"], "12345678")
            finally:
                os.chdir(orig_dir)

    @patch("fetcher.requests.get")
    def test_run_no_results(self, mock_get):
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = {"esearchresult": {"count": "0", "idlist": []}}
        mock_get.return_value = mock
        # Should not raise
        fetcher.run()


if __name__ == "__main__":
    unittest.main(verbosity=2)
