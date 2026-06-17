import requests
import xml.etree.ElementTree as ET
import json
from datetime import datetime, timedelta
from config import PUBMED_BASE_URL, SEARCH_TERM, YEARS_BACK, MAX_RESULTS, SOURCE_CONFIG


def build_date_range():
    end = datetime.now()
    start = end - timedelta(days=365 * YEARS_BACK)
    return start.strftime("%Y/%m/%d"), end.strftime("%Y/%m/%d")


HEADERS = {"User-Agent": "PubMedFetcher/1.0 (k.maniteja6264@gmail.com)"}
NCBI_PARAMS_COMMON = {"tool": "PubMedFetcher", "email": "k.maniteja6264@gmail.com"}


def search_pubmed(term: str, min_date: str, max_date: str) -> list[str]:
    params = {
        **NCBI_PARAMS_COMMON,
        "db": "pubmed",
        "term": term,
        "mindate": min_date,
        "maxdate": max_date,
        "datetype": "pdat",
        "retmax": MAX_RESULTS,
        "retmode": "json",
        "usehistory": "y",
    }
    resp = requests.get(f"{PUBMED_BASE_URL}/esearch.fcgi", params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    ids = data["esearchresult"]["idlist"]
    print(f"Found {data['esearchresult']['count']} total results, fetching {len(ids)}.")
    return ids


def fetch_details(pmids: list[str]) -> list[dict]:
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
    }
    resp = requests.get(f"{PUBMED_BASE_URL}/efetch.fcgi", params={**NCBI_PARAMS_COMMON, **params}, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return parse_xml(resp.text)


def parse_xml(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    articles = []
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        title_el = article.find(".//ArticleTitle")
        abstract_el = article.find(".//AbstractText")
        pub_date = article.find(".//PubDate")
        journal_el = article.find(".//Journal/Title")

        year = pub_date.findtext("Year") if pub_date is not None else None
        month = pub_date.findtext("Month") if pub_date is not None else None

        authors = []
        for author in article.findall(".//Author"):
            last = author.findtext("LastName") or ""
            fore = author.findtext("ForeName") or ""
            if last:
                authors.append(f"{last} {fore}".strip())

        articles.append({
            "pmid": pmid_el.text if pmid_el is not None else None,
            "title": title_el.text if title_el is not None else None,
            "abstract": abstract_el.text if abstract_el is not None else None,
            "journal": journal_el.text if journal_el is not None else None,
            "pub_year": year,
            "pub_month": month,
            "authors": authors,
        })
    return articles


def run():
    print(f"Source config: {json.dumps(SOURCE_CONFIG, indent=2)}\n")
    min_date, max_date = build_date_range()
    print(f"Date range: {min_date} → {max_date}\n")

    pmids = search_pubmed(SEARCH_TERM, min_date, max_date)
    if not pmids:
        print("No results found.")
        return

    articles = fetch_details(pmids)
    output_path = "results.json"
    with open(output_path, "w") as f:
        json.dump(articles, f, indent=2)

    print(f"\nFetched {len(articles)} articles. Saved to {output_path}")
    print("\nSample (first article):")
    if articles:
        sample = articles[0]
        print(f"  PMID    : {sample['pmid']}")
        print(f"  Title   : {sample['title']}")
        print(f"  Journal : {sample['journal']}")
        print(f"  Year    : {sample['pub_year']}")
        print(f"  Authors : {', '.join(sample['authors'][:3])}")


if __name__ == "__main__":
    run()
