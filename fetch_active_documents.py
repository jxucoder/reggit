"""
Fetch documents from Regulations.gov that are open for comment and have many comments.
Usage: python fetch_active_documents.py --api-key YOUR_API_KEY
"""

import requests
import argparse
from datetime import datetime
from typing import Optional


BASE_URL = "https://api.regulations.gov/v4"


def fetch_open_documents(api_key: str, page_size: int = 250) -> list[dict]:
    """Fetch documents currently open for comment."""
    url = f"{BASE_URL}/documents"
    headers = {"X-Api-Key": api_key}
    params = {
        "filter[openForComment]": "true",
        "filter[documentType]": "Proposed Rule,Rule",
        "page[size]": page_size,
        "sort": "-postedDate",
    }

    all_documents = []
    page_number = 1

    while page_number <= 20:  # API limit is 20 pages
        params["page[number]"] = page_number
        response = requests.get(url, headers=headers, params=params)

        if response.status_code == 429:
            print("Rate limit reached. Try again later.")
            break

        response.raise_for_status()
        data = response.json()

        documents = data.get("data", [])
        if not documents:
            break

        all_documents.extend(documents)

        # Check if there are more pages
        meta = data.get("meta", {})
        total_elements = meta.get("totalElements", 0)
        if len(all_documents) >= total_elements:
            break

        page_number += 1
        print(f"Fetched page {page_number - 1}, total documents: {len(all_documents)}")

    return all_documents


def get_document_details(api_key: str, document_id: str) -> Optional[dict]:
    """Get detailed info for a specific document including comment count."""
    url = f"{BASE_URL}/documents/{document_id}"
    headers = {"X-Api-Key": api_key}

    response = requests.get(url, headers=headers)
    if response.status_code != 200:
        return None

    return response.json().get("data", {})


def get_comment_count(api_key: str, object_id: str) -> int:
    """Get the number of comments for a document using its objectId."""
    url = f"{BASE_URL}/comments"
    headers = {"X-Api-Key": api_key}
    params = {
        "filter[commentOnId]": object_id,
        "page[size]": 1,
    }

    response = requests.get(url, headers=headers, params=params)
    if response.status_code != 200:
        return 0

    data = response.json()
    return data.get("meta", {}).get("totalElements", 0)


def format_date(date_str: str) -> str:
    """Format ISO date string to readable format."""
    if not date_str:
        return "N/A"
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d")
    except:
        return date_str


def main():
    parser = argparse.ArgumentParser(description="Fetch active Regulations.gov documents with many comments")
    parser.add_argument("--api-key", required=True, help="Regulations.gov API key")
    parser.add_argument("--min-comments", type=int, default=10, help="Minimum comment count to display (default: 10)")
    parser.add_argument("--limit", type=int, default=50, help="Max documents to check for comments (default: 50)")
    args = parser.parse_args()

    print("Fetching documents open for comment...")
    documents = fetch_open_documents(args.api_key)
    print(f"Found {len(documents)} documents open for comment\n")

    if not documents:
        print("No documents found.")
        return

    # Get comment counts for each document (limited to avoid rate limits)
    print(f"Checking comment counts for up to {args.limit} documents...")
    results = []

    for i, doc in enumerate(documents[:args.limit]):
        attrs = doc.get("attributes", {})
        doc_id = doc.get("id", "")
        object_id = attrs.get("objectId", "")

        if not object_id:
            continue

        comment_count = get_comment_count(args.api_key, object_id)

        results.append({
            "documentId": doc_id,
            "title": attrs.get("title", "Untitled"),
            "agencyId": attrs.get("agencyId", ""),
            "commentEndDate": attrs.get("commentEndDate", ""),
            "postedDate": attrs.get("postedDate", ""),
            "commentCount": comment_count,
            "objectId": object_id,
        })

        if (i + 1) % 10 == 0:
            print(f"  Checked {i + 1}/{min(len(documents), args.limit)} documents...")

    # Sort by comment count descending
    results.sort(key=lambda x: x["commentCount"], reverse=True)

    # Filter and display
    filtered = [r for r in results if r["commentCount"] >= args.min_comments]

    print(f"\n{'='*80}")
    print(f"Documents with {args.min_comments}+ comments (sorted by comment count):")
    print(f"{'='*80}\n")

    if not filtered:
        print(f"No documents found with {args.min_comments}+ comments.")
        print("\nTop 5 documents by comment count:")
        for r in results[:5]:
            print(f"  - {r['documentId']}: {r['commentCount']} comments")
        return

    for r in filtered:
        print(f"Document ID: {r['documentId']}")
        print(f"  Title:        {r['title'][:70]}{'...' if len(r['title']) > 70 else ''}")
        print(f"  Agency:       {r['agencyId']}")
        print(f"  Comments:     {r['commentCount']}")
        print(f"  Posted:       {format_date(r['postedDate'])}")
        print(f"  Comment End:  {format_date(r['commentEndDate'])}")
        print(f"  URL:          https://www.regulations.gov/document/{r['documentId']}")
        print()


if __name__ == "__main__":
    main()
