import argparse
import os
import json
import requests
import pandas as pd
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.progress import track
from rich.prompt import Prompt

load_dotenv()
console = Console()

parser = argparse.ArgumentParser(description="Collect papers for the knowledge graph")
parser.add_argument("--blipbird", action="store_true",
                    help="Use BLIPBIRD_API_KEY. Each page is billed per returned post.")
args = parser.parse_args()
host = "api.blipbird.com" if args.blipbird else "api.twitterapi.io"
key_name = "BLIPBIRD_API_KEY" if args.blipbird else "API_KEY"
key = os.getenv(key_name, "").strip()
if not key:
    parser.error(f"Set {key_name} before collecting posts")
url = f"https://{host}/twitter/tweet/advanced_search"
headers = {"X-API-Key": key}
query = "\"diffusion\" OR \"image generation\" OR \"text to image\" lang:en from:HuggingPapers"
cursor = ""
count = 1
rows = []
seen_cursors = set()

while True:

    console.rule(f"[bold green] Round {count} [/bold green]")

    params = {
        "query": query,
        "queryType": "Top",
        "cursor": cursor
    }

    response = requests.get(url, headers=headers, params=params, timeout=30, allow_redirects=False)
    if response.status_code != 200:
        raise SystemExit(f"Search failed (HTTP {response.status_code}). CSV unchanged.")
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("tweets"), list):
        raise SystemExit("Unexpected search response. CSV unchanged.")

    for t in data.get("tweets", []):
        hashtags = [h["text"] for h in t.get("entities", {}).get("hashtags", [])]
        urls = [u["expanded_url"] for u in t.get("entities", {}).get("urls", [])]
        mentions = [m["screen_name"] for m in t.get("entities", {}).get("user_mentions", [])]

        rows.append({
            "id": t.get("id"),
            "createdAt": t.get("createdAt"),
            "text": t.get("text"),
            "hashtags": ", ".join(hashtags),
            "urls": ", ".join(urls),
            "user_mentions": ", ".join(mentions),
            "retweetCount": t.get("retweetCount"),
            "replyCount": t.get("replyCount"),
            "likeCount": t.get("likeCount"),
            "quoteCount": t.get("quoteCount"),
            "viewCount": t.get("viewCount"),
            "bookmarkCount": t.get("bookmarkCount"),
        })

    count += 1

    if not data.get("has_next_page"):
        break
    cursor = data.get("next_cursor")
    if not cursor or cursor in seen_cursors:
        raise SystemExit("Search cursor did not advance. CSV unchanged.")
    seen_cursors.add(cursor)
    if Prompt.ask("Fetch another page?", choices=["yes", "no"], default="no") != "yes":
        break

if not rows:
    raise SystemExit("No posts found. CSV unchanged.")

df = pd.DataFrame(rows)
df.to_csv("response2.csv", index=False, encoding="utf-8")
console.rule("[bold green] Data saved to response2.csv [/bold green]")