# LLM Directory Scraper

A Python CLI that turns any online directory of professionals into a clean, deduplicated dataset, using a **local LLM** (Ollama) instead of hand-written CSS selectors. I built it to map dermatologists in Mexico for a personalized-skincare startup's B2B outreach, but it works on any practitioner directory.

## Problem → solution

Directory sites all paginate differently and change their HTML often, so selector-based scrapers break constantly. This tool sends each page's visible text to a local model that returns structured records, and in `auto` mode the model also decides how to reach the next page (a link or a "load more" button). A second pass looks up public contact details and asks the model to validate each one with a confidence score and the evidence it used.

```
 directory URL ─► Playwright page ─► page text ─► Ollama (JSON records) ─► SQLite (dedup + checkpoint)
                        ▲                                  │
                        └──── LLM picks next page ◄────────┘
 enrich: search engine ─► candidate pages ─► Ollama validates phone/email ─► confidence + evidence
 export: SQLite ─► CSV (UTF-8 BOM, Excel-friendly)
```

## Commands

| Command | What it does |
|---|---|
| `inspect` | Dumps a page (text, links, screenshot) so you can pick selectors. |
| `scrape` | Crawls a directory by URL template (`{page}`, `{state}`) or a "next" selector. |
| `auto` | Give it one URL: the LLM handles pagination and extraction. |
| `enrich` | Finds public contact details per record (Google, DuckDuckGo or Bing) and has the LLM validate them. |
| `export` | Writes a CSV, optionally filtered by minimum confidence. |
| `stats` | Shows record counts. |

## Quickstart

```bash
pip install -r requirements.txt && playwright install chromium
ollama pull <model>                     # any local model with good JSON output; set OLLAMA_MODEL
python cmd_scraper.py auto --url "https://example.com/directory"
python cmd_scraper.py export --table practitioners --out practitioners.csv
```

Configuration is through environment variables: `OLLAMA_HOST`, `OLLAMA_MODEL` and `CMD_DB` (the SQLite path).

## Design decisions

- **Local LLM, no API keys.** Extraction runs on Ollama, so scraped data never leaves the machine and there is no per-page cost.
- **SQLite checkpointing.** Every page and record is saved as it goes, so a crawl can be stopped with Ctrl+C and resumed. Records are deduplicated with a normalized key.
- **Confidence and evidence on every enriched field,** so a human can review low-confidence contacts before anyone uses them.
- **Polite by default.** It checks `robots.txt` and stops if a path is disallowed, adds randomized delays between requests (much longer for search engines), and **never tries to solve or bypass CAPTCHAs**: if a search engine challenges the session, it stops and hands control back to the user.

## Responsible use

This repository contains code only. It ships no scraped data. If you run it, respect each site's terms of service and `robots.txt`, and handle any personal data you collect under the laws that apply to you (for example GDPR in the EU or LFPDPPP in Mexico). Collect only what you need and only for a legitimate purpose.

## Stack

Python · Playwright · Ollama · httpx · SQLite

## License

MIT
