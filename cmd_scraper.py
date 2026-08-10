#!/usr/bin/env python3
"""
CMD Dermatologist Scraper + Contact Enrichment
==============================================

Pipeline:
  1) inspect  -> dump a directory page (text + links + screenshot) so you can find selectors
  2) scrape   -> paginate the CMD directory, send page text to Ollama, get structured records
  3) auto     -> give ONE url; the LLM reads each page, decides how to reach the next
                 page (link or "load more" button) and keeps going until it's done.
                 Works on any practitioner directory, not just CMD. -> table `practitioners`
  4) enrich   -> web-search each doctor/practitioner, pull phone/email, let Ollama validate
  5) export   -> CSV (UTF-8 BOM, import-friendly)

Everything checkpoints to SQLite, so you can Ctrl+C and resume.

Usage:
  python cmd_scraper.py inspect --url "https://cmd.org.mx/directorio"
  python cmd_scraper.py scrape  --url-template "https://cmd.org.mx/directorio?page={page}" --pages 40
  python cmd_scraper.py scrape  --url "https://cmd.org.mx/directorio" --next-selector "a.next"
  python cmd_scraper.py auto    --url "https://any-directory.example.com/practitioners"
  python cmd_scraper.py enrich  --table practitioners --limit 100
  python cmd_scraper.py export  --table practitioners --out practitioners.csv

Requires: pip install -r requirements.txt && playwright install chromium
"""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from playwright.async_api import async_playwright, TimeoutError as PWTimeout

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:26b")
DB_PATH = os.getenv("CMD_DB", "cmd_derms.db")

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

MIN_DELAY = 2.5          # seconds between requests to the same host
MAX_DELAY = 5.0
GOOGLE_MIN_DELAY = 9.0   # Google needs a much slower hand
GOOGLE_MAX_DELAY = 20.0
GOOGLE_DOMAIN = "https://www.google.com.mx"
CHUNK_CHARS = 6000       # max chars of page text per LLM call
NAV_TIMEOUT = 45_000

MX_STATES = [
    "Aguascalientes", "Baja California", "Baja California Sur", "Campeche",
    "Chiapas", "Chihuahua", "Ciudad de México", "Coahuila", "Colima",
    "Durango", "Estado de México", "Guanajuato", "Guerrero", "Hidalgo",
    "Jalisco", "Michoacán", "Morelos", "Nayarit", "Nuevo León", "Oaxaca",
    "Puebla", "Querétaro", "Quintana Roo", "San Luis Potosí", "Sinaloa",
    "Sonora", "Tabasco", "Tamaulipas", "Tlaxcala", "Veracruz", "Yucatán",
    "Zacatecas",
]

# ----------------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    dedupe_key   TEXT UNIQUE,
    nombre       TEXT,
    cedula       TEXT,
    certificado  TEXT,
    vigencia     TEXT,
    ciudad       TEXT,
    estado       TEXT,
    institucion  TEXT,
    source_url   TEXT,
    raw          TEXT,
    scraped_at   TEXT
);

CREATE TABLE IF NOT EXISTS contacts (
    doctor_id    INTEGER,
    telefono     TEXT,
    email        TEXT,
    website      TEXT,
    direccion    TEXT,
    confianza    REAL,
    evidencia    TEXT,
    razon        TEXT,
    enriched_at  TEXT,
    PRIMARY KEY (doctor_id)
);

CREATE TABLE IF NOT EXISTS progress (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS practitioners (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    dedupe_key   TEXT UNIQUE,
    nombre       TEXT,
    especialidad TEXT,
    cedula       TEXT,
    institucion  TEXT,
    ciudad       TEXT,
    estado       TEXT,
    pais         TEXT,
    telefono     TEXT,
    email        TEXT,
    website      TEXT,
    direccion    TEXT,
    otros        TEXT,
    confianza    REAL DEFAULT 0,
    evidencia    TEXT,
    razon        TEXT,
    source_url   TEXT,
    raw          TEXT,
    scraped_at   TEXT,
    enriched_at  TEXT
);
"""


def db_connect(path=DB_PATH):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def set_progress(con, key, value):
    con.execute(
        "INSERT INTO progress(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )
    con.commit()


def get_progress(con, key, default=None):
    row = con.execute("SELECT value FROM progress WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def norm_name(s: str) -> str:
    s = strip_accents((s or "").lower())
    s = re.sub(r"\b(dr|dra|doctor|doctora|med|mc|esp)\.?\b", " ", s)
    s = re.sub(r"[^a-z ]", " ", s)
    return " ".join(s.split())


def dedupe_key(rec: dict) -> str:
    return f"{norm_name(rec.get('nombre',''))}|{strip_accents((rec.get('estado') or '').lower())}"


async def snooze(lo=MIN_DELAY, hi=MAX_DELAY):
    await asyncio.sleep(random.uniform(lo, hi))


def robots_allows(url: str) -> bool:
    """Check robots.txt. Returns True if unknown/unreachable."""
    p = urlparse(url)
    rp = RobotFileParser()
    rp.set_url(f"{p.scheme}://{p.netloc}/robots.txt")
    try:
        rp.read()
    except Exception:
        return True
    try:
        return rp.can_fetch(USER_AGENT, url)
    except Exception:
        return True


def chunks(text: str, size=CHUNK_CHARS, overlap=300):
    if len(text) <= size:
        return [text]
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out


# ----------------------------------------------------------------------------
# Ollama
# ----------------------------------------------------------------------------

async def ollama_json(system: str, prompt: str, model=OLLAMA_MODEL,
                      host=OLLAMA_HOST, timeout=300.0):
    """Call Ollama /api/chat with format=json. Returns parsed dict or None."""
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(f"{host}/api/chat", json=payload)
            r.raise_for_status()
            content = r.json()["message"]["content"]
    except Exception as e:
        print(f"  [ollama] error: {e}", file=sys.stderr)
        return None

    content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        print("  [ollama] unparseable JSON response", file=sys.stderr)
        return None


async def check_ollama(model=OLLAMA_MODEL, host=OLLAMA_HOST):
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{host}/api/tags")
            r.raise_for_status()
            tags = [m["name"] for m in r.json().get("models", [])]
    except Exception as e:
        sys.exit(f"Cannot reach Ollama at {host}: {e}\nIs `ollama serve` running?")
    if not any(t.split(":")[0] == model.split(":")[0] for t in tags):
        print(f"WARNING: model '{model}' not in {tags}. Run: ollama pull {model}")
    return True


EXTRACT_SYSTEM = """Eres un extractor de datos. Recibes el texto plano de una página \
del directorio del Consejo Mexicano de Dermatología. Devuelves ÚNICAMENTE JSON válido.

Formato exacto:
{"registros":[{"nombre":"","cedula":"","certificado":"","vigencia":"","ciudad":"","estado":"","institucion":""}]}

Reglas:
- Un objeto por médico listado. Si no hay médicos, devuelve {"registros":[]}.
- Copia los valores TAL CUAL aparecen. Nunca inventes ni completes datos.
- Si un campo no aparece en el texto, usa cadena vacía "".
- Ignora encabezados, menús, pies de página, avisos legales y paginación.
- "nombre" = nombre completo del médico sin títulos (sin Dr./Dra.).
"""


async def llm_extract_records(page_text: str, source_url: str, model, host):
    records = []
    for part in chunks(page_text):
        data = await ollama_json(
            EXTRACT_SYSTEM,
            f"Texto de la página ({source_url}):\n\n{part}",
            model=model, host=host,
        )
        if not data:
            continue
        for r in data.get("registros", []) or []:
            if isinstance(r, dict) and (r.get("nombre") or "").strip():
                r["source_url"] = source_url
                records.append(r)
    return records


EXTRACT_SYSTEM_GENERIC = """Eres un extractor de datos. Recibes el texto visible de una \
página de un directorio de profesionales (médicos, dermatólogos, esteticistas, u otro \
tipo de practicante). Devuelves ÚNICAMENTE JSON válido.

Formato exacto:
{"registros":[{"nombre":"","especialidad":"","cedula":"","institucion":"","ciudad":"",
"estado":"","pais":"","telefono":"","email":"","website":"","direccion":"","otros":""}]}

Reglas:
- Un objeto por profesional listado en esta página. Si no hay profesionales, devuelve {"registros":[]}.
- Copia los valores TAL CUAL aparecen en el texto. Nunca inventes ni completes datos.
- Si un campo no aparece en el texto, usa cadena vacía "".
- "otros": cualquier dato relevante adicional que no encaje en los campos anteriores (breve).
- Ignora menús, encabezados, pies de página, avisos legales, publicidad y controles de paginación.
- "nombre" = nombre completo del profesional. Si no estás seguro de si un título forma parte
  del nombre, prioriza no perder información y deja el texto tal cual aparece.
"""


async def llm_extract_records_generic(page_text: str, source_url: str, model, host):
    records = []
    for part in chunks(page_text):
        data = await ollama_json(
            EXTRACT_SYSTEM_GENERIC,
            f"Texto de la página ({source_url}):\n\n{part}",
            model=model, host=host,
        )
        if not data:
            continue
        for r in data.get("registros", []) or []:
            if isinstance(r, dict) and (r.get("nombre") or "").strip():
                r["source_url"] = source_url
                records.append(r)
    return records


def dedupe_key_generic(rec: dict) -> str:
    loc = strip_accents((rec.get("ciudad") or rec.get("estado") or "").lower())
    return f"{norm_name(rec.get('nombre',''))}|{loc}"


def save_practitioners(con, records):
    new = 0
    for r in records:
        key = dedupe_key_generic(r)
        if not key.strip("|"):
            continue
        try:
            con.execute(
                """INSERT INTO practitioners
                   (dedupe_key,nombre,especialidad,cedula,institucion,ciudad,estado,pais,
                    telefono,email,website,direccion,otros,source_url,raw,scraped_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (key, r.get("nombre", "").strip(), r.get("especialidad", ""),
                 r.get("cedula", ""), r.get("institucion", ""), r.get("ciudad", ""),
                 r.get("estado", ""), r.get("pais", ""), r.get("telefono", ""),
                 r.get("email", ""), r.get("website", ""), r.get("direccion", ""),
                 r.get("otros", ""), r.get("source_url", ""),
                 json.dumps(r, ensure_ascii=False), now()),
            )
            new += 1
        except sqlite3.IntegrityError:
            pass  # already have this practitioner
    con.commit()
    return new


VALIDATE_SYSTEM = """Eres un verificador de datos de contacto profesional. Recibes el \
nombre de un dermatólogo certificado en México y fragmentos de páginas web públicas.
Devuelves ÚNICAMENTE JSON válido con este formato:

{"telefono":"","email":"","website":"","direccion":"","confianza":0.0,"razon":""}

Reglas:
- Solo usa datos que aparezcan literalmente en los fragmentos. NUNCA inventes.
- Elige el teléfono/email del consultorio de ESE médico, no de directorios genéricos,
  agregadores, aseguradoras ni de otro médico con nombre parecido.
- "confianza": 0.0 a 1.0. Usa <0.5 si no estás seguro de que sea la misma persona.
- Si no hay evidencia clara, devuelve campos vacíos y confianza 0.0.
- "razon": una frase corta explicando en qué te basaste.
"""

# ----------------------------------------------------------------------------
# Browser
# ----------------------------------------------------------------------------

async def new_context(pw, headful=False, profile_dir=None):
    """If profile_dir is set, use a persistent profile: cookies and the Google
    consent choice survive across runs, which cuts how often you get challenged."""
    opts = dict(
        user_agent=USER_AGENT,
        locale="es-MX",
        timezone_id="America/Mexico_City",
        viewport={"width": 1366, "height": 900},
    )
    if profile_dir:
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
        ctx = await pw.chromium.launch_persistent_context(
            profile_dir, headless=not headful, **opts
        )
        browser = None
    else:
        browser = await pw.chromium.launch(headless=not headful)
        ctx = await browser.new_context(**opts)
    ctx.set_default_timeout(NAV_TIMEOUT)
    # Skip heavy assets we never look at
    await ctx.route(
        re.compile(r"\.(png|jpe?g|gif|webp|svg|woff2?|ttf|mp4)(\?.*)?$"),
        lambda route: asyncio.ensure_future(route.abort()),
    )
    return browser, ctx


async def close_all(browser, ctx):
    if browser is not None:
        await browser.close()
    else:
        await ctx.close()


async def get_page(ctx):
    """Persistent contexts open with a blank page already; reuse it."""
    return ctx.pages[0] if ctx.pages else await ctx.new_page()


async def page_payload(page, container=None):
    """Return (visible_text, [(text, href)]) for the page or a container."""
    target = page.locator(container) if container else page.locator("body")
    try:
        text = await target.first.inner_text(timeout=15_000)
    except PWTimeout:
        text = await page.locator("body").inner_text()
    links = await page.eval_on_selector_all(
        "a[href]",
        "els => els.map(e => [e.innerText.trim().slice(0,120), e.href]).filter(x => x[0])",
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, links


# ----------------------------------------------------------------------------
# Command: inspect
# ----------------------------------------------------------------------------

async def cmd_inspect(args):
    async with async_playwright() as pw:
        browser, ctx = await new_context(pw, headful=args.headful)
        page = await get_page(ctx)
        await page.goto(args.url, wait_until="domcontentloaded")
        if args.wait_for:
            await page.wait_for_selector(args.wait_for)
        await page.wait_for_timeout(3000)

        text, links = await page_payload(page)
        os.makedirs("inspect", exist_ok=True)
        with open("inspect/page.txt", "w", encoding="utf-8") as f:
            f.write(text)
        with open("inspect/links.json", "w", encoding="utf-8") as f:
            json.dump(links, f, ensure_ascii=False, indent=2)
        with open("inspect/page.html", "w", encoding="utf-8") as f:
            f.write(await page.content())
        await page.screenshot(path="inspect/page.png", full_page=True)

        print(text[:3000])
        print("\n--- saved: inspect/page.txt, page.html, links.json, page.png ---")
        print(f"text length: {len(text)} chars | links: {len(links)}")
        if args.headful:
            input("Press Enter to close the browser...")
        await close_all(browser, ctx)


# ----------------------------------------------------------------------------
# Command: scrape
# ----------------------------------------------------------------------------

def save_records(con, records):
    new = 0
    for r in records:
        key = dedupe_key(r)
        if not key.strip("|"):
            continue
        try:
            con.execute(
                """INSERT INTO doctors
                   (dedupe_key,nombre,cedula,certificado,vigencia,ciudad,estado,
                    institucion,source_url,raw,scraped_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (key, r.get("nombre", "").strip(), r.get("cedula", ""),
                 r.get("certificado", ""), r.get("vigencia", ""), r.get("ciudad", ""),
                 r.get("estado", ""), r.get("institucion", ""), r.get("source_url", ""),
                 json.dumps(r, ensure_ascii=False), now()),
            )
            new += 1
        except sqlite3.IntegrityError:
            pass  # already have this doctor
    con.commit()
    return new


async def scrape_one_page(page, url, con, args):
    await page.goto(url, wait_until="domcontentloaded")
    if args.wait_for:
        try:
            await page.wait_for_selector(args.wait_for, timeout=20_000)
        except PWTimeout:
            print("  wait_for selector never appeared")
    await page.wait_for_timeout(1500)
    text, _ = await page_payload(page, args.container)
    if len(text.strip()) < 80:
        print("  empty page, stopping")
        return 0
    recs = await llm_extract_records(text, url, args.model, args.host)
    added = save_records(con, recs)
    print(f"  extracted {len(recs)} | new {added}")
    return len(recs)


async def cmd_scrape(args):
    await check_ollama(args.model, args.host)
    con = db_connect(args.db)

    seed = args.url or args.url_template.replace("{page}", str(args.start))
    if not args.ignore_robots and not robots_allows(seed):
        sys.exit("robots.txt disallows this path. Re-run with --ignore-robots only if "
                 "you have permission from the site owner.")

    async with async_playwright() as pw:
        browser, ctx = await new_context(pw, headful=args.headful)
        page = await get_page(ctx)

        if args.url_template:
            states = args.states.split(",") if args.states else [None]
            for state in states:
                start = int(get_progress(con, f"page:{state}", args.start))
                for n in range(start, args.start + args.pages):
                    url = args.url_template.replace("{page}", str(n))
                    if state:
                        url = url.replace("{state}", quote_plus(state))
                    print(f"[{state or 'all'}] page {n}: {url}")
                    try:
                        found = await scrape_one_page(page, url, con, args)
                    except Exception as e:
                        print(f"  error: {e}")
                        found = 0
                    set_progress(con, f"page:{state}", n + 1)
                    if found == 0 and args.stop_on_empty:
                        break
                    await snooze(args.delay, args.delay * 2)
        else:
            url = args.url
            for n in range(args.pages):
                print(f"page {n + 1}: {url}")
                try:
                    await scrape_one_page(page, url, con, args)
                except Exception as e:
                    print(f"  error: {e}")
                if not args.next_selector:
                    break
                nxt = page.locator(args.next_selector).first
                if await nxt.count() == 0 or not await nxt.is_enabled():
                    print("no next button, done")
                    break
                await nxt.click()
                await page.wait_for_load_state("domcontentloaded")
                await snooze(args.delay, args.delay * 2)
                url = page.url

        await close_all(browser, ctx)

    total = con.execute("SELECT COUNT(*) c FROM doctors").fetchone()["c"]
    print(f"\nTotal doctors in DB: {total}")


# ----------------------------------------------------------------------------
# Command: auto — just give a URL, the LLM figures out the rest
# ----------------------------------------------------------------------------

NAV_SYSTEM = """Eres un asistente que decide cómo avanzar a la siguiente página de un \
directorio web de profesionales para poder seguir extrayendo toda la lista. Se te da el \
texto visible de la página actual y una lista numerada de elementos utilizables para \
avanzar (enlaces con URL, o botones sin URL en los que hay que hacer clic).

Devuelve ÚNICAMENTE JSON con este formato:
{"has_more": true/false, "index": <numero o null>, "reason": ""}

Reglas:
- Elige el elemento que con mayor probabilidad lleva a la SIGUIENTE página de resultados
  del LISTADO (paginación numerada posterior a la actual, "Siguiente", "Next", "Cargar más",
  "Ver más", flecha ">"). NUNCA elijas un enlace al perfil individual de un profesional,
  a la página de inicio, a redes sociales, a "página anterior" o a filtros/categorías.
- Si la página actual ya parece ser la última (no hay indicios de más resultados, el
  control de "siguiente" está deshabilitado o ausente, o el listado se repite), devuelve
  has_more:false, index:null.
- Ante la duda, prefiere has_more:false antes que arriesgarte a repetir contenido.
"""


def nav_prompt(page_text: str, candidates: list) -> str:
    lines = []
    for i, c in enumerate(candidates):
        if c["type"] == "link":
            lines.append(f'{i}: [enlace] "{c["text"]}" -> {c["href"]}')
        else:
            lines.append(f'{i}: [boton/clic] "{c["text"]}"')
    return (
        f"Texto visible de la página actual (resumen):\n{page_text[:2500]}\n\n"
        f"Elementos disponibles para avanzar:\n" + "\n".join(lines)
    )


NAV_BUTTON_SELECTOR = "button, [role='button'], a:not([href])"
NAV_SKIP_HREF = re.compile(r"^(mailto:|tel:|javascript:)", re.I)


async def build_nav_candidates(page, base_domain: str, max_candidates=80):
    """Collect same-domain links and clickable non-link elements as candidate
    'go to next page' actions. Buttons are referenced by DOM index (re-queried
    with the same selector at click time) since element handles can't be
    serialized to the LLM."""
    candidates = []
    seen = set()

    try:
        raw_links = await page.eval_on_selector_all(
            "a[href]",
            "els => els.map(e => ({text: e.innerText.trim().slice(0,90), href: e.href}))",
        )
    except Exception:
        raw_links = []
    for item in raw_links:
        href, text = item.get("href"), item.get("text")
        if not href or not text or NAV_SKIP_HREF.match(href):
            continue
        netloc = urlparse(href).netloc
        if netloc and netloc != base_domain:
            continue
        if href in seen:
            continue
        seen.add(href)
        candidates.append({"type": "link", "text": text, "href": href})
        if len(candidates) >= max_candidates:
            return candidates

    try:
        raw_buttons = await page.eval_on_selector_all(
            NAV_BUTTON_SELECTOR,
            "els => els.map(e => e.innerText.trim().slice(0,90))",
        )
    except Exception:
        raw_buttons = []
    for i, text in enumerate(raw_buttons):
        if not text:
            continue
        candidates.append({"type": "button", "text": text, "index": i})
        if len(candidates) >= max_candidates:
            break

    return candidates


async def cmd_auto(args):
    await check_ollama(args.model, args.host)
    con = db_connect(args.db)
    if not args.ignore_robots and not robots_allows(args.url):
        sys.exit("robots.txt disallows this path. Re-run with --ignore-robots only if "
                 "you have permission from the site owner.")

    base_domain = urlparse(args.url).netloc

    async with async_playwright() as pw:
        browser, ctx = await new_context(pw, headful=args.headful,
                                         profile_dir=args.profile_dir)
        page = await get_page(ctx)

        current_url = args.url
        need_goto = True
        visited_urls = set()
        seen_signatures = set()
        total_new = 0

        for i in range(1, args.max_pages + 1):
            if need_goto:
                print(f"[{i}/{args.max_pages}] {current_url}")
                try:
                    await page.goto(current_url, wait_until="domcontentloaded")
                except Exception as e:
                    print(f"  navigation failed: {e}")
                    break
                if args.wait_for:
                    try:
                        await page.wait_for_selector(args.wait_for, timeout=20_000)
                    except PWTimeout:
                        pass
                await page.wait_for_timeout(1500)
            else:
                print(f"[{i}/{args.max_pages}] (after click) {page.url}")

            visited_urls.add(page.url)
            text, _ = await page_payload(page, args.container)
            sig = hashlib.sha1(text[:2000].encode("utf-8", "ignore")).hexdigest()
            if sig in seen_signatures:
                print("  content matches an earlier page, stopping (loop guard)")
                break
            seen_signatures.add(sig)

            if len(text.strip()) < 80:
                print("  empty page, stopping")
                break

            recs = await llm_extract_records_generic(text, page.url, args.model, args.host)
            added = save_practitioners(con, recs)
            total_new += added
            print(f"  extracted {len(recs)} | new {added} | total new so far {total_new}")

            candidates = await build_nav_candidates(page, base_domain)
            if not candidates:
                print("  no navigation candidates on page, stopping")
                break

            decision = await ollama_json(
                NAV_SYSTEM, nav_prompt(text, candidates), model=args.model, host=args.host
            )
            if not decision or not decision.get("has_more") or decision.get("index") is None:
                print(f"  LLM: no more pages ({(decision or {}).get('reason', '')})")
                break

            idx = decision["index"]
            if not isinstance(idx, int) or not (0 <= idx < len(candidates)):
                print("  LLM returned an invalid index, stopping")
                break
            cand = candidates[idx]
            print(f"  next -> [{cand['type']}] {cand['text'][:60]!r} :: {decision.get('reason', '')}")

            if cand["type"] == "link":
                if cand["href"] in visited_urls:
                    print("  next link already visited, stopping (loop guard)")
                    break
                current_url = cand["href"]
                need_goto = True
            else:
                try:
                    await page.locator(NAV_BUTTON_SELECTOR).nth(cand["index"]).click(timeout=8000)
                    await page.wait_for_load_state("domcontentloaded")
                    await page.wait_for_timeout(1500)
                except Exception as e:
                    print(f"  click failed: {e}, stopping")
                    break
                need_goto = False

            await snooze(args.delay, args.delay * 2)

        await close_all(browser, ctx)

    total = con.execute("SELECT COUNT(*) c FROM practitioners").fetchone()["c"]
    print(f"\nTotal practitioners in DB: {total}")


# ----------------------------------------------------------------------------
# Command: enrich
# ----------------------------------------------------------------------------

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?:\+?52[\s\-.]?)?(?:1[\s\-.]?)?(?:\(?\d{2,3}\)?[\s\-.]?)\d{3,4}[\s\-.]?\d{4}"
)

JUNK_EMAIL = re.compile(
    r"(sentry|wixpress|example\.|\.png|\.jpg|\.gif|domain\.com|email\.com|"
    r"yourdomain|sentry\.io|godaddy|cloudflare)", re.I
)


def clean_phones(text):
    out = []
    for raw in PHONE_RE.findall(text):
        digits = re.sub(r"\D", "", raw)
        digits = digits[2:] if digits.startswith("52") and len(digits) > 10 else digits
        digits = digits[1:] if len(digits) == 11 and digits.startswith("1") else digits
        if len(digits) == 10 and digits[0] in "23456789":
            formatted = f"{digits[:2]} {digits[2:6]} {digits[6:]}"
            if formatted not in out:
                out.append(formatted)
    return out[:8]


def clean_emails(text):
    out = []
    for e in EMAIL_RE.findall(text):
        e = e.strip(".").lower()
        if JUNK_EMAIL.search(e) or len(e) > 60:
            continue
        if e not in out:
            out.append(e)
    return out[:8]


class GoogleBlocked(Exception):
    """Google served a challenge instead of results."""


SKIP_DOMAINS = (
    "google.", "duckduckgo.com", "bing.com", "microsoft.com", "youtube.com",
    "facebook.com", "instagram.com", "twitter.com", "x.com", "linkedin.com",
    "tiktok.com", "pinterest.", "wikipedia.org", "translate.goog",
)

CONSENT_LABELS = [
    "Rechazar todo", "Reject all", "Rechazar",
    "Aceptar todo", "Accept all", "Acepto",  # fallback only
]


async def handle_google_consent(page):
    """Dismiss the EU/MX consent interstitial. Prefers 'Rechazar todo' —
    declining non-essential cookies is both the privacy-safe and the
    lower-tracking option for a scraping profile."""
    for label in CONSENT_LABELS:
        for frame in [page] + page.frames:
            try:
                btn = frame.get_by_role("button", name=re.compile(label, re.I))
                if await btn.count() > 0:
                    await btn.first.click(timeout=4000)
                    await page.wait_for_timeout(1200)
                    print(f"    consent dialog: clicked '{label}'")
                    return True
            except Exception:
                continue
    return False


async def detect_google_block(page):
    """True if Google is showing a CAPTCHA / 'unusual traffic' wall."""
    if "/sorry/" in page.url or "captcha" in page.url.lower():
        return True
    try:
        body = (await page.locator("body").inner_text(timeout=5000)).lower()
    except Exception:
        return False
    signals = [
        "unusual traffic", "tráfico inusual", "trafico inusual",
        "systems have detected", "no eres un robot", "not a robot",
        "verifica que eres", "our systems have detected",
    ]
    return any(s in body for s in signals)


async def google_search(page, query, max_results=4, headful=False, pause_on_block=True):
    """Query Google, return [(title, url, snippet)]. Raises GoogleBlocked on a challenge.

    This script does NOT attempt to solve or bypass CAPTCHAs. If Google
    challenges the session, it stops and hands the browser back to you.
    """
    url = f"{GOOGLE_DOMAIN}/search?q={quote_plus(query)}&hl=es&gl=mx&num=10"
    await page.goto(url, wait_until="domcontentloaded")
    await page.wait_for_timeout(random.uniform(900, 1800))

    if await detect_google_block(page):
        await handle_google_consent(page)
    if "consent." in page.url or await page.locator("form[action*='consent']").count():
        await handle_google_consent(page)
        await page.wait_for_timeout(1000)

    if await detect_google_block(page):
        if headful and pause_on_block:
            print("\n    !! Google is showing a verification challenge.")
            print("    Solve it yourself in the open browser window, then come back.")
            input("    Press Enter once the results page is visible... ")
            if await detect_google_block(page):
                raise GoogleBlocked("still challenged after manual step")
        else:
            raise GoogleBlocked(
                "Google challenged this session. Re-run with --headful "
                "--profile-dir ./gprofile so you can clear it yourself, and "
                "raise --delay."
            )

    js = """
    () => {
      const out = [];
      const seen = new Set();
      const roots = document.querySelectorAll('#search a h3, #rso a h3');
      for (const h of roots) {
        const a = h.closest('a');
        if (!a || !a.href || seen.has(a.href)) continue;
        seen.add(a.href);
        const block = a.closest('div[data-hveid]') || a.closest('div.g') || a.parentElement;
        out.push([h.innerText.trim(), a.href, (block ? block.innerText : '').slice(0, 500)]);
      }
      return out;
    }
    """
    try:
        hits = await page.evaluate(js)
    except Exception as e:
        print(f"    SERP parse failed: {e}")
        hits = []

    if not hits:
        # Layout changed or zero results — fall back to any external link
        try:
            hits = await page.eval_on_selector_all(
                "a[href^='http']",
                "els => els.map(e => [e.innerText.trim().slice(0,120), e.href, ''])",
            )
        except Exception:
            hits = []

    clean = []
    for title, href, snippet in hits:
        if not title or any(d in href for d in SKIP_DOMAINS):
            continue
        clean.append((title, href, snippet))
        if len(clean) >= max_results:
            break
    return clean


async def search_results(page, query, engine="google", max_results=4,
                         headful=False):
    """Dispatch to the chosen engine. Returns [(title, url, snippet)]."""
    if engine == "google":
        return await google_search(page, query, max_results, headful=headful)

    if engine == "ddg":
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        sel = "a.result__a"
    else:
        url = f"https://www.bing.com/search?q={quote_plus(query)}&setlang=es"
        sel = "h2 > a"
    try:
        await page.goto(url, wait_until="domcontentloaded")
        await page.wait_for_timeout(1200)
        hits = await page.eval_on_selector_all(
            sel, "els => els.map(e => [e.innerText.trim(), e.href, ''])"
        )
    except Exception as e:
        print(f"    search failed: {e}")
        return []
    clean = []
    for title, href, snippet in hits:
        if any(d in href for d in SKIP_DOMAINS):
            continue
        clean.append((title, href, snippet))
        if len(clean) >= max_results:
            break
    return clean


async def harvest_page(page, url, max_chars=4000):
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=25_000)
        await page.wait_for_timeout(1000)
        text = await page.locator("body").inner_text()
        html = await page.content()
    except Exception:
        return "", [], []
    mailtos = re.findall(r"mailto:([^\"'?>\s]+)", html)
    tels = re.findall(r"tel:([^\"'?>\s]+)", html)
    text = re.sub(r"\n{3,}", "\n\n", text)[:max_chars]
    emails = clean_emails(text + " " + " ".join(mailtos))
    phones = clean_phones(text + " " + " ".join(tels))
    return text, emails, phones


WANTED_FIELDS = ["telefono", "email", "website", "direccion"]

DIRECTORY_SITES = (
    "site:doctoralia.com.mx OR site:topdoctors.mx OR site:saludiario.com "
    "OR site:doctoranytime.mx OR site:agendarcita.com"
)


def missing_fields(known):
    return [f for f in WANTED_FIELDS if not (known.get(f) or "").strip()]


def profession_label(doc) -> str:
    """doctors rows have no 'especialidad' column; practitioners rows might.
    Falls back to the CMD-era default so existing behavior is unchanged."""
    try:
        esp = (doc["especialidad"] or "").strip()
    except (IndexError, KeyError):
        esp = ""
    return esp or "dermatólogo"


def build_queries(doc, missing, max_queries=4):
    """One targeted query per gap — generic queries bury the phone number."""
    name = doc["nombre"]
    where = doc["ciudad"] or doc["estado"] or "México"
    profesion = profession_label(doc)
    qs = []
    if "telefono" in missing:
        qs.append(f'"{name}" {profesion} {where} teléfono consultorio')
    if "email" in missing:
        qs.append(f'"{name}" {profesion} {where} correo electrónico contacto')
    if "direccion" in missing or "website" in missing:
        qs.append(f'"{name}" {profesion} {where} dirección consultorio horarios')
    qs.append(f'"{name}" {profesion} {DIRECTORY_SITES}')
    if not qs:
        qs = [f'"{name}" {profesion} {where}']
    # dedupe, preserve order
    seen, out = set(), []
    for q in qs:
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out[:max_queries]


async def enrich_doctor(page, doc, args, known=None):
    known = known or {}
    missing = missing_fields(known)
    if not missing:
        return None

    name = doc["nombre"]
    queries = build_queries(doc, missing, args.max_queries)
    print(f"  gaps: {', '.join(missing)}")

    evidence, blocks, visited = [], [], set()

    for qi, query in enumerate(queries, 1):
        print(f"  [q{qi}] {query}")
        try:
            hits = await search_results(page, query, args.engine,
                                        max_results=args.max_sources + 2,
                                        headful=args.headful)
        except GoogleBlocked as e:
            raise  # bubble up so cmd_enrich can stop cleanly
        if not hits:
            print("    no results")
            continue

        # SERP snippets alone often carry the phone number — keep them.
        serp = "\n".join(f"{t} | {u}\n{s}" for t, u, s in hits if s)
        if serp:
            blocks.append(
                f"--- RESULTADOS DE BUSQUEDA (consulta: {query})\n{serp[:2000]}\n"
            )

        opened = 0
        for title, url, _snip in hits:
            if url in visited or opened >= args.max_sources:
                continue
            visited.add(url)
            await snooze(1.5, 3.0)
            text, emails, phones = await harvest_page(page, url)
            if not text:
                continue
            opened += 1
            evidence.append(url)
            blocks.append(
                f"--- FUENTE: {url}\nTITULO: {title}\n"
                f"EMAILS DETECTADOS: {emails}\nTELEFONOS DETECTADOS: {phones}\n"
                f"TEXTO:\n{text[:2200]}\n"
            )

        if qi < len(queries):
            await snooze(args.delay, args.delay * 1.8)

    if not blocks:
        return None

    corpus = "\n".join(blocks)[:14000]
    verdict = await ollama_json(
        VALIDATE_SYSTEM,
        f"Médico: {name}\nCiudad: {doc['ciudad']}\nEstado: {doc['estado']}\n"
        f"Datos que faltan: {', '.join(missing)}\n"
        f"Datos ya confirmados: {json.dumps({k: v for k, v in known.items() if v}, ensure_ascii=False)}\n\n"
        + corpus,
        model=args.model, host=args.host,
    )
    if not verdict:
        return None
    verdict["_evidencia"] = ", ".join(dict.fromkeys(evidence))
    return verdict


async def cmd_enrich(args):
    await check_ollama(args.model, args.host)
    con = db_connect(args.db)
    table = args.table

    if table == "practitioners":
        if args.refill:
            rows = con.execute(
                """SELECT * FROM practitioners
                   WHERE telefono='' OR email='' OR COALESCE(confianza,0) < ?
                   ORDER BY confianza ASC, id LIMIT ?""",
                (args.refill_below, args.limit),
            ).fetchall()
        else:
            rows = con.execute(
                """SELECT * FROM practitioners
                   WHERE enriched_at IS NULL OR enriched_at=''
                   ORDER BY id LIMIT ?""",
                (args.limit,),
            ).fetchall()
    elif args.refill:
        # revisit rows that came back partially empty
        rows = con.execute(
            """SELECT d.* FROM doctors d
               JOIN contacts c ON c.doctor_id = d.id
               WHERE c.telefono='' OR c.email='' OR c.confianza < ?
               ORDER BY c.confianza DESC, d.id LIMIT ?""",
            (args.refill_below, args.limit),
        ).fetchall()
    else:
        rows = con.execute(
            """SELECT d.* FROM doctors d
               LEFT JOIN contacts c ON c.doctor_id = d.id
               WHERE c.doctor_id IS NULL
               ORDER BY d.id LIMIT ?""",
            (args.limit,),
        ).fetchall()

    if not rows:
        print("Nothing left to enrich.")
        return
    print(f"Enriching {len(rows)} {table} via {args.engine} "
          f"(~{args.delay:.0f}-{args.delay * 2:.0f}s between steps)\n")

    done = 0
    async with async_playwright() as pw:
        browser, ctx = await new_context(pw, headful=args.headful,
                                         profile_dir=args.profile_dir)
        page = await get_page(ctx)
        try:
            for i, doc in enumerate(rows, 1):
                print(f"[{i}/{len(rows)}] {doc['nombre']} — {doc['ciudad'] or doc['estado']}")

                if table == "practitioners":
                    known = {k: (doc[k] or "") for k in WANTED_FIELDS}
                    prev_conf = float(doc["confianza"] or 0)
                    prev_evidencia = doc["evidencia"] or ""
                else:
                    prev = con.execute(
                        "SELECT * FROM contacts WHERE doctor_id=?", (doc["id"],)
                    ).fetchone()
                    known = {k: (prev[k] or "") for k in WANTED_FIELDS} if prev else {}
                    prev_conf = float(prev["confianza"]) if prev else 0.0
                    prev_evidencia = prev["evidencia"] if prev else ""

                if not missing_fields(known):
                    print("  already complete, skipping")
                    continue

                try:
                    v = await enrich_doctor(page, doc, args, known)
                except GoogleBlocked as e:
                    print(f"\nStopping: {e}")
                    print("Progress is saved. Wait a while, then resume the same command.")
                    break
                except Exception as e:
                    print(f"  error: {e}")
                    v = None

                v = v or {}
                # only fill gaps; never overwrite something already confirmed
                merged = {f: (known.get(f) or v.get(f) or "") for f in WANTED_FIELDS}
                conf = max(float(v.get("confianza") or 0), prev_conf)
                ev = ", ".join(filter(None, [prev_evidencia, v.get("_evidencia", "")]))

                if table == "practitioners":
                    con.execute(
                        """UPDATE practitioners
                           SET telefono=?, email=?, website=?, direccion=?,
                               confianza=?, evidencia=?, razon=?, enriched_at=?
                           WHERE id=?""",
                        (merged["telefono"], merged["email"], merged["website"],
                         merged["direccion"], conf, ev[:2000], v.get("razon", ""),
                         now(), doc["id"]),
                    )
                else:
                    con.execute(
                        """INSERT OR REPLACE INTO contacts
                           (doctor_id,telefono,email,website,direccion,confianza,
                            evidencia,razon,enriched_at)
                           VALUES (?,?,?,?,?,?,?,?,?)""",
                        (doc["id"], merged["telefono"], merged["email"],
                         merged["website"], merged["direccion"], conf,
                         ev[:2000], v.get("razon", ""), now()),
                    )
                con.commit()
                done += 1
                print(f"  -> tel={merged['telefono'] or '-'} "
                      f"mail={merged['email'] or '-'} conf={conf:.2f}")
                await snooze(args.delay, args.delay * 2)
        finally:
            await close_all(browser, ctx)

    print(f"\nProcessed {done} {table}. Run `stats` to see coverage.")


# ----------------------------------------------------------------------------
# Command: export
# ----------------------------------------------------------------------------

def cmd_export(args):
    con = db_connect(args.db)

    if args.table == "practitioners":
        rows = con.execute(
            """SELECT nombre, especialidad, cedula, institucion, ciudad, estado, pais,
                      telefono, email, website, direccion, otros, confianza, razon,
                      evidencia, source_url
               FROM practitioners
               WHERE COALESCE(confianza,0) >= ?
               ORDER BY estado, nombre""",
            (args.min_confidence,),
        ).fetchall()
        header = ["Nombre", "Especialidad", "Cedula", "Institucion", "Ciudad", "Estado",
                   "Pais", "Telefono", "Email", "Website", "Direccion", "Otros",
                   "Confianza", "Razon", "Evidencia", "FuenteURL"]
    else:
        rows = con.execute(
            """SELECT d.nombre, d.cedula, d.certificado, d.vigencia, d.ciudad, d.estado,
                      d.institucion, c.telefono, c.email, c.website, c.direccion,
                      c.confianza, c.razon, c.evidencia, d.source_url
               FROM doctors d LEFT JOIN contacts c ON c.doctor_id = d.id
               WHERE COALESCE(c.confianza,0) >= ?
               ORDER BY d.estado, d.nombre""",
            (args.min_confidence,),
        ).fetchall()
        header = ["Nombre", "Cedula", "Certificado", "Vigencia", "Ciudad", "Estado",
                   "Institucion", "Telefono", "Email", "Website", "Direccion",
                   "Confianza", "Razon", "Evidencia", "FuenteCMD"]

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([r[k] if r[k] is not None else "" for k in r.keys()])
    print(f"Wrote {len(rows)} rows -> {args.out}")


def cmd_stats(args):
    con = db_connect(args.db)
    def q(sql):
        return con.execute(sql).fetchone()[0]

    print("=== doctors (CMD directory: `scrape` + `enrich`) ===")
    print("doctors:          %d" % q("SELECT COUNT(*) FROM doctors"))
    print("enrich attempted: %d" % q("SELECT COUNT(*) FROM contacts"))
    print("with phone:       %d" % q("SELECT COUNT(*) FROM contacts WHERE telefono!=''"))
    print("with email:       %d" % q("SELECT COUNT(*) FROM contacts WHERE email!=''"))
    print("confidence >=0.6: %d" % q("SELECT COUNT(*) FROM contacts WHERE confianza>=0.6"))
    print("\nBy state:")
    for r in con.execute(
        "SELECT estado, COUNT(*) c FROM doctors GROUP BY estado ORDER BY c DESC LIMIT 15"
    ):
        print(f"  {r['estado'] or '(sin estado)':<22} {r['c']}")

    print("\n=== practitioners (`auto` mode) ===")
    print("practitioners:    %d" % q("SELECT COUNT(*) FROM practitioners"))
    print("with phone:       %d" % q("SELECT COUNT(*) FROM practitioners WHERE telefono!=''"))
    print("with email:       %d" % q("SELECT COUNT(*) FROM practitioners WHERE email!=''"))
    print("confidence >=0.6: %d" % q("SELECT COUNT(*) FROM practitioners WHERE confianza>=0.6"))
    print("\nBy state:")
    for r in con.execute(
        "SELECT estado, COUNT(*) c FROM practitioners GROUP BY estado ORDER BY c DESC LIMIT 15"
    ):
        print(f"  {r['estado'] or '(sin estado)':<22} {r['c']}")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="CMD dermatologist scraper + enrichment")
    p.add_argument("--db", default=DB_PATH)
    p.add_argument("--model", default=OLLAMA_MODEL)
    p.add_argument("--host", default=OLLAMA_HOST)
    p.add_argument("--headful", action="store_true", help="show the browser")
    p.add_argument("--delay", type=float, default=MIN_DELAY)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("inspect", help="dump a page so you can find selectors")
    i.add_argument("--url", required=True)
    i.add_argument("--wait-for", help="CSS selector to wait for")

    s = sub.add_parser("scrape", help="crawl the directory")
    s.add_argument("--url", help="single start URL (use with --next-selector)")
    s.add_argument("--url-template", help="URL with {page} and optional {state}")
    s.add_argument("--states", help="comma-separated list for {state}; 'all' for MX")
    s.add_argument("--next-selector", help="CSS of the 'next page' link")
    s.add_argument("--container", help="CSS of the results container (less noise)")
    s.add_argument("--wait-for", help="CSS selector to wait for after load")
    s.add_argument("--pages", type=int, default=10)
    s.add_argument("--start", type=int, default=1)
    s.add_argument("--stop-on-empty", action="store_true", default=True)
    s.add_argument("--ignore-robots", action="store_true")

    a = sub.add_parser("auto", help="just give a URL — LLM figures out pagination and extracts practitioners")
    a.add_argument("--url", required=True, help="any page of a practitioner directory")
    a.add_argument("--max-pages", type=int, default=60)
    a.add_argument("--container", help="CSS of the results container (less noise)")
    a.add_argument("--wait-for", help="CSS selector to wait for after load")
    a.add_argument("--profile-dir", help="persistent Chrome profile dir (optional)")
    a.add_argument("--ignore-robots", action="store_true")

    e = sub.add_parser("enrich", help="find phone/email for scraped doctors/practitioners")
    e.add_argument("--table", choices=["doctors", "practitioners"], default="doctors")
    e.add_argument("--limit", type=int, default=25)
    e.add_argument("--engine", choices=["google", "ddg", "bing"], default="google")
    e.add_argument("--max-sources", type=int, default=3,
                   help="pages opened per query")
    e.add_argument("--max-queries", type=int, default=4,
                   help="Google queries per doctor (one per missing field)")
    e.add_argument("--profile-dir", default="./gprofile",
                   help="persistent Chrome profile; keeps the consent choice")
    e.add_argument("--refill", action="store_true",
                   help="re-run doctors whose contacts came back incomplete")
    e.add_argument("--refill-below", type=float, default=0.5,
                   help="with --refill, also retry rows under this confidence")

    x = sub.add_parser("export", help="write CSV")
    x.add_argument("--table", choices=["doctors", "practitioners"], default="doctors")
    x.add_argument("--out", default="dermatologos.csv")
    x.add_argument("--min-confidence", type=float, default=0.0)

    sub.add_parser("stats", help="show DB counts")

    args = p.parse_args()

    if args.cmd == "scrape":
        if not args.url and not args.url_template:
            sys.exit("scrape needs --url or --url-template")
        if args.states == "all":
            args.states = ",".join(MX_STATES)
    if not hasattr(args, "profile_dir"):
        args.profile_dir = None

    # Google gets rate-limited fast; bump the delay unless the user set one
    if getattr(args, "engine", None) == "google" and args.delay == MIN_DELAY:
        args.delay = GOOGLE_MIN_DELAY
        print(f"(using {GOOGLE_MIN_DELAY:.0f}s base delay for Google; "
              f"override with --delay)")

    if args.cmd == "export":
        return cmd_export(args)
    if args.cmd == "stats":
        return cmd_stats(args)

    fn = {"inspect": cmd_inspect, "scrape": cmd_scrape, "auto": cmd_auto,
          "enrich": cmd_enrich}[args.cmd]
    try:
        asyncio.run(fn(args))
    except KeyboardInterrupt:
        print("\nInterrupted — progress is saved, just re-run the same command.")


if __name__ == "__main__":
    main()
