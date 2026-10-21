import os
import re
import json
import base64
import logging
from pathlib import Path
from threading import RLock
from uuid import uuid4
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

load_dotenv()

# ── Config ──
API_KEY = os.getenv("OPENROUTER_API_KEY")
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = os.getenv("BADDEL_MODEL", "google/gemini-2.5-flash-lite")
VISION_MODEL = os.getenv("BADDEL_VISION_MODEL", MODEL)

BASE_DIR = Path(__file__).resolve().parent
MOCK_ITEMS_PATH = BASE_DIR / "mock_items.json"
MOCK_TRADES_PATH = BASE_DIR / "mock_trades.json"
INDEX_FILE = "index.html"

STORE_LOCK = RLock()
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_MATCHES = 3
CATALOG_LIMIT = 40
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}

CATEGORY_ICONS = {
    "إلكترونيات": "📷", "Electronics": "📷",
    "رياضة": "🚲", "Sports": "🚲",
    "حاسوب": "💻", "Computers": "💻",
    "موسيقى": "🎸", "Music": "🎸",
}

messages_store = []

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + 512 * 1024
CORS(app)
logging.basicConfig(level=logging.INFO)
log = app.logger


def now_iso():
    return datetime.now(timezone.utc).isoformat()


# ── Mock JSON storage ──
def _read_json_list(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path.name} must contain a JSON list")
    return data


def _write_json_list(path, data):
    # Write to a temp file first so a crash never leaves a half-written JSON file
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def icon_for(category):
    for key, icon in CATEGORY_ICONS.items():
        if key in (category or ""):
            return icon
    return "📦"


def load_items():
    with STORE_LOCK:
        items = _read_json_list(MOCK_ITEMS_PATH)
        changed = False
        for item in items:
            if not item.get("_id"):
                item["_id"] = str(uuid4())
                changed = True
            if not item.get("icon"):
                item["icon"] = icon_for(item.get("category"))
                changed = True
        if changed:
            _write_json_list(MOCK_ITEMS_PATH, items)
        return items


def save_items(items):
    with STORE_LOCK:
        _write_json_list(MOCK_ITEMS_PATH, items)


def load_trades():
    with STORE_LOCK:
        return _read_json_list(MOCK_TRADES_PATH)


def save_trades(trades):
    with STORE_LOCK:
        _write_json_list(MOCK_TRADES_PATH, trades)


def public_item(item):
    keys = ("_id", "title", "category", "icon", "desc", "swapFor", "image", "user", "location", "translations", "createdAt")
    return {key: item.get(key) for key in keys if item.get(key) is not None}


def catalog_for_prompt(items):
    return [
        {
            "index": index,
            "title": item.get("title", ""),
            "description": item.get("desc", ""),
            "category": item.get("category", ""),
            "wants_in_return": item.get("swapFor", ""),
            "owner": item.get("user", ""),
            "city": item.get("location", ""),
        }
        for index, item in enumerate(items)
    ]


# ── Language + human-style replies ──
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")


def detect_lang(text, fallback="ar"):
    if text and ARABIC_RE.search(text):
        return "ar"
    if text and LATIN_RE.search(text):
        return "en"
    return fallback if fallback in ("ar", "en") else "ar"


def t(lang, ar, en):
    return ar if lang == "ar" else en


STYLE_RULES = {
    "ar": (
        "اكتب بالعربية بأسلوب إنسان ودود وطبيعي. "
        "ردك جملة أو جملتان قصيرتان ومباشرتان فقط. "
        "لا تستخدم النجوم أو الرموز أو الإيموجي أو تنسيق ماركداون أو القوائم، "
        "ولا تكتب أي أرقام إطلاقاً، وإن احتجت لكمية فاكتبها بالكلمات."
    ),
    "en": (
        "Reply in English in a warm, natural, human tone. "
        "Use one or two short, direct sentences only. "
        "Never use asterisks, symbols, emoji, markdown or lists, "
        "and never write digits; spell out any quantity in words."
    ),
}

# Keep letters, spaces, Arabic diacritics and basic sentence punctuation only
DISALLOWED_RE = re.compile(r"[^\w\s.,!?،؟؛'’\u064B-\u065F\u0670]")
DIGITS_RE = re.compile(r"[\d_]")
REPEATED_PUNCT_RE = re.compile(r"([.,!?،؟؛])(\s*[.,!?،؟؛])+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?،؟؛])")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")


def humanize_reply(text, lang):
    """Safety net: whatever the model returns, the user gets max two clean sentences."""
    text = DISALLOWED_RE.sub(" ", text or "")
    text = DIGITS_RE.sub(" ", text)
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = REPEATED_PUNCT_RE.sub(r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = []
    for sentence in SENTENCE_SPLIT_RE.split(text):
        sentence = sentence.strip().lstrip(".,،؛!?؟ ").strip()
        if sentence:
            sentences.append(sentence)
    text = " ".join(sentences[:2])
    return text or t(lang, "عذراً، لم أفهم طلبك جيداً، ممكن توضحه أكثر؟", "Sorry, I did not quite get that, could you say it another way?")


# ── Model helpers ──
def call_model(messages, model=MODEL, temperature=0.4, timeout=45):
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    response = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "temperature": temperature},
        timeout=timeout,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"].get("content") or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content.strip()


def parse_model_json(raw):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.I)
    for candidate in (cleaned, *re.findall(r"\{.*\}", cleaned, re.S)):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            continue
    return {}


def pick_items(indices, items, limit=MAX_MATCHES):
    picked, seen = [], set()
    for raw_index in indices if isinstance(indices, list) else []:
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if 0 <= index < len(items) and index not in seen:
            seen.add(index)
            picked.append(public_item(items[index]))
        if len(picked) >= limit:
            break
    return picked


def keyword_search(query, items):
    tokens = [tok for tok in re.split(r"\s+", query.lower()) if len(tok) > 1]
    results = []
    for item in items:
        haystack = " ".join(str(item.get(k, "")) for k in ("title", "desc", "category", "swapFor", "location", "user")).lower()
        if any(tok in haystack for tok in tokens):
            results.append(public_item(item))
    return results


# ── Item translations (Arabic + English) ──
TEXT_FIELDS = ("title", "desc", "swapFor", "user")
LANGS = ("ar", "en")
TRANSLATE_BATCH = 20


def needs_translation(item):
    translations = item.get("translations")
    if not isinstance(translations, dict):
        return True
    return not all(isinstance(translations.get(lang), dict) and translations[lang].get("title") for lang in LANGS)


def translate_items(items):
    """Return {item_id: {"ar": {...}, "en": {...}}} for items missing a language."""
    pending = [item for item in items if needs_translation(item)][:TRANSLATE_BATCH]
    if not pending or not API_KEY:
        return {}
    payload = [{"id": item["_id"], **{field: item.get(field, "") for field in TEXT_FIELDS}} for item in pending]
    prompt = (
        "Translate these barter listings so each one exists in both Arabic and English. "
        "Use natural, short marketplace wording; Arabic should be Modern Standard Arabic suitable for Palestine. "
        "Transliterate personal names (for example ليان becomes Layan) and keep brand names as they are. "
        'Return only JSON shaped like {"items": [{"id": "...", "ar": {"title": "", "desc": "", "swapFor": "", "user": ""}, '
        '"en": {"title": "", "desc": "", "swapFor": "", "user": ""}}]}.\n'
        f"Listings: {json.dumps(payload, ensure_ascii=False)}"
    )
    raw = call_model([{"role": "user", "content": prompt}], temperature=0.1, timeout=25)
    results = parse_model_json(raw).get("items")
    by_id = {r.get("id"): r for r in results if isinstance(r, dict)} if isinstance(results, list) else {}

    translated = {}
    for item in pending:
        result = by_id.get(item["_id"])
        if not result:
            continue
        source_lang = detect_lang(f"{item.get('title', '')} {item.get('swapFor', '')}")
        block_pair = {}
        for lang in LANGS:
            if lang == source_lang:
                # The language the owner wrote in keeps their exact words
                block_pair[lang] = {field: item.get(field, "") for field in TEXT_FIELDS}
                continue
            block = result.get(lang)
            if not isinstance(block, dict):
                break
            block_pair[lang] = {field: str(block.get(field) or item.get(field, "")).strip() for field in TEXT_FIELDS}
        if len(block_pair) == len(LANGS):
            translated[item["_id"]] = block_pair
    return translated


def backfill_translations():
    """Translate older items once and cache the result in the mock file."""
    items = load_items()
    if not any(needs_translation(item) for item in items):
        return items
    try:
        translated = translate_items(items)  # network call happens outside the lock
    except Exception:
        log.exception("Translation backfill failed; serving original text")
        return items
    if not translated:
        return items
    with STORE_LOCK:
        fresh = load_items()
        for item in fresh:
            if item["_id"] in translated and needs_translation(item):
                item["translations"] = translated[item["_id"]]
        save_items(fresh)
        return fresh


# ── Pages ──
@app.route("/")
def home():
    # Serve the SPA from the same origin when index.html sits next to app.py
    if (BASE_DIR / INDEX_FILE).exists():
        return send_from_directory(BASE_DIR, INDEX_FILE)
    return jsonify({"status": "backend is alive"})


@app.route("/api/health")
def health():
    return jsonify({"status": "backend is alive", "ai_ready": bool(API_KEY)})


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"result": "حجم الصورة كبير جداً، اختر صورة أصغر من ثمانية ميغابايت.", "matches": []}), 413


# ── Items API ──
@app.route("/api/items", methods=["GET"])
def get_items():
    try:
        return jsonify([public_item(item) for item in backfill_translations()[:100]]), 200
    except Exception as e:
        log.exception("Failed to load items")
        return jsonify({"error": str(e)}), 500


@app.route("/api/items", methods=["POST"])
def add_item():
    try:
        data = request.get_json(silent=True) or {}
        title = (data.get("title") or "").strip()[:120]
        swap_for = (data.get("swapFor") or "").strip()[:120]
        if not title or not swap_for:
            return jsonify({"error": "يرجى إدخال اسم الغرض والغرض المطلوب للتبديل"}), 400

        category = (data.get("category") or "أخرى").strip()
        new_item = {
            "_id": str(uuid4()),
            "title": title,
            "category": category,
            "icon": data.get("icon") or icon_for(category),
            "swapFor": swap_for,
            "location": (data.get("location") or "نابلس").strip(),
            "user": data.get("user") or "مستخدم مبادر",
            "desc": (data.get("desc") or "خالية من الخدوش واستخدام خفيف جداً").strip()[:300],
            "image": data.get("image") or "https://images.unsplash.com/photo-1544816155-12df9643f363?w=500",
            "createdAt": now_iso(),
        }
        try:
            translations = translate_items([new_item]).get(new_item["_id"])
            if translations:
                new_item["translations"] = translations
        except Exception:
            log.exception("Could not translate new item; it will be retried on the next load")
        with STORE_LOCK:
            items = load_items()
            items.insert(0, new_item)
            save_items(items)
        return jsonify(new_item), 201
    except Exception as e:
        log.exception("Failed to add item")
        return jsonify({"error": str(e)}), 400


# ── Trades API ──
@app.route("/api/trades", methods=["POST"])
def create_trade():
    try:
        data = request.get_json(silent=True) or {}
        item_id = (data.get("item_id") or "").strip()
        offered_item = (data.get("offered_item") or "").strip()[:200]
        if not item_id or not offered_item:
            return jsonify({"error": "يرجى تحديد السلعة وكتابة الغرض المعروض للمقايضة"}), 400
        item = next((it for it in load_items() if it.get("_id") == item_id), None)
        if item is None:
            return jsonify({"error": "لم يتم العثور على السلعة المطلوبة"}), 404
        new_trade = {
            "_id": str(uuid4()),
            "item_id": item_id,
            "item_title": item.get("title", ""),
            "owner_name": item.get("user") or "صاحب السلعة",
            "offerer_name": data.get("offerer_name") or "مستخدم مبادر",
            "offered_item": offered_item,
            "status": "pending",
            "createdAt": now_iso(),
        }
        with STORE_LOCK:
            trades = load_trades()
            trades.append(new_trade)
            save_trades(trades)
        return jsonify(new_trade), 201
    except Exception as e:
        log.exception("Failed to create trade")
        return jsonify({"error": str(e)}), 400


@app.route("/api/trades", methods=["GET"])
def get_trades():
    try:
        trades = sorted(load_trades(), key=lambda tr: tr.get("createdAt", ""), reverse=True)
        return jsonify(trades), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/trades/<trade_id>", methods=["PATCH"])
def update_trade_status(trade_id):
    try:
        new_status = (request.get_json(silent=True) or {}).get("status")
        if new_status not in {"pending", "accepted", "rejected"}:
            return jsonify({"error": "حالة العرض غير صالحة"}), 400
        with STORE_LOCK:
            trades = load_trades()
            trade = next((tr for tr in trades if tr.get("_id") == trade_id), None)
            if trade is None:
                return jsonify({"error": "لم يتم العثور على العرض المطلوب"}), 404
            trade["status"] = new_status
            save_trades(trades)
        return jsonify({"message": f"تم تحديث حالة العرض بنجاح إلى {new_status}"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ── Trade chat rooms (in memory) ──
@app.route("/api/chat/send", methods=["POST"])
def send_chat_message():
    data = request.get_json(silent=True) or {}
    trade_id = data.get("trade_id")
    text = (data.get("text") or "").strip()[:1000]
    if not trade_id or not text:
        return jsonify({"error": "بيانات الرسالة ناقصة"}), 400
    new_msg = {
        "_id": str(uuid4()),
        "trade_id": trade_id,
        "sender": data.get("sender") or "مستخدم",
        "text": text,
        "timestamp": now_iso(),
    }
    messages_store.append(new_msg)
    return jsonify(new_msg), 201


@app.route("/api/chat/<trade_id>", methods=["GET"])
def get_chat_messages(trade_id):
    messages = sorted((m for m in messages_store if m["trade_id"] == trade_id), key=lambda m: m["timestamp"])
    return jsonify(list(messages)), 200


# ── Assistant: text chat ──
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip()[:1000]
    lang = detect_lang(user_msg, data.get("lang", "ar"))
    if not user_msg:
        return jsonify({"reply": t(lang, "اكتب رسالتك أولاً.", "Please type a message first.")}), 400
    if not API_KEY:
        return jsonify({"reply": t(lang, "المساعد غير متاح حالياً لأن مفتاح الخدمة غير مضبوط.", "The assistant is offline because the API key is not set.")}), 503
    try:
        catalog = catalog_for_prompt(load_items()[:CATALOG_LIMIT])
        system = (
            "You are the friendly assistant of Baddel, a cash free bartering platform in Palestine. "
            "Help people swap items, explain how listing and making offers works, and remind them they can upload "
            "a photo of their item in this chat to get similar items they can exchange. "
            "When you mention listings, only use items from this catalog and never invent any: "
            f"{json.dumps(catalog, ensure_ascii=False)}\n{STYLE_RULES[lang]}"
        )
        raw = call_model(
            [{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
            temperature=0.5,
        )
        return jsonify({"reply": humanize_reply(raw, lang)}), 200
    except requests.Timeout:
        return jsonify({"reply": t(lang, "الخدمة تأخرت في الرد، جرّب مرة ثانية بعد لحظات.", "The service took too long, please try again in a moment.")}), 504
    except Exception:
        log.exception("Chat failed")
        return jsonify({"reply": t(lang, "صار خلل بالاتصال مع المساعد، جرّب مرة ثانية.", "Something went wrong reaching the assistant, please try again.")}), 502


# ── Assistant: image matching ──
@app.route("/analyze", methods=["POST"])
def analyze():
    user_text = (request.form.get("prompt") or "").strip()[:500]
    lang = detect_lang(user_text, request.form.get("lang", "ar"))
    if not user_text:
        user_text = t(lang, "هل لديكم شيء مشابه أستطيع مقايضته؟", "Do you have something similar I can exchange?")

    image_file = request.files.get("image")
    if image_file is None or not image_file.filename:
        return jsonify({"result": t(lang, "ارفع صورة الغرض أولاً.", "Please upload a photo of your item first."), "matches": []}), 400
    mimetype = (image_file.mimetype or "").lower()
    if mimetype not in ALLOWED_IMAGE_TYPES:
        return jsonify({"result": t(lang, "صيغة الصورة غير مدعومة، استخدم صورة جي بي جي أو بي إن جي.", "That image format is not supported, please use a JPG or PNG."), "matches": []}), 415
    image_bytes = image_file.read()
    if not image_bytes:
        return jsonify({"result": t(lang, "الصورة فارغة، جرّب صورة أخرى.", "The image is empty, please try another one."), "matches": []}), 400
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return too_large(None)
    if not API_KEY:
        return jsonify({"result": t(lang, "المساعد غير متاح حالياً لأن مفتاح الخدمة غير مضبوط.", "The assistant is offline because the API key is not set."), "matches": []}), 503

    try:
        items = load_items()[:CATALOG_LIMIT]
        image_url = f"data:{mimetype};base64,{base64.b64encode(image_bytes).decode('utf-8')}"
        system = (
            "You are the barter matching assistant of Baddel. Look at the user's photo, identify the item, "
            "then compare it with the catalog below. A good match is either an item of the same kind or category "
            "as the photo (similar), or an item whose owner wants something like the photographed item in return "
            "(exchangeable). Pick at most three of the best matches, best first, and never invent items.\n"
            'Return only valid JSON, without code fences, exactly in this shape: '
            '{"detected_item": "short name of what you see", "item_indices": [catalog index values], "reply": "your message to the user"}. '
            "If nothing fits, use an empty item_indices list, say so kindly in reply and suggest listing the item on the market.\n"
            f"Rules for the reply field: {STYLE_RULES[lang]} Mention matched items by their names, never by index.\n"
            f"Catalog: {json.dumps(catalog_for_prompt(items), ensure_ascii=False)}"
        )
        raw = call_model(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]},
            ],
            model=VISION_MODEL,
            temperature=0.2,
            timeout=60,
        )
        parsed = parse_model_json(raw)
        matches = pick_items(parsed.get("item_indices"), items)

        reply = parsed.get("reply") if isinstance(parsed.get("reply"), str) else ""
        if not reply and not parsed and "{" not in raw:
            reply = raw  # model ignored JSON and just talked
        if not reply:
            reply = (
                t(lang, "لقيت لك عروض قريبة من غرضك، شوفها تحت.", "I found a few listings close to your item, take a look below.")
                if matches else
                t(lang, "ما لقيت شي مشابه حالياً، بس فيك تنشر غرضك بالسوق وتستنى العروض.", "Nothing similar is listed right now, but you can post your item and wait for offers.")
            )
        return jsonify({
            "result": humanize_reply(reply, lang),
            "matches": matches,
            "detected_item": parsed.get("detected_item", ""),
        }), 200
    except requests.Timeout:
        return jsonify({"result": t(lang, "تحليل الصورة أخذ وقت طويل، جرّب مرة ثانية.", "Analyzing the image took too long, please try again."), "matches": []}), 504
    except Exception:
        log.exception("Image analysis failed")
        return jsonify({"result": t(lang, "ما قدرت أحلل الصورة هلأ، تأكد من مفتاح الخدمة وجرّب مرة ثانية.", "I could not analyze the image right now, check the API key and try again."), "matches": []}), 502


# ── AI semantic search ──
@app.route("/api/ai/search", methods=["GET"])
def ai_search():
    query = request.args.get("query", "").strip()[:300]
    if not query:
        return jsonify([]), 200
    items = load_items()[:CATALOG_LIMIT]
    if not items:
        return jsonify([]), 200
    if not API_KEY:
        return jsonify(keyword_search(query, items)), 200
    try:
        prompt = (
            "You match barter search requests to a catalog. The user may write in Arabic, Palestinian dialect or English. "
            "Understand the meaning rather than exact words: consider what they have, what they want, the city and the category. "
            'Return only JSON like {"item_indices": [index values]} ordered by relevance, or {"item_indices": []} if nothing fits.\n'
            f"Catalog: {json.dumps(catalog_for_prompt(items), ensure_ascii=False)}\n"
            f"User request: {query}"
        )
        raw = call_model([{"role": "user", "content": prompt}], temperature=0.1, timeout=30)
        parsed = parse_model_json(raw)
        indices = parsed.get("item_indices") if parsed else [int(x) for x in re.findall(r"\d+", raw)]
        return jsonify(pick_items(indices, items, limit=10)), 200
    except Exception:
        log.exception("AI search failed, falling back to keyword search")
        return jsonify(keyword_search(query, items)), 200
 

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)