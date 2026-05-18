

import os
from datetime import datetime, timezone
from bson import ObjectId
from bson.errors import InvalidId
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient, DESCENDING
from pymongo.errors import ConnectionFailure, OperationFailure
from dotenv import load_dotenv

load_dotenv()

# ── App Setup ──────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ── MongoDB Connection ─────────────────────────────────────────────────────
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME   = os.getenv("DB_NAME", "baddel_db")

try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")
    db = client[DB_NAME]
    print(f"✅  Connected to MongoDB → {DB_NAME}")
except ConnectionFailure as e:
    print(f"❌  MongoDB connection failed: {e}")
    db = None

# ── Collections ────────────────────────────────────────────────────────────
def col(name):
    """Return a collection or raise a clear error if DB is unavailable."""
    if db is None:
        raise RuntimeError("Database not connected")
    return db[name]

# ── Helpers ────────────────────────────────────────────────────────────────
def serialize(doc):
    """Convert MongoDB document to JSON-serialisable dict."""
    if doc is None:
        return None
    doc = dict(doc)
    doc["id"] = str(doc.pop("_id"))
    # Convert any nested datetime to ISO string
    for key, val in doc.items():
        if isinstance(val, datetime):
            doc[key] = val.isoformat()
    return doc

def now_utc():
    return datetime.now(timezone.utc)

def bad_request(msg, code=400):
    return jsonify({"error": msg}), code

def not_found(msg="Not found"):
    return jsonify({"error": msg}), 404

# ── Health ─────────────────────────────────────────────────────────────────
@app.route("/api/health")
def health():
    status = "ok" if db is not None else "no_db"
    return jsonify({"status": status, "app": "بدّل", "version": "1.0.0"})


# ═══════════════════════════════════════════════════════════════════════════
# USERS
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/users", methods=["GET"])
def get_users():
    """List all users (admin use)."""
    users = [serialize(u) for u in col("users").find().sort("created_at", DESCENDING)]
    return jsonify(users)


@app.route("/api/users/<user_id>", methods=["GET"])
def get_user(user_id):
    """Get a single user by ID."""
    try:
        user = col("users").find_one({"_id": ObjectId(user_id)})
    except InvalidId:
        return bad_request("Invalid user ID")
    if not user:
        return not_found("User not found")
    return jsonify(serialize(user))


@app.route("/api/users", methods=["POST"])
def create_user():
    """Register a new user."""
    data = request.get_json(silent=True) or {}
    name  = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    phone = (data.get("phone") or "").strip()
    city  = (data.get("city") or "").strip()

    if not name:
        return bad_request("Name is required")
    if not email:
        return bad_request("Email is required")

    if col("users").find_one({"email": email}):
        return bad_request("Email already registered", 409)

    user = {
        "name":        name,
        "email":       email,
        "phone":       phone,
        "city":        city,
        "rating":      5.0,
        "swaps_count": 0,
        "created_at":  now_utc(),
    }
    result = col("users").insert_one(user)
    user["_id"] = result.inserted_id
    return jsonify(serialize(user)), 201


@app.route("/api/users/<user_id>", methods=["PUT"])
def update_user(user_id):
    """Update user profile."""
    try:
        oid = ObjectId(user_id)
    except InvalidId:
        return bad_request("Invalid user ID")

    data    = request.get_json(silent=True) or {}
    allowed = {"name", "phone", "city"}
    updates = {k: v for k, v in data.items() if k in allowed and v}
    if not updates:
        return bad_request("No valid fields to update")

    updates["updated_at"] = now_utc()
    result = col("users").update_one({"_id": oid}, {"$set": updates})
    if result.matched_count == 0:
        return not_found("User not found")

    user = col("users").find_one({"_id": oid})
    return jsonify(serialize(user))


@app.route("/api/users/<user_id>", methods=["DELETE"])
def delete_user(user_id):
    """Delete a user."""
    try:
        oid = ObjectId(user_id)
    except InvalidId:
        return bad_request("Invalid user ID")

    result = col("users").delete_one({"_id": oid})
    if result.deleted_count == 0:
        return not_found("User not found")
    return jsonify({"message": "User deleted"})


# ═══════════════════════════════════════════════════════════════════════════
# LISTINGS (swap offers)
# ═══════════════════════════════════════════════════════════════════════════

LISTING_CATEGORIES = [
    "إلكترونيات", "ملابس", "كتب", "أثاث", "رياضة",
    "مطبخ", "ألعاب", "موسيقى", "مركبات", "أخرى",
]

@app.route("/api/listings", methods=["GET"])
def get_listings():
    """
    List listings with optional filters:
      ?city=رام الله
      ?category=إلكترونيات
      ?q=كاميرا         (text search in title / description)
      ?limit=20
      ?skip=0
    """
    query = {}

    city     = request.args.get("city", "").strip()
    category = request.args.get("category", "").strip()
    q        = request.args.get("q", "").strip()
    limit    = min(int(request.args.get("limit", 20)), 100)
    skip     = int(request.args.get("skip", 0))

    if city:
        query["city"] = city
    if category:
        query["category"] = category
    if q:
        query["$or"] = [
            {"title":       {"$regex": q, "$options": "i"}},
            {"description": {"$regex": q, "$options": "i"}},
            {"want":        {"$regex": q, "$options": "i"}},
        ]

    query["status"] = {"$ne": "deleted"}

    listings = [
        serialize(l)
        for l in col("listings")
            .find(query)
            .sort("created_at", DESCENDING)
            .skip(skip)
            .limit(limit)
    ]
    total = col("listings").count_documents(query)
    return jsonify({"listings": listings, "total": total, "skip": skip, "limit": limit})


@app.route("/api/listings/<listing_id>", methods=["GET"])
def get_listing(listing_id):
    """Get a single listing."""
    try:
        listing = col("listings").find_one({"_id": ObjectId(listing_id)})
    except InvalidId:
        return bad_request("Invalid listing ID")
    if not listing:
        return not_found("Listing not found")
    return jsonify(serialize(listing))


@app.route("/api/listings", methods=["POST"])
def create_listing():
    """Create a new swap listing."""
    data = request.get_json(silent=True) or {}

    title       = (data.get("title") or "").strip()
    description = (data.get("description") or "").strip()
    want        = (data.get("want") or "").strip()
    city        = (data.get("city") or "").strip()
    category    = (data.get("category") or "أخرى").strip()
    user_id     = (data.get("user_id") or "").strip()
    emoji       = (data.get("emoji") or "📦").strip()

    if not title:
        return bad_request("Title is required")
    if not want:
        return bad_request("'want' field (what you want in exchange) is required")
    if not city:
        return bad_request("City is required")
    if category not in LISTING_CATEGORIES:
        category = "أخرى"

    listing = {
        "title":       title,
        "description": description,
        "want":        want,
        "city":        city,
        "category":    category,
        "emoji":       emoji,
        "user_id":     user_id,
        "status":      "active",
        "views":       0,
        "created_at":  now_utc(),
    }
    result = col("listings").insert_one(listing)
    listing["_id"] = result.inserted_id
    return jsonify(serialize(listing)), 201


@app.route("/api/listings/<listing_id>", methods=["PUT"])
def update_listing(listing_id):
    """Update a listing."""
    try:
        oid = ObjectId(listing_id)
    except InvalidId:
        return bad_request("Invalid listing ID")

    data    = request.get_json(silent=True) or {}
    allowed = {"title", "description", "want", "city", "category", "emoji", "status"}
    updates = {k: v for k, v in data.items() if k in allowed}
    if not updates:
        return bad_request("No valid fields to update")
    updates["updated_at"] = now_utc()

    result = col("listings").update_one({"_id": oid}, {"$set": updates})
    if result.matched_count == 0:
        return not_found("Listing not found")

    listing = col("listings").find_one({"_id": oid})
    return jsonify(serialize(listing))


@app.route("/api/listings/<listing_id>", methods=["DELETE"])
def delete_listing(listing_id):
    """Soft-delete a listing."""
    try:
        oid = ObjectId(listing_id)
    except InvalidId:
        return bad_request("Invalid listing ID")

    result = col("listings").update_one(
        {"_id": oid},
        {"$set": {"status": "deleted", "deleted_at": now_utc()}}
    )
    if result.matched_count == 0:
        return not_found("Listing not found")
    return jsonify({"message": "Listing deleted"})


@app.route("/api/listings/<listing_id>/view", methods=["POST"])
def increment_view(listing_id):
    """Increment view counter for a listing."""
    try:
        oid = ObjectId(listing_id)
    except InvalidId:
        return bad_request("Invalid listing ID")
    col("listings").update_one({"_id": oid}, {"$inc": {"views": 1}})
    return jsonify({"message": "View recorded"})


# ═══════════════════════════════════════════════════════════════════════════
# SWAP REQUESTS
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/swaps", methods=["GET"])
def get_swaps():
    """List swap requests. Filter by ?user_id= or ?listing_id="""
    query  = {}
    uid    = request.args.get("user_id", "").strip()
    lid    = request.args.get("listing_id", "").strip()
    if uid:
        query["$or"] = [{"requester_id": uid}, {"owner_id": uid}]
    if lid:
        query["listing_id"] = lid

    swaps = [serialize(s) for s in col("swaps").find(query).sort("created_at", DESCENDING)]
    return jsonify(swaps)


@app.route("/api/swaps", methods=["POST"])
def create_swap():
    """Propose a swap."""
    data = request.get_json(silent=True) or {}

    listing_id   = (data.get("listing_id") or "").strip()
    requester_id = (data.get("requester_id") or "").strip()
    offer_title  = (data.get("offer_title") or "").strip()
    message      = (data.get("message") or "").strip()

    if not listing_id or not offer_title:
        return bad_request("listing_id and offer_title are required")

    swap = {
        "listing_id":   listing_id,
        "requester_id": requester_id,
        "offer_title":  offer_title,
        "message":      message,
        "status":       "pending",   # pending | accepted | rejected | completed
        "created_at":   now_utc(),
    }
    result = col("swaps").insert_one(swap)
    swap["_id"] = result.inserted_id
    return jsonify(serialize(swap)), 201


@app.route("/api/swaps/<swap_id>", methods=["PUT"])
def update_swap(swap_id):
    """Update swap status: accepted | rejected | completed"""
    try:
        oid = ObjectId(swap_id)
    except InvalidId:
        return bad_request("Invalid swap ID")

    data   = request.get_json(silent=True) or {}
    status = (data.get("status") or "").strip()

    if status not in ("pending", "accepted", "rejected", "completed"):
        return bad_request("status must be pending | accepted | rejected | completed")

    result = col("swaps").update_one(
        {"_id": oid},
        {"$set": {"status": status, "updated_at": now_utc()}}
    )
    if result.matched_count == 0:
        return not_found("Swap not found")

    swap = col("swaps").find_one({"_id": oid})
    return jsonify(serialize(swap))


# ═══════════════════════════════════════════════════════════════════════════
# CONTACT / INTEREST FORM  (from the landing page)
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/contact", methods=["POST"])
def contact():
    """Save a contact / early-access form submission."""
    data = request.get_json(silent=True) or {}

    name    = (data.get("name") or "").strip()
    email   = (data.get("email") or "").strip().lower()
    phone   = (data.get("phone") or "").strip()
    city    = (data.get("city") or "").strip()
    message = (data.get("message") or "").strip()

    if not name:
        return bad_request("الاسم مطلوب")
    if not email:
        return bad_request("البريد الإلكتروني مطلوب")
    if not phone:
        return bad_request("رقم الهاتف مطلوب")

    submission = {
        "name":       name,
        "email":      email,
        "phone":      phone,
        "city":       city,
        "message":    message,
        "created_at": now_utc(),
    }
    col("contacts").insert_one(submission)
    return jsonify({"message": "شكراً! تم تسجيل طلبك بنجاح وسنتواصل معك قريباً."}), 201


@app.route("/api/contacts", methods=["GET"])
def get_contacts():
    """List all contact submissions (admin)."""
    contacts = [
        serialize(c)
        for c in col("contacts").find().sort("created_at", DESCENDING)
    ]
    return jsonify(contacts)


# ═══════════════════════════════════════════════════════════════════════════
# STATS  (for the landing page counters)
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/stats", methods=["GET"])
def stats():
    """Aggregate platform statistics."""
    if db is None:
        return jsonify({"users": 0, "listings": 0, "swaps": 0, "cities": 0})

    users_count    = col("users").count_documents({})
    listings_count = col("listings").count_documents({"status": "active"})
    swaps_count    = col("swaps").count_documents({"status": "completed"})
    cities_count   = len(col("listings").distinct("city"))

    return jsonify({
        "users":    users_count,
        "listings": listings_count,
        "swaps":    swaps_count,
        "cities":   cities_count,
    })


# ═══════════════════════════════════════════════════════════════════════════
# SEED DATA  (development only)
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/seed", methods=["POST"])
def seed():
    """Seed the database with sample listings (dev helper)."""
    if os.getenv("FLASK_ENV") == "production":
        return bad_request("Seed is disabled in production", 403)

    sample = [
        {"title":"دراجة هوائية",   "emoji":"🚲", "want":"كاميرا",          "city":"رام الله", "category":"رياضة",     "description":"دراجة بحالة ممتازة، استُخدمت قليلاً"},
        {"title":"كاميرا كانون",   "emoji":"📷", "want":"حاسوب محمول",     "city":"نابلس",    "category":"إلكترونيات","description":"كاميرا DSLR مع عدسة 18-55"},
        {"title":"كتب جامعية",     "emoji":"📚", "want":"ألعاب أطفال",     "city":"الخليل",   "category":"كتب",       "description":"مجموعة كتب هندسة وعلوم حاسوب"},
        {"title":"ساعة ذكية",      "emoji":"⌚", "want":"هاتف",            "city":"بيت لحم",  "category":"إلكترونيات","description":"Apple Watch Series 6"},
        {"title":"بلايستيشن 4",   "emoji":"🎮", "want":"لابتوب",          "city":"جنين",     "category":"إلكترونيات","description":"PS4 مع دراعيْن وألعاب"},
        {"title":"طاولة مكتب",    "emoji":"🪑", "want":"دراجة",           "city":"طولكرم",   "category":"أثاث",      "description":"طاولة خشبية بحالة جيدة"},
        {"title":"ملابس شتوية",   "emoji":"👗", "want":"كتب",             "city":"قلقيلية",  "category":"ملابس",     "description":"مجموعة ملابس شتاء لم تُلبس كثيراً"},
        {"title":"جيتار كلاسيكي", "emoji":"🎸", "want":"كيبورد موسيقي",  "city":"أريحا",    "category":"موسيقى",    "description":"جيتار مبتدئين بحالة ممتازة"},
    ]

    col("listings").delete_many({})
    for item in sample:
        item["status"]     = "active"
        item["views"]      = 0
        item["user_id"]    = ""
        item["created_at"] = now_utc()
        col("listings").insert_one(item)

    return jsonify({"message": f"Seeded {len(sample)} listings"}), 201


# ═══════════════════════════════════════════════════════════════════════════
# Error Handlers
# ═══════════════════════════════════════════════════════════════════════════

@app.errorhandler(404)
def e404(e):
    return jsonify({"error": "Route not found"}), 404

@app.errorhandler(405)
def e405(e):
    return jsonify({"error": "Method not allowed"}), 405

@app.errorhandler(500)
def e500(e):
    return jsonify({"error": "Internal server error"}), 500


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    PORT  = int(os.getenv("PORT", 5000))
    DEBUG = os.getenv("FLASK_ENV", "development") != "production"
    print(f"🚀  بدّل API running on http://localhost:{PORT}")
    print(f"    Health:   http://localhost:{PORT}/api/health")
    print(f"    Listings: http://localhost:{PORT}/api/listings")
    print(f"    Contact:  http://localhost:{PORT}/api/contact")
    print(f"    Seed DB:  POST http://localhost:{PORT}/api/seed")
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG)
