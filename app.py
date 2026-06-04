import os
import base64
import re  # 🌟 أضفنا الـ Regex لتنظيف مخرجات الـ AI
from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
from pymongo import MongoClient
from bson import ObjectId
from bson.errors import InvalidId  # 🌟 لمنع الانهيارات عند معالجة الـ IDs
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemini-2.5-flash-lite"

app = Flask(__name__)
CORS(app)

MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI)
db = client["baddel_db"]

items_collection = db["items"]
trades_collection = db["trades"]
messages_collection = db["messages"]  # 🌟 مجموعة جديدة لتخزين رسائل الشات بين المستخدمين

def serialize_item(item):
    if item is None: return None
    item["_id"] = str(item["_id"])
    if "createdAt" in item and isinstance(item["createdAt"], datetime):
        item["createdAt"] = item["createdAt"].isoformat()
    return item

def serialize_trade(trade):
    if trade is None: return None
    trade["_id"] = str(trade["_id"])
    if "createdAt" in trade and isinstance(trade["createdAt"], datetime):
        trade["createdAt"] = trade["createdAt"].isoformat()
    return trade

def serialize_message(msg):
    if msg is None: return None
    msg["_id"] = str(msg["_id"])
    if "timestamp" in msg and isinstance(msg["timestamp"], datetime):
        msg["timestamp"] = msg["timestamp"].isoformat()
    return msg

SYSTEM_PROMPT = """
You are a helpful assistant for the 'Baddel' bartering platform. 
You MUST respond in the same language the user uses to communicate with you. 
If the user speaks English, respond in English. If they speak Arabic, respond in Arabic.
"""

@app.route("/")
def home():
    return jsonify({"status": "backend is alive"})

# ── Items API ──
@app.route('/api/items', methods=['GET'])
def get_items():
    try:
        cursor = items_collection.find().sort("createdAt", -1).limit(100) # 🌟 تحديد سقف حماية للميموري
        items = [serialize_item(item) for item in cursor]
        return jsonify(items), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/items', methods=['POST'])
def add_item():
    try:
        data = request.get_json()
        category = data.get("category", "أغراض")
        icon = data.get("icon")
        
        if not icon:
            if "إلكترونيات" in category or "Electronics" in category:
                icon = "💻"
            elif "رياضة" in category or "Sports" in category:
                icon = "🚲"
            else:
                icon = "📦"

        new_item = {
            "title": data.get("title"),
            "category": category,
            "icon": icon,
            "swapFor": data.get("swapFor"),
            "location": data.get("location", "نابلس"),
            "user": data.get("user") or data.get("owner_name") or "أحمد m.",
            "desc": data.get("desc", "خالية من الخدوش واستخدام خفيف جداً"),
            "image": data.get("image", "https://images.unsplash.com/photo-1544816155-12df9643f363?w=500"),
            "createdAt": datetime.utcnow()
        }
        
        result = items_collection.insert_one(new_item)
        new_item["_id"] = str(result.inserted_id)
        new_item["createdAt"] = new_item["createdAt"].isoformat()
        return jsonify(new_item), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ── Trades API ──
@app.route('/api/trades', methods=['POST'])
def create_trade():
    try:
        data = request.get_json()
        new_trade = {
            "item_id": data.get("item_id"),
            "item_title": data.get("item_title"),
            "owner_name": data.get("owner_name", "صاحب السلعة"),
            "offerer_name": data.get("offerer_name", "مستخدم مبادر"),
            "offered_item": data.get("offered_item"),
            "status": "pending",
            "createdAt": datetime.utcnow()
        }
        result = trades_collection.insert_one(new_trade)
        new_trade["_id"] = str(result.inserted_id)
        new_trade["createdAt"] = new_trade["createdAt"].isoformat()
        return jsonify(new_trade), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/trades', methods=['GET'])
def get_trades():
    try:
        cursor = trades_collection.find().sort("createdAt", -1)
        trades = [serialize_trade(trade) for trade in cursor]
        return jsonify(trades), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/trades/<trade_id>', methods=['PATCH'])
def update_trade_status(trade_id):
    try:
        if not ObjectId.is_valid(trade_id):
            return jsonify({"error": "معرّف العرض غير صالح الفتح أو التحديث"}), 400
            
        data = request.get_json()
        new_status = data.get("status")
        
        result = trades_collection.update_one(
            {"_id": ObjectId(trade_id)},
            {"$set": {"status": new_status}}
        )
        if result.modified_count > 0:
            return jsonify({"message": f"تم تحديث حالة العرض بنجاح إلى {new_status}"}), 200
            return jsonify({"error": "لم يتم العثور على العرض المطلوب"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ── 🌟 نظام شات المقايضة المباشر (Chat Room API) ──

@app.route('/api/chat/send', methods=['POST'])
def send_chat_message():
    """ إرسال رسالة جديدة داخل شات المقايضة المقبولة """
    try:
        data = request.get_json()
        trade_id = data.get("trade_id")
        sender = data.get("sender", "مستخدم")
        text = data.get("text", "").strip()

        if not trade_id or not text:
            return jsonify({"error": "بيانات الرسالة ناقصة"}), 400

        new_msg = {
            "trade_id": trade_id,
            "sender": sender,
            "text": text,
            "timestamp": datetime.utcnow()
        }
        result = messages_collection.insert_one(new_msg)
        return jsonify(serialize_message(new_msg)), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/chat/<trade_id>', methods=['GET'])
def get_chat_messages(trade_id):
    """ جلب تاريخ الرسائل الخاص بغرفة مقايضة معينة """
    try:
        cursor = messages_collection.find({"trade_id": trade_id}).sort("timestamp", 1)
        messages = [serialize_message(msg) for msg in cursor]
        return jsonify(messages), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── Chatbot API (الذكاء الاصطناعي العام) ──
@app.route("/chat", methods=["POST"])
def chat():
    try:
        user_msg = request.json["message"]
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg}
                ]
            }
        )
        reply = response.json()["choices"][0]["message"]["content"]
        return jsonify({"reply": reply}), 200
    except Exception as e:
        return jsonify({"reply": "عذراً، واجهت مشكلة في الاتصال بجمناي عبر OpenRouter."}), 500

# ── Vision API ──
@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        if 'image' not in request.files:
            return jsonify({"result": "الرجاء رفع صورة السلعة أولاً"}), 400
            
        image_file = request.files["image"]
        custom_prompt = request.form.get("prompt", "حلل هذا الغرض المعروض للمقايضة واقترح قيمته أو أشياء يمكن مقايضتها به في فلسطين.")
        
        full_prompt = f"{SYSTEM_PROMPT}\nطلب المستخدم: {custom_prompt}"

        image_bytes = image_file.read()
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
        image_url = f"data:image/jpeg;base64,{image_b64}"
        
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": VISION_MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": full_prompt},
                        {"type": "image_url", "image_url": {"url": image_url}}
                    ]
                }]
            }
        )
        answer = response.json()["choices"][0]["message"]["content"]
        return jsonify({"result": answer}), 200
    except Exception as e:
        return jsonify({"result": "فشل تحليل الصورة، تأكد من إعداد الـ API Key بشكل صحيح."}), 500

# ── AI Semantic Search API ──
@app.route('/api/ai/search', methods=['GET'])
def ai_search():
    try:
        query = request.args.get('query', '').strip()
        if not query: return jsonify([]), 200
            
        all_items = list(items_collection.find().sort("createdAt", -1).limit(40))
        if not all_items: return jsonify([]), 200
            
        items_summary = ""
        for index, item in enumerate(all_items):
            items_summary += f"[{index}]: العنوان: {item['title']}, الوصف: {item.get('desc', '')}, المقابل: {item.get('swapFor', '')}\n"
        
        search_prompt = (
            f"لديك قائمة الأغراض التالية المتاحة للمقايضة:\n{items_summary}\n"
            f"المستخدم يبحث عن شيء يطابق المعنى التالي: '{query}'\n"
            "حلل المعنى واصطد الأغراض المناسبة لطلب المستخدم حتى لو لم تتطابق الكلمات حرفياً. "
            "أعد لي فقط الأرقام الترتيبية للأغراض المناسبة مفصولة بفاصلة، مثل: 0,2 أو رد بـ 'لاشيء' إن لم تجد إطلاقاً. "
            "ممنوع كتابة أي كلمة شرح إضافية خارج الأرقام والفاصلة."
        )
        
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": search_prompt}],
                "temperature": 0.1  # 🌟 تقليل العشوائية لضمان عودة الأرقام بدقة
            }
        )
        
        ai_result = response.json()["choices"][0]["message"]["content"].strip()
        
        if "لاشيء" in ai_result or not ai_result: 
            return jsonify([]), 200
            
        matched_indices = [int(x) for x in re.findall(r'\d+', ai_result)]
        
        filtered_items = [serialize_item(all_items[i]) for i in matched_indices if i < len(all_items)]
        return jsonify(filtered_items), 200
    except Exception as e:
        print(f"Search AI Error: {str(e)}")
        return jsonify([]), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)