# -*- coding: utf-8 -*-
"""
Voice2Text - Standalone Telegram Voice-to-Text Bot
Extracted and rebuilt from the AsoLand STT flow.

Features:
- Telegram voice -> text
- Persian, Sorani Kurdish, English, Arabic, French, Russian, Kurmanji Kurdish
- Auto language detection
- Sorani-specific STT endpoint with Whisper fallback
- Groq Whisper transcription for all other languages
- Clean multilingual UI
- Per-user language preference persistence
- Safe temporary-file handling
- Render/Docker friendly
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from contextvars import ContextVar
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import threading

from aiohttp import web
import httpx
import edge_tts
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ============================================================
# CONFIG
# ============================================================

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
KURDISH_STT_KEY = os.getenv("KURDISH_STT_KEY", "").strip()
KURDISH_TTS_KEY = os.getenv("KURDISH_TTS_KEY", "").strip()

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_STT_MODEL = "whisper-large-v3"
KURDISH_STT_URL = "https://www.kurdishtts.com/api/stt-proxy"

# Telegram voice messages are normally much smaller, but this guard
# prevents accidental huge uploads from consuming resources.
MAX_VOICE_SIZE = 20 * 1024 * 1024
MAX_TEXT_LENGTH = 12000
TTS_CHUNK_SIZE = 1800

# Keep the same practical behavior as the original bot:
# no artificial per-day transcription limit is imposed here.
REQUEST_TIMEOUT = httpx.Timeout(120.0, connect=20.0)

LANGUAGES = {
    "fa": {
        "name": "🇮🇷 فارسی",
        "native": "فارسی",
        "whisper": "fa",
    },
    "ckb": {
        "name": "☀️ کوردی سۆرانی",
        "native": "کوردی سۆرانی",
        # Whisper does not expose a separate Sorani ISO code in the
        # original flow; Sorani uses the dedicated endpoint first.
        "whisper": "ku",
    },
    "en": {
        "name": "🇬🇧 English",
        "native": "English",
        "whisper": "en",
    },
    "ar": {
        "name": "🇸🇦 العربية",
        "native": "العربية",
        "whisper": "ar",
    },
    "fr": {
        "name": "🇫🇷 Français",
        "native": "Français",
        "whisper": "fr",
    },
    "ru": {
        "name": "🇷🇺 Русский",
        "native": "Русский",
        "whisper": "ru",
    },
    "ku": {
        "name": "🟢 کوردی کرمانجی",
        "native": "Kurdî Kurmancî",
        "whisper": "ku",
    },
    "tr": {
        "name": "🇹🇷 Türkçe",
        "native": "Türkçe",
        "whisper": "tr",
    },
    "auto": {
        "name": "🌐 تشخیص خودکار",
        "native": "Auto",
        "whisper": None,
    },
}

TTS_VOICES = {
    "fa": "fa-IR-DilaraNeural",
    "en": "en-US-AvaMultilingualNeural",
    "ar": "ar-IQ-RanaNeural",
    "fr": "fr-FR-DeniseNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "tr": "tr-TR-EmelNeural",
}

# Kurdish Sorani/Kurmanji require a real Kurdish TTS backend.
# The KurdishTTS API explicitly supports both dialects and provides dedicated voices.
KURDISH_TTS_SPEAKERS = {
    "ckb": os.getenv("KURDISH_SORANI_VOICE", "sorani_85").strip(),
    "ku": os.getenv("KURDISH_KURMANJI_VOICE", "kurmanji_6").strip(),
}
# Google TTS is intentionally NOT used for Kurdish: the generic `ku` route
# does not guarantee Sorani/Kurmanji speech and was the reason Kurdish TTS
# could fail in the previous build.

UI_LANGUAGES = ("fa", "ckb", "en", "ar", "fr", "ru", "ku", "tr")
USER_LANG_FILE = Path("user_languages.json")
user_ui_languages: dict[str, str] = {}
CURRENT_UI_LANG = ContextVar("voice2text_ui_lang", default="fa")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("Voice2Text")

# ============================================================
# USER / CONVERSION STATISTICS
# ============================================================
ADMIN_USER_IDS = {
    item.strip()
    for item in os.getenv("ADMIN_USER_IDS", "").split(",")
    if item.strip().isdigit()
}
ADMIN_USERNAMES = {
    item.strip().lstrip("@").lower()
    for item in os.getenv("ADMIN_USERNAMES", "Sir_Aso").split(",")
    if item.strip()
}
STATS_FILE = Path(os.getenv("STATS_FILE", "voice2text_stats.json"))
STATS_TIMEZONE = os.getenv("STATS_TIMEZONE", "UTC").strip() or "UTC"
ONLINE_WINDOW_MINUTES = max(1, int(os.getenv("ONLINE_WINDOW_MINUTES", "10") or "10"))
_stats_lock = threading.Lock()

def _stats_now() -> datetime:
    try:
        return datetime.now(ZoneInfo(STATS_TIMEZONE))
    except Exception:
        return datetime.now(timezone.utc)

def _new_stats() -> dict:
    return {
        "users": {},
        "conversions": {"total": 0, "stt": 0, "tts": 0, "errors": 0},
        "daily": {},
        "languages": {},
    }

stats = _new_stats()

def _atomic_stats_save() -> None:
    tmp = STATS_FILE.with_name(f".{STATS_FILE.name}.tmp")
    try:
        tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, STATS_FILE)
    except Exception:
        logger.exception("Could not save statistics")
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass

def load_stats() -> None:
    global stats
    if not STATS_FILE.exists():
        stats = _new_stats()
        return
    try:
        raw = json.loads(STATS_FILE.read_text(encoding="utf-8"))
        base = _new_stats()
        if isinstance(raw, dict):
            if isinstance(raw.get("users"), dict):
                base["users"] = raw["users"]
            if isinstance(raw.get("conversions"), dict):
                base["conversions"].update(raw["conversions"])
            if isinstance(raw.get("daily"), dict):
                base["daily"] = raw["daily"]
            if isinstance(raw.get("languages"), dict):
                base["languages"] = raw["languages"]
        stats = base
    except Exception:
        logger.exception("Could not load statistics; starting with empty stats")
        stats = _new_stats()

def is_admin(user) -> bool:
    if not user:
        return False
    if str(user.id) in ADMIN_USER_IDS:
        return True
    username = (user.username or "").strip().lstrip("@").lower()
    return bool(username and username in ADMIN_USERNAMES)

def _today_key() -> str:
    return _stats_now().date().isoformat()

def record_user_activity(user) -> None:
    if not user:
        return
    now = _stats_now().isoformat()
    uid = str(user.id)
    today = _today_key()
    with _stats_lock:
        old = stats["users"].get(uid)
        if not old:
            stats["users"][uid] = {
                "first_seen": today,
                "last_seen": now,
                "username": user.username or "",
                "first_name": user.first_name or "",
            }
            daily = stats["daily"].setdefault(
                today, {"users": 0, "active": 0, "conversions": 0}
            )
            daily["users"] += 1
        else:
            old["last_seen"] = now
            old["username"] = user.username or old.get("username", "")
            old["first_name"] = user.first_name or old.get("first_name", "")
        daily = stats["daily"].setdefault(
            today, {"users": 0, "active": 0, "conversions": 0}
        )
        daily["active"] = sum(
            1 for item in stats["users"].values()
            if str(item.get("last_seen", "")).startswith(today)
        )
        _atomic_stats_save()

def record_conversion(user, kind: str, language: str) -> None:
    today = _today_key()
    with _stats_lock:
        stats["conversions"]["total"] += 1
        stats["conversions"][kind] = stats["conversions"].get(kind, 0) + 1
        daily = stats["daily"].setdefault(
            today, {"users": 0, "active": 0, "conversions": 0}
        )
        daily["conversions"] += 1
        lang = stats["languages"].setdefault(
            language, {"stt": 0, "tts": 0, "total": 0}
        )
        lang[kind] = lang.get(kind, 0) + 1
        lang["total"] = lang.get("total", 0) + 1
        _atomic_stats_save()

def record_conversion_error() -> None:
    with _stats_lock:
        stats["conversions"]["errors"] += 1
        _atomic_stats_save()

def stats_snapshot() -> dict:
    now = _stats_now()
    today = now.date().isoformat()
    cutoff = now.timestamp() - ONLINE_WINDOW_MINUTES * 60
    online = 0
    today_users = 0
    active_today = 0
    for item in stats["users"].values():
        if item.get("first_seen") == today:
            today_users += 1
        last_seen = item.get("last_seen")
        if not last_seen:
            continue
        try:
            dt = datetime.fromisoformat(last_seen)
            if dt.timestamp() >= cutoff:
                online += 1
            if dt.date().isoformat() == today:
                active_today += 1
        except Exception:
            continue
    daily = stats["daily"].get(today, {})
    return {
        "total_users": len(stats["users"]),
        "online": online,
        "today_users": today_users,
        "active_today": active_today,
        "total_conversions": stats["conversions"].get("total", 0),
        "stt": stats["conversions"].get("stt", 0),
        "tts": stats["conversions"].get("tts", 0),
        "today_conversions": daily.get("conversions", 0),
        "errors": stats["conversions"].get("errors", 0),
        "online_window": ONLINE_WINDOW_MINUTES,
        "languages": dict(stats["languages"]),
    }

def format_stats() -> str:
    s = stats_snapshot()
    lang_names = {
        "fa": "🇮🇷 فارسی",
        "ckb": "☀️ سۆرانی",
        "en": "🇬🇧 English",
        "ar": "🇸🇦 العربية",
        "fr": "🇫🇷 Français",
        "ru": "🇷🇺 Русский",
        "ku": "🟢 Kurmancî",
        "tr": "🇹🇷 Türkçe",
    }
    lines = [
        "📊 <b>آمار Voice2Text</b>",
        "",
        f"👥 کل کاربران: <b>{s['total_users']:,}</b>",
        f"🟢 آنلاین ({s['online_window']} دقیقه اخیر): <b>{s['online']:,}</b>",
        f"📅 کاربران جدید امروز: <b>{s['today_users']:,}</b>",
        f"⚡ کاربران فعال امروز: <b>{s['active_today']:,}</b>",
        "",
        f"🔄 کل تبدیل‌ها: <b>{s['total_conversions']:,}</b>",
        f"🎤 ویس → متن: <b>{s['stt']:,}</b>",
        f"🔊 متن → صوت: <b>{s['tts']:,}</b>",
        f"📈 تبدیل‌های امروز: <b>{s['today_conversions']:,}</b>",
        f"⚠️ خطاهای تبدیل: <b>{s['errors']:,}</b>",
        "",
        "🌍 <b>آمار زبان‌ها</b>",
    ]
    if s["languages"]:
        for code, values in sorted(
            s["languages"].items(),
            key=lambda item: item[1].get("total", 0),
            reverse=True,
        ):
            lines.append(f"{lang_names.get(code, code)}: {values.get('total', 0):,}")
    else:
        lines.append("هنوز تبدیلی ثبت نشده است.")
    return "\n".join(lines)


# ============================================================
# MULTILINGUAL UI
# ============================================================

UI = {
    "fa": {
        "start": (
            "🎙 <b>Voice2Text</b>\n\n"
            "ویس خودت رو به متن تبدیل کن.\n"
            "زبان گفتار رو انتخاب کن و بعد ویس رو بفرست.\n\n"
            "✨ سریع • دقیق • ساده"
        ),
        "choose_stt": "🎙 <b>انتخاب زبان گفتار</b>\n\nزبانی که داخل ویس صحبت می‌شود را انتخاب کن:",
        "choose_ui": "🌐 <b>زبان رابط کاربری</b>\n\nزبان رابط را انتخاب کن:",
        "selected": "✅ زبان گفتار: <b>{name}</b>\n\n🎤 حالا ویس رو بفرست.",
        "processing": "🎧 در حال تبدیل ویس به متن...\n⏳ لطفاً چند لحظه صبر کن.",
        "result": "✅ <b>متن تبدیل‌شده:</b>\n\n<code>{text}</code>",
        "failed": "❌ تبدیل ویس انجام نشد.\n\nممکن است صدا واضح نباشد یا سرویس موقتاً در دسترس نباشد.",
        "error": "❌ خطا در تبدیل ویس.\n\nلطفاً دوباره تلاش کن.",
        "too_large": "❌ حجم ویس بیش از حد مجاز است. حداکثر ۲۰ مگابایت.",
        "voice_only": "🎤 لطفاً یک پیام صوتی (Voice) ارسال کن.",
        "help": (
            "ℹ️ <b>راهنمای Voice2Text</b>\n\n"
            "1️⃣ روی «🎙 تبدیل ویس به متن» بزن.\n"
            "2️⃣ زبان گفتار را انتخاب کن.\n"
            "3️⃣ ویس را ارسال کن.\n"
            "4️⃣ متن آماده می‌شود.\n\n"
            "زبان‌های گفتار:\n"
            "🇮🇷 فارسی\n☀️ کوردی سۆرانی\n🇬🇧 English\n"
            "🇸🇦 العربية\n🇫🇷 Français\n🇷🇺 Русский\n"
            "🟢 کوردی کرمانجی\n🌐 تشخیص خودکار"
        ),
        "language_saved": "✅ زبان رابط کاربری تغییر کرد.",
        "back": "🔙 برگشت",
        "home": "🏠 صفحه اصلی",
        "new_voice": "🎤 ویس جدید",
        "voice_to_text": "🎙 تبدیل ویس به متن",
        "ui_language": "🌐 زبان رابط کاربری",
        "speech_language": "🗣️ زبان تبدیل",
        "restart": "🔄 ری‌استارت",
        "help_btn": "ℹ️ راهنما",
        "cancel": "❌ لغو",
    },
    "ckb": {
        "start": (
            "🎙 <b>Voice2Text</b>\n\n"
            "دەنگەکەت بکە بە دەق.\n"
            "زمانی قسەکردن هەڵبژێرە و پاشان دەنگەکە بنێرە.\n\n"
            "✨ خێرا • ورد • سادە"
        ),
        "choose_stt": "🎙 <b>زمانی دەنگ هەڵبژێرە</b>\n\nزمانی ناو دەنگەکە هەڵبژێرە:",
        "choose_ui": "🌐 <b>زمانی ڕووکار</b>\n\nزمانی ڕووکار هەڵبژێرە:",
        "selected": "✅ زمانی دەنگ: <b>{name}</b>\n\n🎤 ئێستا دەنگەکە بنێرە.",
        "processing": "🎧 دەنگ دەگۆڕدرێت بۆ دەق...\n⏳ تکایە چاوەڕێ بکە.",
        "result": "✅ <b>دەقی گۆڕدراو:</b>\n\n<code>{text}</code>",
        "failed": "❌ گۆڕینی دەنگ سەرکەوتوو نەبوو.\n\nلەوانەیە دەنگەکە ڕوون نەبێت یان خزمەتگوزارییەکە کاتییە بەردەست نەبێت.",
        "error": "❌ هەڵە لە گۆڕینی دەنگ.\n\nتکایە دووبارە هەوڵ بدە.",
        "too_large": "❌ قەبارەی دەنگ زۆرە. زۆرترین ٢٠ مێگابایتە.",
        "voice_only": "🎤 تکایە نامەی دەنگی (Voice) بنێرە.",
        "help": (
            "ℹ️ <b>ڕێنمایی Voice2Text</b>\n\n"
            "1️⃣ «🎙 گۆڕینی دەنگ بۆ دەق» هەڵبژێرە.\n"
            "2️⃣ زمانی دەنگ هەڵبژێرە.\n"
            "3️⃣ دەنگەکە بنێرە.\n"
            "4️⃣ دەقەکە ئامادە دەبێت."
        ),
        "language_saved": "✅ زمانی ڕووکار گۆڕدرا.",
        "back": "🔙 گەڕانەوە",
        "home": "🏠 سەرەتا",
        "new_voice": "🎤 دەنگی نوێ",
        "voice_to_text": "🎙 دەنگ بۆ دەق",
        "ui_language": "🌐 زمانی ڕووکار",
        "speech_language": "🗣️ زمانی گۆڕین",
        "restart": "🔄 دەستپێکردنەوە",
        "help_btn": "ℹ️ ڕێنمایی",
        "cancel": "❌ هەڵوەشاندنەوە",
    },
    "en": {
        "start": (
            "🎙 <b>Voice2Text</b>\n\n"
            "Turn your voice message into text.\n"
            "Choose the spoken language, then send your voice.\n\n"
            "✨ Fast • Accurate • Simple"
        ),
        "choose_stt": "🎙 <b>Choose speech language</b>\n\nSelect the language spoken in the voice message:",
        "choose_ui": "🌐 <b>Interface language</b>\n\nChoose your interface language:",
        "selected": "✅ Speech language: <b>{name}</b>\n\n🎤 Now send your voice message.",
        "processing": "🎧 Converting voice to text...\n⏳ Please wait.",
        "result": "✅ <b>Transcribed text:</b>\n\n<code>{text}</code>",
        "failed": "❌ Voice conversion failed.\n\nThe audio may be unclear or the service may be temporarily unavailable.",
        "error": "❌ Error while converting the voice.\n\nPlease try again.",
        "too_large": "❌ Voice file is too large. Maximum size is 20 MB.",
        "voice_only": "🎤 Please send a Telegram voice message.",
        "help": (
            "ℹ️ <b>Voice2Text Help</b>\n\n"
            "1️⃣ Tap «🎙 Voice to Text».\n"
            "2️⃣ Choose the speech language.\n"
            "3️⃣ Send your voice message.\n"
            "4️⃣ Your text will be returned."
        ),
        "language_saved": "✅ Interface language changed.",
        "back": "🔙 Back",
        "home": "🏠 Home",
        "new_voice": "🎤 New voice",
        "voice_to_text": "🎙 Voice to Text",
        "ui_language": "🌐 Interface language",
        "speech_language": "🗣️ Conversion language",
        "restart": "🔄 Restart",
        "help_btn": "ℹ️ Help",
        "cancel": "❌ Cancel",
    },
    "ar": {
        "start": "🎙 <b>Voice2Text</b>\n\nحوّل رسالتك الصوتية إلى نص.\nاختر لغة الكلام ثم أرسل الصوت.",
        "choose_stt": "🎙 <b>اختر لغة الكلام</b>\n\nاختر اللغة المستخدمة في التسجيل:",
        "choose_ui": "🌐 <b>لغة الواجهة</b>\n\nاختر لغة الواجهة:",
        "selected": "✅ لغة الكلام: <b>{name}</b>\n\n🎤 أرسل رسالتك الصوتية الآن.",
        "processing": "🎧 جارٍ تحويل الصوت إلى نص...\n⏳ يرجى الانتظار.",
        "result": "✅ <b>النص:</b>\n\n<code>{text}</code>",
        "failed": "❌ تعذّر تحويل الصوت. حاول مرة أخرى.",
        "error": "❌ حدث خطأ أثناء تحويل الصوت.\nيرجى المحاولة مرة أخرى.",
        "too_large": "❌ الملف الصوتي كبير جداً. الحد الأقصى 20 ميغابايت.",
        "voice_only": "🎤 يرجى إرسال رسالة صوتية من تيليجرام.",
        "help": "ℹ️ <b>مساعدة Voice2Text</b>\n\nاختر اللغة ثم أرسل رسالة صوتية وسيتم تحويلها إلى نص.",
        "language_saved": "✅ تم تغيير لغة الواجهة.",
        "back": "🔙 رجوع",
        "home": "🏠 الرئيسية",
        "new_voice": "🎤 صوت جديد",
        "voice_to_text": "🎙 تحويل الصوت إلى نص",
        "ui_language": "🌐 لغة الواجهة",
        "speech_language": "🗣️ لغة التحويل",
        "restart": "🔄 إعادة التشغيل",
        "help_btn": "ℹ️ المساعدة",
        "cancel": "❌ إلغاء",
    },
    "fr": {
        "start": "🎙 <b>Voice2Text</b>\n\nTransformez votre message vocal en texte.\nChoisissez la langue parlée puis envoyez votre voix.",
        "choose_stt": "🎙 <b>Choisissez la langue parlée</b>\n\nSélectionnez la langue de l’enregistrement :",
        "choose_ui": "🌐 <b>Langue de l’interface</b>\n\nChoisissez la langue de l’interface :",
        "selected": "✅ Langue parlée : <b>{name}</b>\n\n🎤 Envoyez maintenant votre message vocal.",
        "processing": "🎧 Conversion de la voix en texte...\n⏳ Veuillez patienter.",
        "result": "✅ <b>Texte transcrit :</b>\n\n<code>{text}</code>",
        "failed": "❌ La conversion a échoué. Réessayez.",
        "error": "❌ Une erreur est survenue pendant la conversion. Réessayez.",
        "too_large": "❌ Le fichier vocal est trop volumineux. Maximum : 20 Mo.",
        "voice_only": "🎤 Veuillez envoyer un message vocal Telegram.",
        "help": "ℹ️ <b>Aide Voice2Text</b>\n\nChoisissez la langue, envoyez un message vocal et recevez le texte.",
        "language_saved": "✅ La langue de l’interface a été modifiée.",
        "back": "🔙 Retour",
        "home": "🏠 Accueil",
        "new_voice": "🎤 Nouvelle voix",
        "voice_to_text": "🎙 Voix vers texte",
        "ui_language": "🌐 Langue de l’interface",
        "speech_language": "🗣️ Langue de conversion",
        "restart": "🔄 Redémarrer",
        "help_btn": "ℹ️ Aide",
        "cancel": "❌ Annuler",
    },
    "ru": {
        "start": "🎙 <b>Voice2Text</b>\n\nПреобразуйте голосовое сообщение в текст.\nВыберите язык речи и отправьте голос.",
        "choose_stt": "🎙 <b>Выберите язык речи</b>\n\nВыберите язык записи:",
        "choose_ui": "🌐 <b>Язык интерфейса</b>\n\nВыберите язык интерфейса:",
        "selected": "✅ Язык речи: <b>{name}</b>\n\n🎤 Теперь отправьте голосовое сообщение.",
        "processing": "🎧 Преобразование голоса в текст...\n⏳ Подождите.",
        "result": "✅ <b>Распознанный текст:</b>\n\n<code>{text}</code>",
        "failed": "❌ Не удалось распознать голос. Попробуйте ещё раз.",
        "error": "❌ Ошибка при преобразовании голоса. Попробуйте ещё раз.",
        "too_large": "❌ Голосовой файл слишком большой. Максимум 20 МБ.",
        "voice_only": "🎤 Отправьте голосовое сообщение Telegram.",
        "help": "ℹ️ <b>Помощь Voice2Text</b>\n\nВыберите язык, отправьте голосовое сообщение и получите текст.",
        "language_saved": "✅ Язык интерфейса изменён.",
        "back": "🔙 Назад",
        "home": "🏠 Главная",
        "new_voice": "🎤 Новый голос",
        "voice_to_text": "🎙 Голос в текст",
        "ui_language": "🌐 Язык интерфейса",
        "speech_language": "🗣️ Язык преобразования",
        "restart": "🔄 Перезапуск",
        "help_btn": "ℹ️ Помощь",
        "cancel": "❌ Отмена",
    },
    "ku": {
        "start": "🎙 <b>Voice2Text</b>\n\nDengê xwe veguhezîne nivîsê.\nZimanê axaftinê hilbijêre û dengê xwe bişîne.",
        "choose_stt": "🎙 <b>Zimanê axaftinê hilbijêre</b>\n\nZimanê dengê hilbijêre:",
        "choose_ui": "🌐 <b>Zimanê rûkarê</b>\n\nZimanê rûkarê hilbijêre:",
        "selected": "✅ Zimanê axaftinê: <b>{name}</b>\n\n🎤 Niha dengê xwe bişîne.",
        "processing": "🎧 Deng tê veguhertin bo nivîs...\n⏳ Ji kerema xwe bisekine.",
        "result": "✅ <b>Nivîsa veguhertî:</b>\n\n<code>{text}</code>",
        "failed": "❌ Veguhertina dengê serneket. Ji kerema xwe dîsa biceribîne.",
        "error": "❌ Di veguhertina dengê de çewtî çêbû. Dîsa biceribîne.",
        "too_large": "❌ Pelê dengê pir mezin e. Herî zêde 20 MB.",
        "voice_only": "🎤 Ji kerema xwe peyameke dengî ya Telegram bişîne.",
        "help": "ℹ️ <b>Alîkariya Voice2Text</b>\n\nZiman hilbijêre, peyama dengî bişîne û nivîsê bistîne.",
        "language_saved": "✅ Zimanê rûkarê hat guhertin.",
        "back": "🔙 Vegere",
        "home": "🏠 Destpêk",
        "new_voice": "🎤 Dengê nû",
        "voice_to_text": "🎙 Deng bo nivîs",
        "ui_language": "🌐 Zimanê rûkarê",
        "help_btn": "ℹ️ Alîkarî",
        "cancel": "❌ Betal bike",
    },
}

# Turkish interface.
UI["tr"] = {
    "start": "🎙 <b>Voice2Text</b>\n\nSesli mesajını metne dönüştür.\nKonuşma dilini seç ve ardından sesli mesajını gönder.\n\n✨ Hızlı • Doğru • Basit",
    "choose_stt": "🎙 <b>Konuşma dilini seç</b>\n\nSesli mesajda konuşulan dili seç:",
    "choose_ui": "🌐 <b>Arayüz dili</b>\n\nArayüz dilini seç:",
    "selected": "✅ Konuşma dili: <b>{name}</b>\n\n🎤 Şimdi sesli mesajını gönder.",
    "processing": "🎧 Ses metne dönüştürülüyor...\n⏳ Lütfen bekle.",
    "result": "✅ <b>Dönüştürülen metin:</b>\n\n<code>{text}</code>",
    "failed": "❌ Ses dönüştürülemedi.\n\nSes net olmayabilir veya servis geçici olarak kullanılamıyor olabilir.",
    "error": "❌ Ses dönüştürülürken hata oluştu.\n\nLütfen tekrar dene.",
    "too_large": "❌ Ses dosyası çok büyük. Maksimum 20 MB.",
    "voice_only": "🎤 Lütfen bir Telegram sesli mesajı gönder.",
    "help": "ℹ️ <b>Voice2Text Yardım</b>\n\n1️⃣ «🎙 Sesi Metne Dönüştür» seçeneğine dokun.\n2️⃣ Konuşma dilini seç.\n3️⃣ Sesli mesajını gönder.\n4️⃣ Metnin hazır olacak.\n\nKonuşma dilleri: Farsça, Sorani Kürtçe, İngilizce, Arapça, Fransızca, Rusça, Kurmanci Kürtçe ve Türkçe.",
    "language_saved": "✅ Arayüz dili değiştirildi.",
    "back": "🔙 Geri",
    "home": "🏠 Ana Sayfa",
    "new_voice": "🎤 Yeni ses",
    "voice_to_text": "🎙 Sesi Metne Dönüştür",
    "ui_language": "🌐 Arayüz Dili",
    "speech_language": "🗣️ Dönüşüm Dili",
    "restart": "🔄 Yeniden Başlat",
    "help_btn": "ℹ️ Yardım",
    "cancel": "❌ İptal",
}

TTS_UI = {
    "fa": {"text_to_speech":"🔊 متن به صوت", "choose_tts":"🔊 <b>انتخاب زبان صوت</b>\n\nزبانی که می‌خواهی متن با آن خوانده شود را انتخاب کن:", "tts_prompt":"📝 <b>متن را بفرست</b>\n\nمتنت را ارسال کن تا به صوت تبدیلش کنم.", "tts_processing":"🔊 در حال ساخت صوت...\n⏳ لطفاً چند لحظه صبر کن.", "tts_failed":"❌ ساخت صوت انجام نشد. لطفاً دوباره تلاش کن.", "tts_too_long":"❌ متن خیلی طولانی است. حداکثر ۱۲۰۰۰ کاراکتر.", "tts_done":"✅ صوت آماده شد.", "tts_lang":"🗣️ زبان صوت", "tts_error":"❌ خطا در تبدیل متن به صوت. لطفاً دوباره تلاش کن."},
    "ckb": {"text_to_speech":"🔊 دەق بۆ دەنگ", "choose_tts":"🔊 <b>زمانی دەنگ هەڵبژێرە</b>\n\nزمانی دەنگی خوێندنەوە هەڵبژێرە:", "tts_prompt":"📝 <b>دەقەکە بنێرە</b>\n\nدەقەکەت بنێرە تا بیکەم بە دەنگ.", "tts_processing":"🔊 دەنگ دروست دەکرێت...\n⏳ تکایە چاوەڕێ بکە.", "tts_failed":"❌ دروستکردنی دەنگ سەرکەوتوو نەبوو.", "tts_too_long":"❌ دەقەکە زۆر درێژە. زۆرترین ١٢٠٠٠ پیتە.", "tts_done":"✅ دەنگەکە ئامادەیە.", "tts_lang":"🗣️ زمانی دەنگ", "tts_error":"❌ هەڵە لە گۆڕینی دەق بۆ دەنگ."},
    "en": {"text_to_speech":"🔊 Text to Speech", "choose_tts":"🔊 <b>Choose voice language</b>\n\nSelect the language for the generated speech:", "tts_prompt":"📝 <b>Send your text</b>\n\nSend the text you want me to convert to speech.", "tts_processing":"🔊 Generating audio...\n⏳ Please wait.", "tts_failed":"❌ Could not generate the audio. Please try again.", "tts_too_long":"❌ Text is too long. Maximum is 12,000 characters.", "tts_done":"✅ Audio is ready.", "tts_lang":"🗣️ Voice language", "tts_error":"❌ Text-to-speech failed. Please try again."},
    "ar": {"text_to_speech":"🔊 تحويل النص إلى صوت", "choose_tts":"🔊 <b>اختر لغة الصوت</b>\n\nاختر لغة الصوت الذي سيتم إنشاؤه:", "tts_prompt":"📝 <b>أرسل النص</b>\n\nأرسل النص الذي تريد تحويله إلى صوت.", "tts_processing":"🔊 جارٍ إنشاء الصوت...\n⏳ يرجى الانتظار.", "tts_failed":"❌ تعذر إنشاء الصوت. حاول مرة أخرى.", "tts_too_long":"❌ النص طويل جداً. الحد الأقصى 12000 حرف.", "tts_done":"✅ الصوت جاهز.", "tts_lang":"🗣️ لغة الصوت", "tts_error":"❌ فشل تحويل النص إلى صوت. حاول مرة أخرى."},
    "fr": {"text_to_speech":"🔊 Texte vers audio", "choose_tts":"🔊 <b>Choisissez la langue audio</b>\n\nSélectionnez la langue de la voix :", "tts_prompt":"📝 <b>Envoyez votre texte</b>\n\nEnvoyez le texte à convertir en audio.", "tts_processing":"🔊 Génération de l’audio...\n⏳ Veuillez patienter.", "tts_failed":"❌ Impossible de générer l’audio. Réessayez.", "tts_too_long":"❌ Texte trop long. Maximum : 12 000 caractères.", "tts_done":"✅ Audio prêt.", "tts_lang":"🗣️ Langue audio", "tts_error":"❌ Échec de la conversion texte-audio. Réessayez."},
    "ru": {"text_to_speech":"🔊 Текст в речь", "choose_tts":"🔊 <b>Выберите язык голоса</b>\n\nВыберите язык для озвучки:", "tts_prompt":"📝 <b>Отправьте текст</b>\n\nОтправьте текст, который нужно озвучить.", "tts_processing":"🔊 Создание аудио...\n⏳ Подождите.", "tts_failed":"❌ Не удалось создать аудио. Попробуйте ещё раз.", "tts_too_long":"❌ Текст слишком длинный. Максимум 12000 символов.", "tts_done":"✅ Аудио готово.", "tts_lang":"🗣️ Язык голоса", "tts_error":"❌ Ошибка преобразования текста в речь."},
    "ku": {"text_to_speech":"🔊 Nivîs bo deng", "choose_tts":"🔊 <b>Zimanê dengê hilbijêre</b>\n\nZimanê dengê ku tê çêkirin hilbijêre:", "tts_prompt":"📝 <b>Nivîsê bişîne</b>\n\nNivîsê bişîne da ku bike deng.", "tts_processing":"🔊 Deng tê çêkirin...\n⏳ Ji kerema xwe bisekine.", "tts_failed":"❌ Deng nehat çêkirin. Dîsa biceribîne.", "tts_too_long":"❌ Nivîs pir dirêj e. Herî zêde 12000 karakter.", "tts_done":"✅ Deng amade ye.", "tts_lang":"🗣️ Zimanê dengê", "tts_error":"❌ Di veguherandina nivîsê bo deng de çewtî çêbû."},
    "tr": {"text_to_speech":"🔊 Metinden Sese", "choose_tts":"🔊 <b>Ses dilini seç</b>\n\nOluşturulacak sesin dilini seç:", "tts_prompt":"📝 <b>Metnini gönder</b>\n\nSese dönüştürmek istediğin metni gönder.", "tts_processing":"🔊 Ses oluşturuluyor...\n⏳ Lütfen bekle.", "tts_failed":"❌ Ses oluşturulamadı. Lütfen tekrar dene.", "tts_too_long":"❌ Metin çok uzun. Maksimum 12.000 karakter.", "tts_done":"✅ Ses hazır.", "tts_lang":"🗣️ Ses dili", "tts_error":"❌ Metinden sese dönüştürme başarısız oldu."},
}
for lang in UI_LANGUAGES:
    UI[lang].update(TTS_UI[lang])

UI_EXTRA = {
    "fa": {"support": "📩 <b>ارتباط با پشتیبانی:</b> @Sir_Aso", "stats_btn": "📊 آمار ربات"},
    "ckb": {"support": "📩 <b>پەیوەندی بە پشتگیری:</b> @Sir_Aso", "stats_btn": "📊 ئاماری بۆتەکە"},
    "en": {"support": "📩 <b>Support:</b> @Sir_Aso", "stats_btn": "📊 Bot statistics"},
    "ar": {"support": "📩 <b>الدعم:</b> @Sir_Aso", "stats_btn": "📊 إحصائيات البوت"},
    "fr": {"support": "📩 <b>Support :</b> @Sir_Aso", "stats_btn": "📊 Statistiques du bot"},
    "ru": {"support": "📩 <b>Поддержка:</b> @Sir_Aso", "stats_btn": "📊 Статистика бота"},
    "ku": {"support": "📩 <b>Ji bo pêwendiyê:</b> @Sir_Aso", "stats_btn": "📊 Statîstîkên botê"},
    "tr": {"support": "📩 <b>Destek:</b> @Sir_Aso", "stats_btn": "📊 Bot istatistikleri"},
}
for lang in UI_LANGUAGES:
    UI[lang].update(UI_EXTRA[lang])

# Fill any accidental missing UI keys with English; this keeps callbacks safe.
for lang in UI_LANGUAGES:
    for key in UI["en"]:
        UI[lang].setdefault(key, UI["en"][key])


def get_ui_lang(user_id: int) -> str:
    return user_ui_languages.get(str(user_id), "fa")


def save_ui_languages() -> None:
    tmp = USER_LANG_FILE.with_suffix(".tmp")
    try:
        tmp.write_text(
            json.dumps(user_ui_languages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, USER_LANG_FILE)
    except Exception:
        logger.exception("Could not save UI language file")
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def load_ui_languages() -> None:
    global user_ui_languages
    if not USER_LANG_FILE.exists():
        return
    try:
        raw = json.loads(USER_LANG_FILE.read_text(encoding="utf-8"))
        user_ui_languages = {
            str(k): v for k, v in raw.items() if v in UI_LANGUAGES
        }
    except Exception:
        logger.exception("Could not load UI language file")
        user_ui_languages = {}


def T(user_id: int, key: str, **kwargs) -> str:
    lang = get_ui_lang(user_id)
    value = UI.get(lang, UI["fa"]).get(key, UI["en"].get(key, key))
    return value.format(**kwargs)


def LButton(user_id: int, text: str, callback_data: str | None = None, url: str | None = None):
    return InlineKeyboardButton(
        text,
        callback_data=callback_data,
        url=url,
    )


# ============================================================
# KEYBOARDS
# ============================================================

def main_keyboard(user_id: int, user=None) -> InlineKeyboardMarkup:
    rows = [
        [
            LButton(user_id, T(user_id, "voice_to_text"), "voice_to_text"),
            LButton(user_id, T(user_id, "text_to_speech"), "text_to_speech"),
        ],
        [
            LButton(user_id, T(user_id, "speech_language"), "voice_to_text"),
            LButton(user_id, T(user_id, "tts_lang"), "tts_language"),
        ],
        [LButton(user_id, T(user_id, "ui_language"), "ui_language")],
        [
            LButton(user_id, T(user_id, "help_btn"), "help"),
            LButton(user_id, T(user_id, "restart"), "restart"),
        ],
    ]
    if is_admin(user):
        rows.append([LButton(user_id, T(user_id, "stats_btn"), "stats")])
    return InlineKeyboardMarkup(rows)


def ui_language_keyboard(user_id: int) -> InlineKeyboardMarkup:
    labels = {
        "fa": "🇮🇷 فارسی",
        "ckb": "☀️ کوردی سۆرانی",
        "en": "🇬🇧 English",
        "ar": "🇸🇦 العربية",
        "fr": "🇫🇷 Français",
        "ru": "🇷🇺 Русский",
        "ku": "🟢 Kurdî Kurmancî",
        "tr": "🇹🇷 Türkçe",
    }
    rows = []
    items = list(labels.items())
    for i in range(0, len(items), 2):
        row = [LButton(user_id, items[i][1], f"ui_lang_{items[i][0]}")]
        if i + 1 < len(items):
            row.append(LButton(user_id, items[i + 1][1], f"ui_lang_{items[i + 1][0]}"))
        rows.append(row)
    rows.append([LButton(user_id, T(user_id, "home"), "home")])
    return InlineKeyboardMarkup(rows)


def tts_language_keyboard(user_id: int) -> InlineKeyboardMarkup:
    order = ["fa", "ckb", "en", "ar", "fr", "ru", "ku", "tr"]
    rows = []
    for i in range(0, len(order), 2):
        row = [LButton(user_id, LANGUAGES[order[i]]["name"], f"tts_lang_{order[i]}")]
        if i + 1 < len(order):
            row.append(LButton(user_id, LANGUAGES[order[i + 1]]["name"], f"tts_lang_{order[i + 1]}"))
        rows.append(row)
    rows.append([LButton(user_id, T(user_id, "home"), "home")])
    return InlineKeyboardMarkup(rows)


def stt_language_keyboard(user_id: int) -> InlineKeyboardMarkup:
    order = ["fa", "ckb", "en", "ar", "fr", "ru", "ku", "tr", "auto"]
    rows = []
    for i in range(0, len(order), 2):
        row = [LButton(user_id, LANGUAGES[order[i]]["name"], f"stt_lang_{order[i]}")]
        if i + 1 < len(order):
            row.append(LButton(user_id, LANGUAGES[order[i + 1]]["name"], f"stt_lang_{order[i + 1]}"))
        rows.append(row)
    rows.append([LButton(user_id, T(user_id, "home"), "home")])
    return InlineKeyboardMarkup(rows)


def after_result_keyboard(user_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [LButton(user_id, T(user_id, "new_voice"), "voice_to_text")],
        [
            LButton(user_id, T(user_id, "speech_language"), "voice_to_text"),
            LButton(user_id, T(user_id, "ui_language"), "ui_language"),
        ],
        [
            LButton(user_id, T(user_id, "help_btn"), "help"),
            LButton(user_id, T(user_id, "restart"), "restart"),
        ],
    ])


# ============================================================
# AUDIO / STT
# ============================================================

async def prepare_audio(file_path: str) -> str:
    """
    Convert Telegram OGG/Opus to mono 16 kHz WAV, matching the
    original AsoLand preparation flow.
    """
    suffix = Path(file_path).suffix.lower()
    if suffix in {".wav", ".mp3", ".m4a", ".flac", ".webm"}:
        return file_path

    output = file_path + ".wav"
    try:
        process = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-y",
            "-i",
            file_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            output,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=60,
        )
        if process.returncode == 0 and os.path.exists(output) and os.path.getsize(output) > 0:
            return output
        logger.warning("ffmpeg failed: %s", stderr.decode(errors="ignore")[-1000:])
    except FileNotFoundError:
        logger.error("ffmpeg is not installed or not in PATH")
    except Exception:
        logger.exception("Audio preparation failed")
    return file_path


def mime_for(path: str) -> str:
    return {
        ".ogg": "audio/ogg",
        ".oga": "audio/ogg",
        ".opus": "audio/ogg",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".webm": "audio/webm",
        ".flac": "audio/flac",
    }.get(Path(path).suffix.lower(), "application/octet-stream")


async def groq_whisper_stt(file_path: str, language: str | None) -> str | None:
    if not GROQ_API_KEY:
        logger.error("GROQ_API_KEY is not configured")
        return None

    data = {
        "model": GROQ_STT_MODEL,
        "response_format": "json",
        "temperature": "0.0",
    }
    if language:
        data["language"] = language

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            with open(file_path, "rb") as audio:
                response = await client.post(
                    GROQ_STT_URL,
                    headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                    data=data,
                    files={
                        "file": (
                            os.path.basename(file_path),
                            audio,
                            mime_for(file_path),
                        )
                    },
                )

        if response.status_code == 200:
            text = (response.json().get("text") or "").strip()
            return text or None

        logger.error(
            "Groq STT HTTP %s: %s",
            response.status_code,
            response.text[:500],
        )
    except Exception:
        logger.exception("Groq STT request failed")

    return None


async def sorani_stt(file_path: str) -> str | None:
    """
    Preserve the original project's Sorani-specific endpoint first,
    then let the main STT flow fall back to Whisper.
    """
    if not KURDISH_STT_KEY:
        return None

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=20.0)) as client:
            with open(file_path, "rb") as audio:
                response = await client.post(
                    KURDISH_STT_URL,
                    headers={"x-api-key": KURDISH_STT_KEY},
                    data={"dialect": "sorani"},
                    files={"file": (os.path.basename(file_path), audio, mime_for(file_path))},
                )

        if response.status_code == 200:
            text = (response.json().get("text") or "").strip()
            if text:
                return text

        logger.warning(
            "Sorani STT failed (%s); falling back to Whisper",
            response.status_code,
        )
    except Exception:
        logger.exception("Sorani STT request failed; falling back to Whisper")

    return None


async def speech_to_text(file_path: str, language: str = "auto") -> str | None:
    """
    Main transcription pipeline.

    Original logic preserved:
    1. Prepare audio with ffmpeg.
    2. For Sorani, try the Kurdish endpoint first.
    3. Fall back to Whisper.
    4. If converted audio fails, retry the original Telegram file.
    """
    prepared = await prepare_audio(file_path)

    if language == "ckb":
        text = await sorani_stt(prepared)
        if text:
            return text

    whisper_language = LANGUAGES.get(language, LANGUAGES["auto"])["whisper"]

    text = await groq_whisper_stt(prepared, whisper_language)
    if text:
        return text

    if prepared != file_path:
        return await groq_whisper_stt(file_path, whisper_language)

    return None


# ============================================================
# TEXT-TO-SPEECH
# ============================================================

def split_text_for_tts(text: str, limit: int = TTS_CHUNK_SIZE) -> list[str]:
    text = " ".join(text.split())
    if len(text) <= limit:
        return [text]
    chunks, current = [], ""
    for part in text.replace("\n", " ").split(" "):
        if not part:
            continue
        candidate = f"{current} {part}".strip()
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks


async def edge_tts_generate(text: str, language: str, output_path: str) -> None:
    voice = TTS_VOICES.get(language)
    if not voice:
        raise RuntimeError("No Edge TTS voice configured for this language")
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


async def kurdish_tts_generate(text: str, language: str, output_path: str) -> None:
    """Generate real Sorani/Kurmanji speech through KurdishTTS API."""
    if not KURDISH_TTS_KEY:
        raise RuntimeError(
            "KURDISH_TTS_KEY تنظیم نشده است. برای متن به صوت کوردی، این کلید را در Render اضافه کن."
        )
    speaker_id = KURDISH_TTS_SPEAKERS.get(language)
    if not speaker_id:
        raise RuntimeError("Kurdish TTS voice is not configured")

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            "https://www.kurdishtts.com/api/tts-proxy",
            headers={"x-api-key": KURDISH_TTS_KEY, "Content-Type": "application/json"},
            json={
                "text": text,
                "speaker_id": speaker_id,
                "model_version": "v3",
                "format": "wav",
            },
        )
        if resp.status_code != 200:
            detail = resp.text[:500]
            raise RuntimeError(f"Kurdish TTS API HTTP {resp.status_code}: {detail}")
        if not resp.content:
            raise RuntimeError("Kurdish TTS API returned empty audio")
        Path(output_path).write_bytes(resp.content)


async def generate_tts_files(text: str, language: str, temp_dir: str) -> list[str]:
    # KurdishTTS free API accepts up to 500 characters per request.
    # Keep a safety margin so punctuation/normalization never pushes a request over the limit.
    chunk_limit = 450 if language in KURDISH_TTS_SPEAKERS else TTS_CHUNK_SIZE
    chunks = split_text_for_tts(text, chunk_limit)
    outputs = []
    for index, chunk in enumerate(chunks, start=1):
        output = os.path.join(temp_dir, f"tts_{index:03d}.wav" if language in KURDISH_TTS_SPEAKERS else f"tts_{index:03d}.mp3")
        if language in KURDISH_TTS_SPEAKERS:
            await kurdish_tts_generate(chunk, language, output)
        else:
            await edge_tts_generate(chunk, language, output)
        if not os.path.exists(output) or os.path.getsize(output) == 0:
            raise RuntimeError("TTS returned an empty audio file")
        outputs.append(output)
    return outputs


async def audio_files_to_ogg_opus(input_paths: list[str], output_path: str) -> None:
    """Concatenate WAV/MP3 chunks and return one Telegram-compatible OGG/Opus file."""
    if not input_paths:
        raise RuntimeError("No TTS audio chunks were generated")
    concat_file = os.path.join(os.path.dirname(output_path), "tts_concat.txt")
    with open(concat_file, "w", encoding="utf-8") as f:
        for path in input_paths:
            safe = os.path.abspath(path).replace("'", "'\"'\"'")
            f.write(f"file '{safe}'\n")
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file,
        "-c:a", "libopus", "-b:a", "48k", "-application", "voip", output_path,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await asyncio.wait_for(process.communicate(), timeout=180)
    if process.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError(f"FFmpeg TTS conversion failed: {stderr.decode(errors='ignore')[-800:]}")


async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return
    user_id = update.effective_user.id
    record_user_activity(update.effective_user)
    if context.user_data.get("mode") != "text_to_speech":
        return

    text = update.message.text.strip()
    if not text:
        return
    if len(text) > MAX_TEXT_LENGTH:
        await update.message.reply_text(T(user_id, "tts_too_long"), reply_markup=main_keyboard(user_id, update.effective_user))
        return

    language = context.user_data.get("tts_language", "fa")
    status = await update.message.reply_text(T(user_id, "tts_processing"), parse_mode="HTML")
    temp_dir = tempfile.mkdtemp(prefix="voice2text_tts_")
    try:
        audio_files = await generate_tts_files(text, language, temp_dir)
        # Merge all generated chunks into one Telegram-compatible voice message.
        ogg_path = os.path.join(temp_dir, "voice2text_output.ogg")
        await audio_files_to_ogg_opus(audio_files, ogg_path)
        with open(ogg_path, "rb") as audio:
            await update.message.reply_voice(voice=audio)
        record_conversion(update.effective_user, "tts", language)
        await status.edit_text(T(user_id, "tts_done"), reply_markup=main_keyboard(user_id, update.effective_user))
    except Exception:
        record_conversion_error()
        logger.exception("Text2Speech handler failed")
        try:
            await status.edit_text(T(user_id, "tts_error"), reply_markup=main_keyboard(user_id, update.effective_user))
        except Exception:
            logger.exception("Could not update TTS error message")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ============================================================
# HANDLERS
# ============================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    record_user_activity(update.effective_user)
    context.user_data.setdefault("mode", None)
    context.user_data.setdefault("stt_language", "auto")
    context.user_data.setdefault("tts_language", "fa")
    await update.message.reply_text(
        T(user_id, "start"),
        parse_mode="HTML",
        reply_markup=main_keyboard(user_id, update.effective_user),
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    record_user_activity(update.effective_user)
    await update.message.reply_text(
        T(user_id, "help") + "\n\n📩 <b>ارتباط با پشتیبانی:</b> @Sir_Aso",
        parse_mode="HTML",
        reply_markup=main_keyboard(user_id, update.effective_user),
    )


async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()

    user_id = update.effective_user.id
    record_user_activity(update.effective_user)
    data = query.data or ""

    if data == "restart":
        # Restart the current session without changing the saved UI language.
        context.user_data.clear()
        context.user_data["mode"] = None
        context.user_data["stt_language"] = "auto"
        context.user_data["tts_language"] = "fa"
        await query.edit_message_text(
            T(user_id, "start"),
            parse_mode="HTML",
            reply_markup=main_keyboard(user_id, update.effective_user),
        )
        return

    if data == "home":
        context.user_data["mode"] = None
        await query.edit_message_text(
            T(user_id, "start"),
            parse_mode="HTML",
            reply_markup=main_keyboard(user_id, update.effective_user),
        )
        return

    if data == "help":
        await query.edit_message_text(
            T(user_id, "help") + "\n\n" + T(user_id, "support"),
            parse_mode="HTML",
            reply_markup=main_keyboard(user_id, update.effective_user),
        )
        return

    if data == "stats":
        if not is_admin(update.effective_user):
            await query.answer("⛔ دسترسی ندارید.", show_alert=True)
            return
        await query.edit_message_text(
            format_stats(),
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup([
                [LButton(user_id, T(user_id, "home"), "home")]
            ]),
        )
        return

    if data == "ui_language":
        await query.edit_message_text(
            T(user_id, "choose_ui"),
            parse_mode="HTML",
            reply_markup=ui_language_keyboard(user_id),
        )
        return

    if data.startswith("ui_lang_"):
        lang = data.removeprefix("ui_lang_")
        if lang not in UI_LANGUAGES:
            lang = "fa"

        user_ui_languages[str(user_id)] = lang
        save_ui_languages()
        CURRENT_UI_LANG.set(lang)

        await query.edit_message_text(
            UI[lang]["language_saved"],
            reply_markup=main_keyboard(user_id, update.effective_user),
        )
        return

    if data == "text_to_speech":
        context.user_data["mode"] = "text_to_speech"
        await query.edit_message_text(
            T(user_id, "choose_tts"),
            parse_mode="HTML",
            reply_markup=tts_language_keyboard(user_id),
        )
        return

    if data == "tts_language":
        await query.edit_message_text(
            T(user_id, "choose_tts"),
            parse_mode="HTML",
            reply_markup=tts_language_keyboard(user_id),
        )
        return

    if data.startswith("tts_lang_"):
        language = data.removeprefix("tts_lang_")

        # Accept both Edge-TTS languages and KurdishTTS languages.
        supported_tts_languages = set(TTS_VOICES) | set(KURDISH_TTS_SPEAKERS)

        if language not in supported_tts_languages:
            await query.answer(
                "❌ " + T(user_id, "tts_error"),
                show_alert=True,
            )
            return

        context.user_data["tts_language"] = language
        context.user_data["mode"] = "text_to_speech"

        await query.answer("✅ " + T(user_id, "tts_lang"))

        await query.edit_message_text(
            T(user_id, "tts_prompt"),
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup([
                [LButton(user_id, T(user_id, "cancel"), "home")]
            ]),
        )
        return

    if data == "voice_to_text":
        context.user_data["mode"] = "voice_to_text"
        await query.edit_message_text(
            T(user_id, "choose_stt"),
            parse_mode="HTML",
            reply_markup=stt_language_keyboard(user_id),
        )
        return

    if data.startswith("stt_lang_"):
        language = data.removeprefix("stt_lang_")
        if language not in LANGUAGES:
            language = "auto"

        context.user_data["stt_language"] = language
        context.user_data["mode"] = "voice_to_text"

        await query.edit_message_text(
            T(user_id, "selected", name=LANGUAGES[language]["name"]),
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup([
                [LButton(user_id, T(user_id, "cancel"), "home")],
            ]),
        )
        return


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    record_user_activity(update.effective_user)

    if context.user_data.get("mode") != "voice_to_text":
        await update.message.reply_text(
            T(user_id, "voice_only"),
            reply_markup=main_keyboard(user_id, update.effective_user),
        )
        return

    voice = update.message.voice
    if not voice:
        await update.message.reply_text(T(user_id, "voice_only"))
        return

    if voice.file_size and voice.file_size > MAX_VOICE_SIZE:
        await update.message.reply_text(
            T(user_id, "too_large"),
            reply_markup=main_keyboard(user_id, update.effective_user),
        )
        return

    language = context.user_data.get("stt_language", "auto")

    status = await update.message.reply_text(
        T(user_id, "processing"),
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup([
            [LButton(user_id, T(user_id, "cancel"), "home")],
        ]),
    )

    temp_dir = tempfile.mkdtemp(prefix="voice2text_")
    voice_path = os.path.join(temp_dir, "voice.ogg")

    try:
        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id,
            action=ChatAction.TYPING,
        )

        telegram_file = await context.bot.get_file(voice.file_id)
        await telegram_file.download_to_drive(voice_path)

        text = await speech_to_text(voice_path, language)

        if not text:
            await status.edit_text(
                T(user_id, "failed"),
                reply_markup=after_result_keyboard(user_id),
            )
            return

        record_conversion(update.effective_user, "stt", language)

        # Telegram HTML code blocks have a finite practical message size.
        # Keep the full transcript when possible, split safely if necessary.
        result = T(user_id, "result", text=html.escape(text))

        if len(result) <= 3900:
            await status.edit_text(
                result,
                parse_mode="HTML",
                reply_markup=after_result_keyboard(user_id),
            )
        else:
            await status.edit_text(
                T(user_id, "result", text=html.escape(text[:3600])),
                parse_mode="HTML",
            )
            # Continue the transcript in separate messages.
            remainder = text[3600:]
            while remainder:
                chunk = remainder[:3800]
                remainder = remainder[3800:]
                await update.message.reply_text(
                    f"<code>{html.escape(chunk)}</code>",
                    parse_mode="HTML",
                )
            await update.message.reply_text(
                T(user_id, "new_voice"),
                reply_markup=after_result_keyboard(user_id),
            )

    except Exception:
        record_conversion_error()
        logger.exception("Voice2Text handler failed")
        try:
            await status.edit_text(
                T(user_id, "error"),
                reply_markup=after_result_keyboard(user_id),
            )
        except Exception:
            logger.exception("Could not update error message")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


async def post_init(application: Application) -> None:
    load_ui_languages()
    load_stats()
    logger.info("Voice2Text initialized")


def validate_config() -> None:
    missing = []
    if not BOT_TOKEN:
        missing.append("BOT_TOKEN")
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )


async def _render_root(request):
    return web.json_response({
        "ok": True,
        "service": "Voice2Text",
        "status": "running",
    })


async def _render_health(request):
    return web.json_response({
        "ok": True,
        "service": "Voice2Text",
        "status": "healthy",
    })


def _start_render_http_server() -> None:
    """Start a tiny HTTP server so Render Web Service can detect a port."""
    port = int(os.getenv("PORT", "10000"))
    app = web.Application()
    app.router.add_get("/", _render_root)
    app.router.add_get("/health", _render_health)
    logger.info("Render HTTP server listening on 0.0.0.0:%s", port)
    web.run_app(
        app,
        host="0.0.0.0",
        port=port,
        handle_signals=False,
        print=None,
    )


def main() -> None:
    validate_config()

    # Render Free Web Service requires an open HTTP port. The Telegram
    # bot itself still uses polling; this tiny server is only for Render
    # port detection, health checks, and cron-job.org keep-alive requests.
    threading.Thread(
        target=_start_render_http_server,
        name="render-http-server",
        daemon=True,
    ).start()

    application = (
        Application.builder()
        .token(BOT_TOKEN)
        .connect_timeout(30.0)
        .read_timeout(30.0)
        .write_timeout(30.0)
        .pool_timeout(30.0)
        .get_updates_connect_timeout(30.0)
        .get_updates_read_timeout(50.0)
        .get_updates_pool_timeout(30.0)
        .connection_pool_size(8)
        .post_init(post_init)
        .build()
    )

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CallbackQueryHandler(button_handler))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
    application.add_handler(MessageHandler(filters.VOICE, handle_voice))

    logger.info("Voice2Text Bot started")
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
