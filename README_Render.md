# Voice2Text — GitHub + Render

ربات مستقل Telegram برای تبدیل **ویس به متن** و **متن به صوت**.

## امکانات

- 🎤 Voice → Text
- 🔊 Text → Speech
- فارسی، کوردی سۆرانی، انگلیسی، عربی، فرانسوی، روسی، کوردی کرمانجی، ترکی
- 🌐 تشخیص خودکار زبان برای STT
- رابط کاربری چندزبانه
- 🔄 ری‌استارت
- ℹ️ راهنما و پشتیبانی: **@Sir_Aso**
- Docker / Render Free Web Service + Telegram Webhook ready

## موتورهای صوتی

برای STT از Groq Whisper استفاده می‌شود و برای سۆرانی ابتدا endpoint اختصاصی Kurdish STT امتحان می‌شود و سپس fallback انجام می‌شود.

برای TTS از Microsoft Edge TTS برای فارسی، انگلیسی، عربی، فرانسوی، روسی و ترکی استفاده می‌شود. برای سۆرانی و کرمانجی، fallback کد `ku` از Google TTS استفاده می‌شود.

> نکته: کیفیت TTS کوردی به موتور و پشتیبانی فعلی سرویس Google بستگی دارد؛ این دو زبان را به‌صورت مستقل در رابط کاربری نگه داشته‌ایم.

## Environment Variables در Render

```text
BOT_TOKEN=توکن BotFather
GROQ_API_KEY=کلید Groq
KURDISH_STT_KEY=کلید سرویس Kurdish STT (اختیاری)
KURDISH_TTS_KEY=کلید سرویس Kurdish TTS برای متن به صوت کوردی (لازم برای Sorani/Kurmanji)
KURDISH_SORANI_VOICE=sorani_85 (اختیاری)
KURDISH_KURMANJI_VOICE=kurmanji_6 (اختیاری)
```

## Render

نوع سرویس: **Web Service — Free**

Runtime: **Docker**

این نسخه از **Telegram Webhook** استفاده می‌کند، بنابراین نیازی به Background Worker ندارد. Render Free از Web Service پشتیبانی می‌کند و سرویس روی `PORT` گوش می‌دهد.

Render مقدار `RENDER_EXTERNAL_URL` را خودکار در اختیار برنامه می‌گذارد و برنامه Webhook تلگرام را روی:

`/telegram/webhook`

ثبت می‌کند.

`WEBHOOK_SECRET` نیز توسط Render ساخته می‌شود.

## ساختار GitHub

```text
Voice2Text/
├── Voice2Text_bot.py
├── requirements.txt
├── Dockerfile
├── render.yaml
├── README_Render.md
└── .gitignore
```

## اجرا محلی

```bash
pip install -r requirements.txt
python Voice2Text_bot.py
```


## Kurdish TTS
برای **کوردی سۆرانی و کرمانجی** از API اختصاصی KurdishTTS استفاده می‌شود. یک `KURDISH_TTS_KEY` جداگانه در Render قرار بده. کلید STT و TTS جدا هستند.

پیش‌فرض صداها: `sorani_85` برای سۆرانی و `kurmanji_6` برای کرمانجی. در صورت نیاز می‌توانی با `KURDISH_SORANI_VOICE` و `KURDISH_KURMANJI_VOICE` عوضشان کنی.
