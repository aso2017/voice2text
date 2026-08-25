Voice2Text Render Free - Port Fixed

Replace the GitHub Voice2Text_bot.py with the included file.
Ensure requirements.txt includes aiohttp.
Use Web Service (Free), Docker.
The bot still uses Telegram polling. A tiny aiohttp server listens on 0.0.0.0:$PORT for Render port detection and exposes / and /health.
Cron keep-alive URL: https://YOUR-SERVICE.onrender.com/health

Required environment variables:
BOT_TOKEN
GROQ_API_KEY
KURDISH_STT_KEY (if Kurdish STT is used)
KURDISH_TTS_KEY (if Kurdish TTS is used)
ADMIN_USERNAMES (optional; defaults to Sir_Aso)
ADMIN_USER_IDS (optional)
