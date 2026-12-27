"""Minimal stateless research demo; no account, database or personal inputs."""
import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEBUG = os.environ.get("DJANGO_DEBUG") == "1"
# No sessions or signed persistent state. Production may optionally supply a key.
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY") or secrets.token_urlsafe(48)
# Vercel injects these exact deployment domains without a URL scheme.
# No wildcard origin, and no cross-origin requests from untrusted sites.
VERCEL_HOSTS = [
    value for name in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL")
    if (value := os.environ.get(name))
]
ALLOWED_HOSTS = ["localhost", "127.0.0.1", *VERCEL_HOSTS]
ALLOWED_HOSTS += [
    host.strip() for host in os.environ.get("DJANGO_ALLOWED_HOSTS", "").split(",") if host.strip()
]
CSRF_TRUSTED_ORIGINS = sorted({f"https://{host}" for host in VERCEL_HOSTS})
INSTALLED_APPS = ["django.contrib.staticfiles"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
ROOT_URLCONF = "research_site.urls"
WSGI_APPLICATION = "research_site.wsgi.application"
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [BASE_DIR / "templates"],
    "APP_DIRS": False,
    "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
}]
DATABASES = {}
LANGUAGE_CODE = "en"
TIME_ZONE = "UTC"
STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_DIRS = [BASE_DIR / "static"]
X_FRAME_OPTIONS = "DENY"
SECURE_CONTENT_TYPE_NOSNIFF = True
# Keep same-origin referrers for HTTPS CSRF verification, suppress external referrers.
# https://docs.djangoproject.com/en/5.2/ref/middleware/#referrer-policy
SECURE_REFERRER_POLICY = "same-origin"
CSRF_COOKIE_SECURE = bool(os.environ.get("VERCEL")) or not DEBUG
# Vercel's trusted reverse proxy forwards the original visitor protocol.
# https://vercel.com/docs/headers/request-headers#x-forwarded-proto
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https") if os.environ.get("VERCEL") else None
DATA_UPLOAD_MAX_MEMORY_SIZE = 2048
