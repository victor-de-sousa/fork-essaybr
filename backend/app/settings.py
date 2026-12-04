import os

from app.core.config import Settings

_settings = Settings.from_env()
SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', 'local-only-caderno-enem')
DEBUG = False
ALLOWED_HOSTS = ['localhost', '127.0.0.1', '[::1]', 'testserver']
ROOT_URLCONF = 'app.urls'
ASGI_APPLICATION = 'app.asgi.application'
INSTALLED_APPS = ['django.contrib.contenttypes', 'rest_framework', 'corsheaders']
MIDDLEWARE = ['django.middleware.security.SecurityMiddleware', 'corsheaders.middleware.CorsMiddleware', 'app.api.middleware.LocalRequestGuard']
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
USE_TZ = True
TIME_ZONE = 'UTC'
APP_SETTINGS = _settings
CORS_ALLOWED_ORIGINS = list(_settings.cors_origins)
CORS_ALLOW_METHODS = ['GET', 'POST', 'PATCH', 'PUT', 'DELETE', 'OPTIONS']
CORS_ALLOW_HEADERS = ['content-type']
CORS_URLS_REGEX = r'^/api/.*$'
REST_FRAMEWORK = {
    'DEFAULT_RENDERER_CLASSES': ['rest_framework.renderers.JSONRenderer'],
    'DEFAULT_PARSER_CLASSES': ['rest_framework.parsers.JSONParser', 'rest_framework.parsers.FormParser', 'rest_framework.parsers.MultiPartParser'],
    'DEFAULT_AUTHENTICATION_CLASSES': [],
    'DEFAULT_PERMISSION_CLASSES': ['rest_framework.permissions.AllowAny'],
    'EXCEPTION_HANDLER': 'app.api.exceptions.api_exception_handler',
    'UNAUTHENTICATED_USER': None,
}
