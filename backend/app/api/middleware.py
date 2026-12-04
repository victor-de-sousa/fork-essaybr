import logging
import traceback

from django.http import JsonResponse
from django.core.exceptions import DisallowedHost

from app.api.exceptions import error_payload
from app.api.runtime import get_runtime

logger = logging.getLogger('app.api')


class LocalRequestGuard:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        try:
            request.get_host()
        except DisallowedHost:
            return JsonResponse(error_payload('http_400', 'Host não permitido.'), status=400)
        settings = get_runtime().settings
        origin = request.headers.get('Origin')
        if request.method not in ('GET', 'HEAD', 'OPTIONS') and origin and origin not in settings.cors_origins:
            return JsonResponse(error_payload('origin_denied', 'Origem não permitida.'), status=403)
        length = request.headers.get('Content-Length')
        maximum = (settings.max_pages * settings.max_image_mb + 2) * 1024 * 1024
        if length:
            try:
                too_large = int(length) > maximum
            except ValueError:
                too_large = True
            if too_large:
                return JsonResponse(error_payload('upload_too_large', 'Envio excede o limite de tamanho.'), status=413)
        return self.get_response(request)

    def process_exception(self, request, exception):
        frames = traceback.extract_tb(exception.__traceback__)
        stack = ''.join(f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}\n' for frame in frames)
        logger.error('Unhandled API exception method=%s path=%s exception_type=%s traceback=%s',
                     request.method, request.path, type(exception).__name__, stack)
        return JsonResponse(error_payload('internal_error', 'Falha interna. Verifique a instalação e tente novamente.'), status=500)
