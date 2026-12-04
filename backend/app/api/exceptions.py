import logging

from django.http import JsonResponse
from rest_framework.exceptions import MethodNotAllowed, ParseError, UnsupportedMediaType
from rest_framework.views import exception_handler

logger = logging.getLogger('app.api')


def error_payload(code, message, **extra):
    return {'error': {'code': code, 'message': message, **extra}}


def api_exception_handler(exc, context):
    from pydantic import ValidationError
    from rest_framework.response import Response
    if isinstance(exc, ValidationError):
        fields = [{'field': '.'.join(map(str, item['loc'])), 'message': item['msg']} for item in exc.errors()]
        return Response(error_payload('invalid_request', 'Dados inválidos: confira os campos e as notas informadas.', fields=fields), status=422)
    if isinstance(exc, ParseError):
        return Response(error_payload('invalid_request', 'Dados inválidos: confira os campos e as notas informadas.', fields=[{'field': 'body', 'message': 'Formato inválido.'}]), status=422)
    if isinstance(exc, UnsupportedMediaType):
        return Response(error_payload('invalid_request', 'Dados inválidos: confira os campos e as notas informadas.', fields=[{'field': 'body', 'message': 'Tipo de conteúdo inválido.'}]), status=422)
    response = exception_handler(exc, context)
    if response is None:
        return None
    status = response.status_code
    detail = response.data.get('detail', 'Falha na solicitação.') if isinstance(response.data, dict) else 'Falha na solicitação.'
    message = 'Method Not Allowed' if isinstance(exc, MethodNotAllowed) else str(detail)
    response.data = error_payload(f'http_{status}', message)
    return response


def not_found(request, exception=None):
    return JsonResponse(error_payload('http_404', 'Not Found'), status=404)
