import os
import asyncio

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'app.settings')

import django
django.setup()

import pytest
from django.test import override_settings
from django.urls import path
from rest_framework.decorators import api_view
from rest_framework.test import APIClient

from app.api.runtime import configure_runtime, reset_runtime
from app.core.config import Settings


@api_view(['GET'])
def exploding_view(request):
    raise RuntimeError('private essay content')


urlpatterns = [path('api/test-failure', exploding_view)]


@pytest.fixture
def client(tmp_path):
    configure_runtime(Settings(root_dir=tmp_path))
    yield APIClient()
    reset_runtime()


def test_health_contract(client):
    response = client.get('/api/health')
    assert response.status_code == 200
    assert response.json() == {'status': 'ok', 'local_only': True}


def test_unknown_route_returns_json_error(client):
    response = client.get('/api/not-a-route')
    assert response.status_code == 404
    assert response.json()['error']['code'] == 'http_404'


def test_method_and_content_type_errors_keep_http_contract(client):
    method = client.put('/api/health')
    assert method.status_code == 405
    assert method.json()['error'] == {'code': 'http_405', 'message': 'Method Not Allowed'}
    content_type = client.post('/api/essays/upload', {'value': 'invalid'}, format='json')
    assert content_type.status_code == 422
    assert content_type.json()['error']['code'] == 'invalid_request'


def test_rejects_disallowed_write_origin(client):
    response = client.post('/api/essays/upload', HTTP_ORIGIN='https://example.invalid')
    assert response.status_code == 403
    assert response.json()['error']['code'] == 'origin_denied'


def test_unexpected_error_is_generic_and_logged(client, caplog):
    with override_settings(ROOT_URLCONF=__name__):
        response = client.get('/api/test-failure')
    assert response.status_code == 500
    assert 'private essay content' not in response.content.decode()
    assert 'private essay content' not in caplog.text
    assert 'method=GET path=/api/test-failure' in caplog.text
    assert 'RuntimeError' in caplog.text


def test_asgi_lifespan_disposes_database_runtime(tmp_path):
    from app.asgi import application

    runtime = configure_runtime(Settings(root_dir=tmp_path))
    events = asyncio.Queue()
    events.put_nowait({'type': 'lifespan.startup'})
    events.put_nowait({'type': 'lifespan.shutdown'})
    sent = []

    async def receive():
        return await events.get()

    async def send(message):
        sent.append(message)

    asyncio.run(application({'type': 'lifespan'}, receive, send))
    assert [item['type'] for item in sent] == ['lifespan.startup.complete', 'lifespan.shutdown.complete']
    assert runtime.engine.pool.checkedout() == 0
    reset_runtime()
