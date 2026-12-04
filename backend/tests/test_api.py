import io
import os

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'app.settings')

import django
django.setup()

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from PIL import Image
from rest_framework.test import APIClient

from app.api.runtime import configure_runtime, reset_runtime
from app.core.config import Settings


def photo(color='white', fmt='PNG'):
    stream = io.BytesIO()
    Image.new('RGB', (100, 150), color).save(stream, fmt)
    return stream.getvalue()


@pytest.fixture
def client(tmp_path):
    settings = Settings(root_dir=tmp_path, ollama_url='http://example.invalid:11434')
    runtime = configure_runtime(settings)
    api = APIClient()
    api.settings = settings
    api.runtime = runtime
    yield api
    reset_runtime()


def upload(client):
    response = client.post('/api/essays/upload', {
        'files': [SimpleUploadedFile('../../a.png', photo(), content_type='image/png'),
                  SimpleUploadedFile('b.png', photo('gray'), content_type='image/png')],
        'theme': 'Educação',
    }, format='multipart')
    assert response.status_code == 201, response.content
    return response.json()


def test_upload_order_images_history_delete(client):
    essay = upload(client)
    assert [item['position'] for item in essay['images']] == [1, 2]
    assert client.get(essay['images'][0]['url']).status_code == 200
    assert len(client.get('/api/essays').json()) == 1
    folder = client.settings.images_dir / essay['id']
    assert [path.name for path in sorted(folder.iterdir())] == ['page_01.png', 'page_02.png']
    assert client.delete('/api/essays/' + essay['id']).status_code == 204
    assert not folder.exists()
    assert client.get('/api/essays/' + essay['id']).status_code == 404


def test_invalid_upload_atomic(client):
    response = client.post('/api/essays/upload', {
        'files': [SimpleUploadedFile('a.png', photo(), content_type='image/png'),
                  SimpleUploadedFile('b.png', b'bad', content_type='image/png')],
    }, format='multipart')
    assert response.status_code == 422
    assert response.json()['error']['message']
    assert client.get('/api/essays').json() == []
    assert not list(client.settings.images_dir.iterdir())


def test_requires_confirmed_transcription_and_missing_models_clear(client):
    essay = upload(client); url = '/api/essays/' + essay['id']
    assert client.post(url + '/correct').status_code == 409
    response = client.patch(url + '/transcription', {'text': 'A educação é um direito.', 'confirmed': True}, format='json')
    assert response.status_code == 200
    assert response.json()['confirmed'] is True
    response = client.post(url + '/correct')
    assert response.status_code == 503
    assert client.get(url).json()['status'] == 'failed'


def test_mock_ocr_preserves_original_and_requires_confirmation(client):
    essay = upload(client); url = '/api/essays/' + essay['id']
    class OCR:
        def transcribe(self, paths):
            assert len(paths) == 2
            return {'text': 'Os aluno estuda.\n\n[ilegível]', 'warnings': ['Trecho incerto.'], 'pages': []}
    client.runtime.ocr = OCR()
    response = client.post(url + '/transcribe')
    assert response.status_code == 200
    assert response.json()['transcription'].startswith('Os aluno estuda.')
    assert not response.json()['confirmed']
    assert client.post(url + '/correct').status_code == 409


def test_persistence_and_score_validation(client, tmp_path):
    essay = upload(client)
    reset_runtime()
    configure_runtime(client.settings)
    assert APIClient().get('/api/essays/' + essay['id']).status_code == 200
    bad = {'scores': dict(c1=42, c2=80, c3=80, c4=80, c5=80), 'notes': 'x'}
    response = APIClient().post('/api/essays/' + essay['id'] + '/reference', bad, format='json')
    assert response.status_code == 422


def test_local_status_does_not_claim_training(client):
    response = client.get('/api/model/status')
    assert response.status_code == 200, response.content
    assert not response.json()['scoring'].get('trained', False)


def test_correction_persists_through_the_api_with_injected_services(client):
    essay = upload(client); url = '/api/essays/' + essay['id']
    client.patch(url + '/transcription', {'text': 'Texto de redação.', 'confirmed': True}, format='json')

    class Predictor:
        def predict(self, text):
            assert text == 'Texto de redação.'
            return {'scores': {f'c{i}': 80 for i in range(1, 6)}, 'model_info': {'version': 'test', 'trained': True}}

    class Corrector:
        def correct(self, text, theme, motivating_text, prediction):
            return {'scores': prediction['scores'], 'total_score': 400, 'competencies': [], 'general_feedback': 'Revisar.'}

    client.runtime._predictor = Predictor()
    client.runtime.corrector = Corrector()
    response = client.post(url + '/correct')
    assert response.status_code == 200, response.content
    correction = response.json()
    assert correction['total_score'] == 400
    assert client.get(url + '/correction').json()['id'] == correction['id']
    assert len(client.get(url + '/audit').json()['corrections']) == 1
    reference = client.post(url + '/reference', {
        'scores': {f'c{i}': 80 for i in range(1, 6)}, 'partition': 'validation',
    }, format='json')
    assert reference.status_code == 201
    report = client.get('/api/validation/report')
    assert report.status_code == 200
    assert report.json()['count'] == 1


def test_pydantic_validation_error_keeps_contract_shape(client):
    response = client.patch('/api/essays/not-found/transcription', {'text': ' ', 'confirmed': True}, format='json')
    assert response.status_code == 422
    payload = response.json()['error']
    assert payload['code'] == 'invalid_request'
    assert payload['message'] == 'Dados inválidos: confira os campos e as notas informadas.'
    assert payload['fields'][0]['field'] == 'text'


def test_host_and_upload_size_guards(client):
    disallowed = APIClient(HTTP_HOST='example.invalid').get('/api/health')
    assert disallowed.status_code == 400
    assert disallowed.json()['error']['code'] == 'http_400'
    too_large = APIClient().post('/api/essays/upload', data='', content_type='application/json', HTTP_CONTENT_LENGTH=str(200 * 1024 * 1024))
    assert too_large.status_code == 413
    assert too_large.json()['error']['code'] == 'upload_too_large'


def test_rubric_http_endpoints_delegate_to_existing_service(client, monkeypatch):
    from app.api import views

    class RubricDouble:
        def ingest(self, content, filename):
            assert content == b'pdf-content'
            assert filename == 'norms.pdf'
            return {'status': 'pending_review'}

        def get_rubric(self):
            return {'rubric': {'year': 2026}}

        def status(self):
            return {'status': 'missing'}

        def approve(self, body):
            assert body == {'reviewer': 'Ana'}
            return {'status': 'approved'}

    monkeypatch.setattr(views, '_rubric_service', lambda runtime: RubricDouble())
    uploaded = client.post('/api/rubric/upload', {
        'file': SimpleUploadedFile('norms.pdf', b'pdf-content', content_type='application/pdf'),
    }, format='multipart')
    assert uploaded.status_code == 200
    assert uploaded.json() == {'status': 'pending_review'}
    assert client.get('/api/rubric').json() == {'rubric': {'year': 2026}}
    approved = client.put('/api/rubric/approve', {'reviewer': 'Ana'}, format='json')
    assert approved.status_code == 200
    assert approved.json() == {'status': 'approved'}
