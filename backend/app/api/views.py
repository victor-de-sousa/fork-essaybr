import shutil
import uuid
from contextlib import nullcontext

from django.http import FileResponse, HttpResponse
from rest_framework.decorators import api_view, parser_classes
from rest_framework.exceptions import APIException
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from sqlalchemy import select

from app.api.runtime import get_runtime
from app.database.store import (AssessmentAttempt, CompetencyScore, Correction, Essay, EssayImage,
                                HumanReference, Issue, Transcription)
from app.schemas.essays import HumanReferenceInput, TranscriptionUpdate
from app.services.image_service import validate_image


class ApiError(APIException):
    def __init__(self, status, message, code=None):
        self.status_code = status
        self.default_code = code or f'http_{status}'
        super().__init__(message, code=self.default_code)


@api_view(['GET'])
def health(request):
    return Response({'status': 'ok', 'local_only': True})


def find(db, essay_id):
    try:
        uuid.UUID(essay_id)
    except (ValueError, TypeError, AttributeError):
        raise ApiError(404, 'Redação não encontrada.')
    essay = db.get(Essay, essay_id)
    if essay is None:
        raise ApiError(404, 'Redação não encontrada.')
    return essay


def essay_view(essay):
    current = next((item for item in essay.corrections if item.id == essay.current_correction_id), None)
    return {'id': essay.id, 'theme': essay.theme, 'motivating_text': essay.motivating_text, 'status': essay.status,
            'created_at': essay.created_at.isoformat(), 'transcription': essay.transcription, 'confirmed': essay.confirmed,
            'ocr_warnings': essay.ocr_warnings, 'error': essay.error,
            'images': [{'id': image.id, 'position': image.position, 'url': f'/api/essays/{essay.id}/images/{image.id}'} for image in essay.images],
            'correction': current.payload if current else None}


@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def upload(request):
    runtime = get_runtime(); settings = runtime.settings
    files = request.FILES.getlist('files')
    theme = request.data.get('theme', '')
    motivating_text = request.data.get('motivating_text', '')
    if not isinstance(theme, str) or not isinstance(motivating_text, str):
        raise ApiError(422, 'Tema ou textos motivadores inválidos.')
    if not 1 <= len(files) <= settings.max_pages:
        raise ApiError(422, f'Envie entre 1 e {settings.max_pages} páginas.')
    if len(theme) > 2000 or len(motivating_text) > 20000:
        raise ApiError(422, 'Tema ou textos motivadores excedem o limite.')
    validated = []
    try:
        for file in files:
            raw = file.read(settings.max_image_mb * 1024 * 1024 + 1)
            validated.append(validate_image(raw, file.name or '', file.content_type or '', settings))
    except ValueError as exc:
        raise ApiError(422, str(exc)) from exc
    finally:
        for file in files: file.close()
    essay_id = str(uuid.uuid4()); folder = settings.images_dir / essay_id
    with runtime.write_lock, runtime.sessions() as db:
        try:
            folder.mkdir()
            essay = Essay(id=essay_id, theme=theme, motivating_text=motivating_text)
            for position, (data, suffix) in enumerate(validated, 1):
                name = f'page_{position:02d}{suffix}'; (folder / name).write_bytes(data)
                essay.images.append(EssayImage(id=str(uuid.uuid4()), position=position, relative_path=f'{essay_id}/{name}'))
            db.add(essay); db.commit()
            return Response(essay_view(essay), status=201)
        except Exception:
            db.rollback(); shutil.rmtree(folder, ignore_errors=True); raise


@api_view(['GET'])
def history(request):
    runtime = get_runtime()
    with runtime.sessions() as db:
        return Response([essay_view(essay) for essay in db.scalars(select(Essay).order_by(Essay.created_at.desc())).all()])


@api_view(['GET', 'DELETE'])
def get_essay(request, essay_id):
    runtime = get_runtime()
    with (runtime.write_lock if request.method == 'DELETE' else nullcontext()), runtime.sessions() as db:
        essay = find(db, essay_id)
        if request.method == 'DELETE':
            folder = runtime.settings.images_dir / essay.id
            if folder.exists(): shutil.rmtree(folder)
            db.delete(essay); db.commit()
            return HttpResponse(status=204)
        return Response(essay_view(essay))


@api_view(['GET'])
def image(request, essay_id, image_id):
    runtime = get_runtime()
    with runtime.sessions() as db:
        essay = find(db, essay_id); item = next((image for image in essay.images if image.id == image_id), None)
        if item is None: raise ApiError(404, 'Página não encontrada.')
        path = (runtime.settings.images_dir / item.relative_path).resolve()
        if not path.is_relative_to(runtime.settings.images_dir.resolve()) or not path.is_file(): raise ApiError(404, 'Imagem não encontrada.')
        response = FileResponse(path.open('rb'), content_type='image/png'); response['Cache-Control'] = 'no-store'
        return response


@api_view(['POST'])
def transcribe(request, essay_id):
    runtime = get_runtime()
    with runtime.write_lock, runtime.sessions() as db:
        essay = find(db, essay_id)
        try: result = runtime.ocr.transcribe([runtime.settings.images_dir / item.relative_path for item in essay.images])
        except (ValueError, RuntimeError, OSError) as exc: _fail_operation(db, essay, exc)
        essay.transcription = result['text']; essay.confirmed = False; essay.ocr_warnings = result['warnings']
        essay.status = 'transcribed'; essay.error = None; essay.current_correction_id = None
        essay.transcriptions.append(Transcription(text=result['text'], confirmed=False, source='ocr'))
        essay.attempts.append(AssessmentAttempt(status='ocr', payload=result)); db.commit()
        return Response(essay_view(essay))


@api_view(['PATCH'])
def update_transcription(request, essay_id):
    runtime = get_runtime()
    body = TranscriptionUpdate.model_validate(request.data)
    with runtime.write_lock, runtime.sessions() as db:
        essay = find(db, essay_id)
        essay.transcription = body.text; essay.confirmed = body.confirmed
        if body.theme is not None: essay.theme = body.theme
        if body.motivating_text is not None: essay.motivating_text = body.motivating_text
        essay.current_correction_id = None; essay.error = None; essay.status = 'confirmed' if body.confirmed else 'transcribed'
        essay.transcriptions.append(Transcription(text=body.text, confirmed=body.confirmed, source='human_review'))
        db.commit(); return Response(essay_view(essay))


def _fail_operation(db, essay, exc):
    essay.status = 'failed'; essay.error = str(exc); essay.current_correction_id = None
    essay.attempts.append(AssessmentAttempt(status='failed', payload={'error': str(exc), 'audit': getattr(exc, 'audit', None), 'transcription': essay.transcription}))
    db.commit()
    raise ApiError(422 if isinstance(exc, ValueError) else 503, str(exc))


def _rubric_service(runtime):
    from app.services.rubric_service import RubricService
    return RubricService(runtime.settings)


def _correction_service(runtime):
    if runtime.corrector is not None: return runtime.corrector
    from app.services.correction_service import CorrectionService
    return CorrectionService(runtime.settings)


@api_view(['POST'])
def correct(request, essay_id):
    runtime = get_runtime()
    with runtime.write_lock, runtime.sessions() as db:
        essay = find(db, essay_id)
        if not essay.confirmed or not essay.transcription.strip(): raise ApiError(409, 'Confira e confirme a transcrição antes da correção.')
        if not essay.theme.strip(): raise ApiError(422, 'Informe o tema para avaliar a competência 2.')
        if '[ilegível]' in essay.transcription.lower(): raise ApiError(422, 'Resolva os trechos ilegíveis antes da avaliação definitiva.')
        try:
            prediction = runtime.predictor.predict(essay.transcription)
            result = _correction_service(runtime).correct(essay.transcription, essay.theme, essay.motivating_text, prediction)
            scores = result['scores']; HumanReferenceInput(scores=scores)
            if result['total_score'] != sum(scores.values()): raise ValueError('Total de notas inconsistente.')
        except (ValueError, RuntimeError, OSError) as exc: _fail_operation(db, essay, exc)
        correction_id = str(uuid.uuid4())
        payload = {**result, 'id': correction_id, 'essay_id': essay.id, 'theme': essay.theme, 'transcription': essay.transcription, 'status': 'completed', 'model_info': prediction['model_info']}
        record = Correction(id=correction_id, payload=payload, model_metadata=prediction['model_info'])
        record.scores = [CompetencyScore(competency=key, score=value) for key, value in scores.items()]
        for competency in result.get('competencies', []):
            for issue in competency.get('issues', []): record.issues.append(Issue(competency=str(competency['id']), payload=issue))
        essay.corrections.append(record); essay.current_correction_id = correction_id; essay.status = 'completed'; essay.error = None
        db.commit(); return Response(payload)


@api_view(['GET'])
def get_correction(request, essay_id):
    runtime = get_runtime()
    with runtime.sessions() as db:
        result = essay_view(find(db, essay_id))['correction']
        if result is None: raise ApiError(404, 'Esta redação ainda não tem uma correção vigente.')
        return Response(result)


@api_view(['GET'])
def audit(request, essay_id):
    runtime = get_runtime()
    with runtime.sessions() as db:
        essay = find(db, essay_id)
        return Response({'corrections': [item.payload for item in essay.corrections],
                         'attempts': [{'status': item.status, 'created_at': item.created_at.isoformat(), 'payload': item.payload} for item in essay.attempts],
                         'transcriptions': [{'text': item.text, 'confirmed': item.confirmed, 'source': item.source, 'created_at': item.created_at.isoformat()} for item in essay.transcriptions]})


@api_view(['GET'])
def model_status(request):
    import httpx
    runtime = get_runtime()
    try: scoring = runtime.predictor.status()
    except (ValueError, RuntimeError, OSError) as exc: scoring = {'trained': False, 'available': False, 'message': str(exc)}
    try: rubric = _rubric_service(runtime).status()
    except (ValueError, RuntimeError, OSError) as exc: rubric = {'available': False, 'message': str(exc)}
    url = httpx.URL(runtime.settings.ollama_url)
    ollama = {'available': False, 'model': runtime.settings.ollama_model}
    if url.scheme == 'http' and url.host in ('127.0.0.1', 'localhost', '::1'):
        try:
            response = httpx.get(runtime.settings.ollama_url.rstrip('/') + '/api/tags', timeout=2, trust_env=False, follow_redirects=False)
            response.raise_for_status(); names = [item['name'] for item in response.json().get('models', [])]
            ollama['available'] = runtime.settings.ollama_model in names
        except (httpx.HTTPError, ValueError, KeyError): pass
    return Response({'scoring': scoring, 'ocr': runtime.ocr.status(), 'ollama': ollama, 'rubric': rubric})


@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def upload_rubric(request):
    runtime = get_runtime(); file = request.FILES.get('file')
    if file is None: raise ApiError(422, 'Envie a cartilha normativa.')
    try:
        raw = file.read(30 * 1024 * 1024 + 1)
        if len(raw) > 30 * 1024 * 1024: raise ValueError('A cartilha pode ter até 30 MB.')
        with runtime.write_lock: result = _rubric_service(runtime).ingest(raw, file.name or '')
        return Response(result)
    except ValueError as exc: raise ApiError(422, str(exc)) from exc
    except RuntimeError as exc: raise ApiError(503, str(exc)) from exc
    finally: file.close()


@api_view(['GET'])
def get_rubric(request):
    runtime = get_runtime()
    try: return Response(_rubric_service(runtime).get_rubric())
    except (ValueError, RuntimeError) as exc: return Response({**_rubric_service(runtime).status(), 'message': str(exc)})


@api_view(['PUT'])
def approve_rubric(request):
    runtime = get_runtime()
    try:
        with runtime.write_lock: return Response(_rubric_service(runtime).approve(request.data))
    except ValueError as exc: raise ApiError(422, str(exc)) from exc
    except RuntimeError as exc: raise ApiError(503, str(exc)) from exc


@api_view(['POST'])
def human_reference(request, essay_id):
    runtime = get_runtime()
    body = HumanReferenceInput.model_validate(request.data)
    if body.partition == 'train' and not body.consent_training: raise ApiError(422, 'Uso para treinamento exige consentimento explícito.')
    with runtime.write_lock, runtime.sessions() as db:
        essay = find(db, essay_id)
        if not essay.current_correction_id: raise ApiError(409, 'Conclua uma correção antes de inserir a referência humana.')
        previous = {item.partition for item in essay.references}
        if previous and body.partition not in previous: raise ApiError(409, 'Uma mesma redação não pode ser reutilizada entre treino, validação e teste.')
        item = HumanReference(correction_id=essay.current_correction_id, **body.model_dump()); essay.references.append(item); db.commit()
        ai = essay_view(essay)['correction']['scores']
        return Response({'id': item.id, 'scores': item.scores, 'ai_scores': ai, 'differences': {key: ai[key] - item.scores[key] for key in ai},
                         'total_difference': sum(ai.values()) - sum(item.scores.values()), 'consent_training': item.consent_training, 'partition': item.partition}, status=201)


@api_view(['GET'])
def validation_report(request):
    from app.ml.metrics import score_metrics
    keys = ['c1', 'c2', 'c3', 'c4', 'c5']; rows = []; runtime = get_runtime()
    with runtime.sessions() as db:
        latest = {}
        for reference in db.scalars(select(HumanReference).order_by(HumanReference.created_at)).all(): latest[reference.correction_id] = reference
        for reference in latest.values():
            correction = db.get(Correction, reference.correction_id)
            if correction:
                ai = correction.payload['scores']
                rows.append({'essay_id': reference.essay_id, 'reference_id': reference.id, 'human_scores': reference.scores, 'ai_scores': ai,
                             'differences': {key: ai[key] - reference.scores[key] for key in keys}, 'total_difference': sum(ai.values()) - sum(reference.scores.values()),
                             'partition': reference.partition, 'model_version': correction.model_metadata.get('version'), 'rubric_version': correction.payload.get('rubric_info', {}).get('version')})
    groups = {}
    for row in rows:
        key = f"{row['model_version']}|{row['rubric_version']}|{row['partition']}"; groups.setdefault(key, []).append(row)
    return Response({'count': len(rows), 'comparisons': rows,
                     'groups': {key: {'count': len(group), 'metrics': score_metrics([[row['human_scores'][competency] for competency in keys] for row in group], [[row['ai_scores'][competency] for competency in keys] for row in group])} for key, group in groups.items()},
                     'message': 'Referências são apenas avaliação; nenhum treinamento automático é realizado.'})
