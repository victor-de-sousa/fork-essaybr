from django.urls import path

from app.api import views
from app.api.exceptions import not_found

handler404 = not_found

urlpatterns = [
    path('api/health', views.health, name='health'),
    path('api/essays/upload', views.upload, name='essay-upload'),
    path('api/essays', views.history, name='essay-history'),
    path('api/essays/<str:essay_id>/images/<str:image_id>', views.image, name='essay-image'),
    path('api/essays/<str:essay_id>/transcribe', views.transcribe, name='essay-transcribe'),
    path('api/essays/<str:essay_id>/transcription', views.update_transcription, name='essay-transcription'),
    path('api/essays/<str:essay_id>/correct', views.correct, name='essay-correct'),
    path('api/essays/<str:essay_id>/correction', views.get_correction, name='essay-correction'),
    path('api/essays/<str:essay_id>/audit', views.audit, name='essay-audit'),
    path('api/essays/<str:essay_id>/reference', views.human_reference, name='essay-reference'),
    path('api/essays/<str:essay_id>', views.get_essay, name='essay-detail'),
    path('api/model/status', views.model_status, name='model-status'),
    path('api/rubric/upload', views.upload_rubric, name='rubric-upload'),
    path('api/rubric', views.get_rubric, name='rubric'),
    path('api/rubric/approve', views.approve_rubric, name='rubric-approve'),
    path('api/validation/report', views.validation_report, name='validation-report'),
]
