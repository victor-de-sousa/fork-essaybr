# FastAPI to Django REST Framework Migration Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the FastAPI HTTP backend with Django REST Framework while preserving all existing `/api` contracts and leaving training behavior unchanged.

**Architecture:** Django/DRF becomes the sole ASGI application served by Uvicorn on the existing local port. DRF views adapt HTTP requests and responses while reusing Pydantic schemas, SQLAlchemy/SQLite persistence, existing service classes, and ML modules. Framework dependencies move to an API-specific requirements file so the ML requirements do not install Django/DRF.

**Tech Stack:** Python, Django, Django REST Framework, Uvicorn/ASGI, existing Pydantic v2, SQLAlchemy/SQLite, pytest and DRF `APIClient`.

**Spec:** `docs/superpowers/specs/2026-12-04-fastapi-to-drf-design.md`

## Global Constraints

- Preserve all 17 existing API paths, methods, response shapes, and intentional status codes.
- Do not create a parallel API or change the frontend `/api` prefix or Vite backend port.
- Keep existing SQLAlchemy tables and SQLite file; do not move persistence to Django ORM.
- Keep the existing Pydantic contracts and business services authoritative; do not duplicate their validation rules.
- Preserve current lack of authentication, host/origin restrictions, upload limits, file validation, local-only Ollama behavior, and single-worker write/inference lock.
- Do not change `backend/app/ml/`, training commands, artifacts, data, checkpoints, or model hyperparameters.
- `backend/requirements-ml.txt` must not install Django/DRF or require the API server.
- Unhandled API failures must log traceback plus method/path without request body or essay content; clients still receive the generic JSON 500.
- Automated tests must use temporary storage/database and doubles for OCR, model inference, embedding, and Ollama; no Ollama calls.

## Review Focus

- Multipart upload must preserve repeated `files`, form fields, ordering, atomic cleanup, size/type/pixel checks, and 201 response.
- Malformed JSON, missing fields, Pydantic errors, unknown path/IDs, and domain exceptions must preserve status and `{error: ...}` shape, especially existing 409/422/503 distinctions.
- Correct/transcribe state transitions must preserve audit attempts, confirmed transcription requirements, special-rule behavior, and no partial correction on failure.
- Host/origin guards, upload-length limit, and no-auth behavior must not accidentally become permissive or require CSRF/session login.
- ML command imports and `requirements-ml.txt` must continue to work when Django/DRF are absent.

---

### Task 1: Lock down existing API behavior and create DRF runtime configuration

**Files:**
- Modify: `backend/tests/test_api.py`
- Create: `backend/app/settings.py`
- Create: `backend/app/asgi.py`
- Create: `backend/app/api/runtime.py`
- Create: `backend/app/api/exceptions.py`
- Create: `backend/app/api/middleware.py`
- Create: `backend/requirements-api.txt`
- Modify: `backend/requirements.txt`
- Modify: `backend/requirements-ml.txt` only if required to make its dependency separation explicit

**Interfaces:**
- `get_runtime() -> ApiRuntime` lazily returns `Settings`, SQLAlchemy engine/session factory, OCR service, process write lock, optional test corrector, and a lazy `Predictor`.
- DRF exception handler receives `(exc, context)` and preserves current validation/HTTP/error JSON contracts.
- Middleware enforces allowed hosts, rejected write origins, content-length upload cap, and generic JSON response/logging for unexpected failures.

- [x] **Step 1: Add failing DRF API contract tests** for health, unknown routes, validation error shape, unhandled exception logging/privacy, allowed host/origin, and temporary runtime injection. Use `rest_framework.test.APIClient` and `caplog`.
- [x] **Step 2: Run those tests** and verify they fail first because Django/DRF configuration and runtime do not exist.
- [x] **Step 3: Add isolated API requirements and Django settings/ASGI runtime.** Keep FastAPI out of the ML installation path; configure `DEBUG=False`, JSON renderer, no authentication, allowed hosts matching current app, CORS methods/headers/origins, and no request-body logging.
- [x] **Step 4: Implement the error handler and middleware** with the exact current error envelope and generic 500 response, logging unhandled exceptions without essay content.
- [x] **Step 5: Re-run the focused tests** and confirm middleware/error behavior passes.

### Task 2: Port essay lifecycle and image endpoints

**Files:**
- Create: `backend/app/api/essays.py`
- Create or modify: `backend/app/urls.py`
- Modify: `backend/tests/test_api.py`

**Interfaces:**
- Views use `get_runtime()` and existing `app.database.store` entities/services.
- A shared `find_essay(session, essay_id)` preserves UUID validation and not-found behavior.
- A shared `essay_view(essay)` preserves JSON fields, URL shapes, ISO timestamps, and current correction embedding.

- [x] **Step 1: Add failing tests** for upload, list/detail, image download, transcribe, update transcription, delete, not-found essay, invalid image, oversized request, and upload atomicity using temp paths and OCR doubles.
- [x] **Step 2: Run the tests** and confirm the new DRF routes fail before implementation.
- [x] **Step 3: Port routes** `GET /api/health`, `POST /api/essays/upload`, `GET /api/essays`, `GET /api/essays/{essay_id}`, `GET /api/essays/{essay_id}/images/{image_id}`, `POST /api/essays/{essay_id}/transcribe`, `PATCH /api/essays/{essay_id}/transcription`, and `DELETE /api/essays/{essay_id}`. Reuse `validate_image`, OCR service, SQLAlchemy entities, transaction/cleanup behavior, and lock.
- [x] **Step 4: Re-run essay API tests** and verify exact status codes, payload shape, stored files and state transitions.

### Task 3: Port correction, rubric, model status, reference, and report endpoints

**Files:**
- Create: `backend/app/api/correction.py`
- Create: `backend/app/api/rubric.py`
- Create: `backend/app/api/status.py`
- Create: `backend/app/api/reports.py`
- Modify: `backend/app/urls.py`
- Modify: `backend/tests/test_api.py`

**Interfaces:**
- JSON bodies are validated by the existing `TranscriptionUpdate`, `HumanReferenceInput`, and `RubricApproval` Pydantic models.
- `fail_operation(session, essay, exc)` preserves failed state/audit attempt and current 422-vs-503 mapping.
- `get_runtime().predictor` loads the same configured model lazily; `CorrectionService`, `RubricService`, and `score_metrics` remain authoritative.

- [x] **Step 1: Add failing tests** for correction preconditions/persistence, status without a local model or network probe, rubric upload/read/approval delegation, a validation reference, and report aggregation.
- [x] **Step 2: Run focused tests** and confirm the new route behavior and error mapping.
- [x] **Step 3: Port routes** `POST /api/essays/{essay_id}/correct`, `GET /api/essays/{essay_id}/correction`, `GET /api/essays/{essay_id}/audit`, `GET /api/model/status`, `POST /api/rubric/upload`, `GET /api/rubric`, `PUT /api/rubric/approve`, `POST /api/essays/{essay_id}/reference`, and `GET /api/validation/report`.
- [x] **Step 4: Re-run route tests** with no real model load, external network, or Ollama process; verify business-service calls and persisted data.

### Task 4: Remove FastAPI and finalize the single DRF backend

**Files:**
- Delete or replace: `backend/app/main.py`
- Modify: `backend/app/asgi.py`, `backend/app/urls.py`
- Modify: `backend/requirements.txt`, `backend/requirements-api.txt`, `backend/requirements-ml.txt`
- Modify: `docs/PROJECT_STATUS.md`, `docs/ml.md` only where backend launch/dependency instructions need correction
- Modify: `backend/tests/test_api.py`

- [x] **Step 1: Update launch/dependency docs** to use `PYTHONPATH=backend .venv/bin/python -P -m uvicorn app.asgi:application --host 127.0.0.1 --port 8000` and explain API vs ML requirements.
- [x] **Step 2: Remove FastAPI-specific application code and dependencies** after all endpoint tests target DRF; leave domain, schemas, persistence, and ML modules in place.
- [x] **Step 3: Run the complete backend test suite** and attempt the frontend API/domain tests.
- [x] **Step 4: Verify install/import separation** by checking the API dependency list includes Django/DRF/Uvicorn and the ML dependency list does not; import and exercise representative ML CLI parsing without launching training.
- [x] **Step 5: Verify no model/data changes** through Git status and `git diff --check`; no checkpoint, dataset, or training artifact paths appear in the changes.

---

## Plan self-review

- Coverage: all 17 routes, request validation, persistence, services, middleware, dependencies, ASGI startup, training isolation, and error logging have tasks.
- Main unknown: no production deployment files exist in the repository; the supported local launch target is Uvicorn ASGI on port 8000.
- Compatibility risk is concentrated in validation/error status mapping, Django multipart parsing, exception logging, and SQLAlchemy runtime initialization; each is pinned to tests above.

## Execution results

- Backend test suite: 106 passed.
- Django system check: no issues.
- ML dependency separation verified; `app.ml.train --help` imported and ran without starting a training job.
- Frontend tests were not run because `npm` is unavailable in this environment; frontend source and proxy configuration were not changed.
- Checkpoint, dataset, and training artifact paths were not touched.
