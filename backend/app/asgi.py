import os

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'app.settings')

from django.core.asgi import get_asgi_application

_django_application = get_asgi_application()


async def application(scope, receive, send):
    if scope['type'] != 'lifespan':
        await _django_application(scope, receive, send)
        return
    while True:
        event = await receive()
        if event['type'] == 'lifespan.startup':
            await send({'type': 'lifespan.startup.complete'})
        elif event['type'] == 'lifespan.shutdown':
            from app.api.runtime import reset_runtime
            reset_runtime()
            await send({'type': 'lifespan.shutdown.complete'})
            return
