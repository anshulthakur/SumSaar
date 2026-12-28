from urllib.parse import urlparse

from django.conf import settings
from django.middleware.csrf import CsrfViewMiddleware
from rest_framework.authentication import SessionAuthentication
from rest_framework.exceptions import PermissionDenied


class DevLanCsrfMiddleware(CsrfViewMiddleware):
    """Allow same-host LAN dev origins (e.g. :5173 -> :8010) when CORS_ALLOW_ALL_ORIGINS is True."""

    def _origin_verified(self, request):
        if getattr(settings, 'CORS_ALLOW_ALL_ORIGINS', False):
            origin = request.META.get('HTTP_ORIGIN')
            if origin:
                parsed = urlparse(origin)
                req_host = (request.get_host() or '').split(':')[0]
                if parsed.scheme in ('http', 'https') and parsed.hostname in {
                    req_host,
                    'localhost',
                    '127.0.0.1',
                }:
                    return True
        return super()._origin_verified(request)


class LanSessionAuthentication(SessionAuthentication):
    """Use DevLanCsrfMiddleware for DRF's CSRF enforcement on LAN dev origins."""

    def enforce_csrf(self, request):
        def dummy_get_response(req):
            return None

        check = DevLanCsrfMiddleware(dummy_get_response)
        check.process_request(request)
        reason = check.process_view(request, None, (), {})
        if reason:
            raise PermissionDenied(f'CSRF Failed: {reason}')
