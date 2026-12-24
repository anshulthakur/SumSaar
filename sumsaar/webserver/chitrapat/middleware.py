from django.conf import settings
from django.middleware.csrf import CsrfViewMiddleware
from rest_framework.authentication import SessionAuthentication
from rest_framework.exceptions import PermissionDenied


class DevLanCsrfMiddleware(CsrfViewMiddleware):
    """Allow LAN dev origins for CSRF Origin check when CORS_ALLOW_ALL_ORIGINS is True."""

    def _origin_verified(self, request):
        if getattr(settings, 'CORS_ALLOW_ALL_ORIGINS', False):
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
