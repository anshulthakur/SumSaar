from datetime import date

from rest_framework.exceptions import ValidationError
from rest_framework.pagination import PageNumberPagination


class StandardResultsPagination(PageNumberPagination):
    """Shared pagination across list endpoints."""

    page_size = 20
    page_size_query_param = 'page_size'
    max_page_size = 100


def apply_date_and_sort(
    queryset,
    request,
    date_field: str,
    allowed_sorts: dict,
    default_sort: str,
):
    """Apply date_from/date_to filters and validated sort ordering to a queryset."""
    date_from = (request.query_params.get('date_from') or '').strip()
    date_to = (request.query_params.get('date_to') or '').strip()
    if date_from:
        try:
            date.fromisoformat(date_from)
        except ValueError as exc:
            raise ValidationError({'date_from': 'Invalid ISO date (YYYY-MM-DD).'}) from exc
        queryset = queryset.filter(**{f'{date_field}__date__gte': date_from})
    if date_to:
        try:
            date.fromisoformat(date_to)
        except ValueError as exc:
            raise ValidationError({'date_to': 'Invalid ISO date (YYYY-MM-DD).'}) from exc
        queryset = queryset.filter(**{f'{date_field}__date__lte': date_to})

    sort_key = (request.query_params.get('sort') or '').strip()
    order_by = allowed_sorts.get(sort_key, default_sort)
    return queryset.order_by(order_by)
