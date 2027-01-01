from typing import Literal

from django.contrib.auth import authenticate, login, logout
from django.db import transaction
from django.middleware.csrf import get_token
from django.shortcuts import get_object_or_404
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rest_framework import permissions, status
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from chitrapat.geo import normalize_country_code
from chitrapat.models import (
    ArticleVector,
    InaccuracyFlag,
    SynthesizedArticle,
    UserInteraction,
    UserProfile,
)


class UIPreferencesSchema(BaseModel):
    """Strict schema for UserProfile.ui_preferences (UI/display knobs only)."""

    model_config = ConfigDict(extra='forbid')

    page_size: Literal[4, 8, 12, 24, 40] = 8
    timeline_page_size: Literal[5, 10, 20, 50] = 10
    default_sort: Literal['last_modified', 'newest', 'oldest', 'sources'] = 'last_modified'
    theme: Literal['light', 'dark'] = 'light'
    topic_rank_mode: Literal['hot', 'top', 'latest'] = 'hot'
    dismissed_muted_topics: list[str] = Field(default_factory=list)


def _infer_disliked_topics(profile: UserProfile, ui: dict) -> list[dict]:
    """Infer specific disliked topics from user downvotes, filtering broad/liked/dismissed tags."""
    interactions = list(
        UserInteraction.objects.filter(
            user=profile.user,
            interaction_type__in=['downvote', 'like', 'bookmark', 'follow'],
        )
        .select_related('article')
        .values_list('interaction_type', 'article__topics')
    )
    if not interactions:
        return []

    down_counts: dict[str, int] = {}
    pos_counts: dict[str, int] = {}
    for itype, topics in interactions:
        for raw_t in topics or []:
            t = str(raw_t).strip()
            if not t:
                continue
            if itype == 'downvote':
                down_counts[t] = down_counts.get(t, 0) + 1
            else:
                pos_counts[t] = pos_counts.get(t, 0) + 1

    if not down_counts:
        return []

    ignore = {
        *(str(t).strip().lower() for t in (profile.followed_topics or [])),
        *(str(t).strip().lower() for t in (profile.excluded_topics or [])),
        *(str(t).strip().lower() for t in (ui.get('dismissed_muted_topics') or [])),
    }

    corpus_counts: dict[str, int] = {}
    for topics in (
        SynthesizedArticle.objects.exclude(cluster__status__in=['merged', 'rejected'])
        .order_by('-updated_at')
        .values_list('topics', flat=True)[:500]
    ):
        for raw_t in topics or []:
            t = str(raw_t).strip()
            if t:
                corpus_counts[t] = corpus_counts.get(t, 0) + 1

    suggestions = []
    for topic, d_cnt in down_counts.items():
        if topic.lower() in ignore:
            continue
        p_cnt = pos_counts.get(topic, 0)
        if p_cnt > 0:
            continue
        c_cnt = corpus_counts.get(topic, d_cnt)
        # Require repeated downvotes (>= 2) or a niche topic (corpus_count <= 10)
        if d_cnt < 2 and c_cnt > 10:
            continue
        specificity = round(d_cnt / (c_cnt + 2.0), 3)
        suggestions.append({'topic': topic, 'downvotes': d_cnt, 'score': specificity})

    suggestions.sort(key=lambda r: (-r['score'], -r['downvotes'], r['topic']))
    return suggestions[:8]


def _serialize_preferences(profile: UserProfile) -> dict:
    try:
        ui = UIPreferencesSchema.model_validate(profile.ui_preferences or {}).model_dump()
    except ValidationError:
        ui = UIPreferencesSchema().model_dump()
    return {
        'followed_topics': profile.followed_topics,
        'excluded_topics': profile.excluded_topics,
        'suggested_muted_topics': _infer_disliked_topics(profile, ui),
        'home_country': profile.home_country or '',
        'ui_preferences': ui,
        'page_size': ui['page_size'],
    }


class AuthLoginView(APIView):
    """Authenticate a user and start a session."""

    throttle_classes = [ScopedRateThrottle]
    throttle_scope = 'login'

    def post(self, request):
        username = request.data.get('username', '')
        password = request.data.get('password', '')
        user = authenticate(request, username=username, password=password)
        if user is None:
            return Response(
                {'detail': 'Invalid credentials.'}, status=status.HTTP_401_UNAUTHORIZED
            )
        login(request, user)
        return Response(
            {
                'username': user.username,
                'is_staff': user.is_staff,
                'csrf_token': get_token(request),
            }
        )


class AuthLogoutView(APIView):
    """End the current user session."""

    def post(self, request):
        logout(request)
        return Response({'status': 'ok'})


class AuthMeView(APIView):
    """Return current authenticated user info."""

    def get(self, request):
        token = get_token(request)
        if not request.user.is_authenticated:
            return Response(
                {'authenticated': False, 'username': None, 'is_staff': False, 'csrf_token': token}
            )
        return Response(
            {
                'authenticated': True,
                'username': request.user.username,
                'is_staff': request.user.is_staff,
                'csrf_token': token,
            }
        )


class UserPreferencesView(APIView):
    """Get or update followed/excluded topics for the authenticated user."""

    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        profile, _ = UserProfile.objects.get_or_create(user=request.user)
        return Response(_serialize_preferences(profile))

    def put(self, request):
        with transaction.atomic():
            profile, _ = UserProfile.objects.select_for_update().get_or_create(user=request.user)
            update_fields = []
            if 'followed_topics' in request.data:
                if not isinstance(request.data['followed_topics'], list):
                    return Response(
                        {'detail': 'followed_topics must be a list.'},
                        status=status.HTTP_400_BAD_REQUEST,
                    )
                profile.followed_topics = [str(t).strip() for t in request.data['followed_topics'] if str(t).strip()]
                update_fields.append('followed_topics')
            if 'excluded_topics' in request.data:
                if not isinstance(request.data['excluded_topics'], list):
                    return Response(
                        {'detail': 'excluded_topics must be a list.'},
                        status=status.HTTP_400_BAD_REQUEST,
                    )
                profile.excluded_topics = [str(t).strip() for t in request.data['excluded_topics'] if str(t).strip()]
                update_fields.append('excluded_topics')
            if 'home_country' in request.data:
                raw_hc = str(request.data.get('home_country') or '').strip()
                if not raw_hc:
                    profile.home_country = ''
                else:
                    norm_hc = normalize_country_code(raw_hc)
                    if not norm_hc:
                        return Response(
                            {'detail': 'Invalid home_country ISO-3166 code or country name.'},
                            status=status.HTTP_400_BAD_REQUEST,
                        )
                    profile.home_country = norm_hc
                update_fields.append('home_country')

            incoming_ui = dict(profile.ui_preferences or {})
            has_ui_update = False
            if 'ui_preferences' in request.data:
                if not isinstance(request.data['ui_preferences'], dict):
                    return Response(
                        {'detail': 'ui_preferences must be a JSON object.'},
                        status=status.HTTP_400_BAD_REQUEST,
                    )
                incoming_ui.update(request.data['ui_preferences'])
                has_ui_update = True
            if 'page_size' in request.data:
                incoming_ui['page_size'] = request.data['page_size']
                has_ui_update = True

            if has_ui_update:
                try:
                    validated = UIPreferencesSchema.model_validate(incoming_ui)
                except ValidationError as exc:
                    return Response(
                        {'detail': 'Invalid ui_preferences.', 'errors': exc.errors()},
                        status=status.HTTP_400_BAD_REQUEST,
                    )
                profile.ui_preferences = validated.model_dump()
                update_fields.append('ui_preferences')

            if update_fields:
                profile.save(update_fields=update_fields)
            return Response(_serialize_preferences(profile))


def _update_interest_vector(user, article: SynthesizedArticle, weight: float) -> None:
    """Gently shift UserProfile.interest_vector via bounded EMA to avoid echo chambers."""
    vec_obj = ArticleVector.objects.filter(article=article).first()
    if vec_obj is None or vec_obj.embedding is None:
        return
    art_vec = np.array(vec_obj.embedding, dtype=np.float32)
    alpha = min(0.20, abs(float(weight)))
    sign = 1.0 if weight >= 0 else -1.0
    profile, _ = UserProfile.objects.get_or_create(user=user)
    if profile.interest_vector is None:
        if weight <= 0:
            # Never seed a standalone negated unit vector (anisotropic embeddings
            # would put it ~1.60 cosine distance from all news articles).
            return
        updated = alpha * art_vec
    else:
        cur = np.array(profile.interest_vector, dtype=np.float32)
        updated = ((1.0 - alpha) * cur) + (alpha * sign * art_vec)
    norm = float(np.linalg.norm(updated))
    if norm > 1e-6:
        updated = updated / norm
    profile.interest_vector = updated.tolist()
    profile.save(update_fields=['interest_vector'])


class ArticleInteractionView(APIView):
    """Record or toggle a user interaction (like, downvote, bookmark, follow, click) on an article."""

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request, pk):
        article = get_object_or_404(SynthesizedArticle, pk=pk)
        itype = request.data.get('interaction_type', 'like')
        if itype not in ('like', 'downvote', 'bookmark', 'follow', 'click'):
            return Response(
                {'detail': 'Invalid interaction_type.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if itype in ('like', 'downvote', 'bookmark', 'follow'):
            existing = UserInteraction.objects.filter(
                user=request.user, article=article, interaction_type=itype
            )
            if existing.exists():
                existing.delete()
                return Response({'active': False, 'interaction_type': itype})
        if itype == 'like':
            UserInteraction.objects.filter(
                user=request.user, article=article, interaction_type='downvote'
            ).delete()
            _update_interest_vector(request.user, article, +0.10)
        elif itype == 'downvote':
            UserInteraction.objects.filter(
                user=request.user, article=article, interaction_type='like'
            ).delete()
            _update_interest_vector(request.user, article, -0.15)
        UserInteraction.objects.create(
            user=request.user, article=article, interaction_type=itype
        )
        return Response({'active': True, 'interaction_type': itype})


class ArticleFlagView(APIView):
    """Allow readers or admins to flag an inaccurate summary section or timeline item."""

    permission_classes = [permissions.AllowAny]

    def post(self, request, pk):
        article = get_object_or_404(SynthesizedArticle, pk=pk)
        target_type = str(request.data.get('target_type') or '').strip()
        if target_type not in ('summary', 'timeline'):
            return Response(
                {'detail': 'target_type must be "summary" or "timeline".'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            target_index = max(0, int(request.data.get('target_index', 0)))
        except (TypeError, ValueError):
            target_index = 0
        target_excerpt = str(request.data.get('target_excerpt') or '').strip()[:400]
        reason = str(request.data.get('reason') or '').strip()[:300]
        user = request.user if getattr(request.user, 'is_authenticated', False) else None
        flag = InaccuracyFlag.objects.create(
            article=article,
            user=user,
            target_type=target_type,
            target_index=target_index,
            target_excerpt=target_excerpt,
            reason=reason,
        )
        return Response(
            {
                'id': flag.id,
                'article_id': article.id,
                'target_type': flag.target_type,
                'target_index': flag.target_index,
                'status': flag.status,
            },
            status=status.HTTP_201_CREATED,
        )
