from django.contrib.auth import authenticate, login, logout
from django.middleware.csrf import get_token
from django.shortcuts import get_object_or_404
from rest_framework import permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView

from chitrapat.models import SynthesizedArticle, UserInteraction, UserProfile


class AuthLoginView(APIView):
    """Authenticate a user and start a session."""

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
        return Response(
            {
                'followed_topics': profile.followed_topics,
                'excluded_topics': profile.excluded_topics,
            }
        )

    def put(self, request):
        profile, _ = UserProfile.objects.get_or_create(user=request.user)
        if 'followed_topics' in request.data:
            profile.followed_topics = list(request.data['followed_topics'])
        if 'excluded_topics' in request.data:
            profile.excluded_topics = list(request.data['excluded_topics'])
        profile.save(update_fields=['followed_topics', 'excluded_topics'])
        return Response(
            {
                'followed_topics': profile.followed_topics,
                'excluded_topics': profile.excluded_topics,
            }
        )


class ArticleInteractionView(APIView):
    """Record or toggle a user interaction (like, bookmark, click) on an article."""

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request, pk):
        article = get_object_or_404(SynthesizedArticle, pk=pk)
        itype = request.data.get('interaction_type', 'like')
        if itype in ('like', 'bookmark'):
            existing = UserInteraction.objects.filter(
                user=request.user, article=article, interaction_type=itype
            )
            if existing.exists():
                existing.delete()
                return Response({'active': False, 'interaction_type': itype})
        UserInteraction.objects.create(
            user=request.user, article=article, interaction_type=itype
        )
        return Response({'active': True, 'interaction_type': itype})
