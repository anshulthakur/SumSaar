from django.urls import path
from . import views

app_name = 'chitrapat'

urlpatterns = [
    path('api/health/', views.HealthCheckView.as_view(), name='health'),
    path('api/articles/', views.SynthesizedArticleListView.as_view(), name='article_list'),
    path('api/articles/<int:pk>/', views.SynthesizedArticleDetailView.as_view(), name='article_detail'),
    path('api/raw-articles/', views.RawArticleListView.as_view(), name='raw_article_list'),
    path('api/raw-articles/<int:pk>/', views.RawArticleDetailView.as_view(), name='raw_article_detail'),
    path('api/fetch-articles/', views.FetchArticlesView.as_view(), name='fetch_articles'),
    path('api/pipeline/', views.PipelineOverviewView.as_view(), name='pipeline_overview'),
]
