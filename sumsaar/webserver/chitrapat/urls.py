from django.urls import path
from . import views

app_name = 'chitrapat'

urlpatterns = [
    path('api/health/', views.HealthCheckView.as_view(), name='health'),
    path('api/search/', views.HybridSearchView.as_view(), name='hybrid_search'),
    path('api/articles/', views.SynthesizedArticleListView.as_view(), name='article_list'),
    path('api/articles/<int:pk>/', views.SynthesizedArticleDetailView.as_view(), name='article_detail'),
    path('api/raw-articles/', views.RawArticleListView.as_view(), name='raw_article_list'),
    path('api/raw-articles/<int:pk>/', views.RawArticleDetailView.as_view(), name='raw_article_detail'),
    path('api/fetch-articles/', views.FetchArticlesView.as_view(), name='fetch_articles'),
    path('api/pipeline/', views.PipelineOverviewView.as_view(), name='pipeline_overview'),
    path('api/sources/', views.DataSourceListCreateView.as_view(), name='source_list'),
    path('api/sources/<int:pk>/', views.DataSourceDetailView.as_view(), name='source_detail'),
    path('api/sources/<int:pk>/fetch/', views.DataSourceFetchView.as_view(), name='source_fetch'),
    path('api/sources/<int:pk>/events/', views.DataSourceEventsView.as_view(), name='source_events'),
    path('api/sources/<int:pk>/articles/', views.DataSourceArticlesView.as_view(), name='source_articles'),
    path('api/events/', views.PipelineEventListView.as_view(), name='event_list'),
    path('api/clusters/<int:pk>/items/', views.ClusterItemsView.as_view(), name='cluster_items'),
    path('api/clusters/<int:pk>/<str:action>/', views.ClusterActionView.as_view(), name='cluster_action'),
    path('api/analytics/keywords/', views.KeywordAnalyticsView.as_view(), name='keyword_analytics'),
    path('api/config/', views.RuntimeConfigView.as_view(), name='runtime_config'),
]
