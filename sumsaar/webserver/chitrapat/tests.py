import tempfile
from unittest.mock import MagicMock, patch

from django.test import TestCase
from rest_framework import status
from rest_framework.test import APIClient

from chitrapat.models import (
    ArticleVector,
    ClusterEntity,
    DataSource,
    PipelineEvent,
    RawArticle,
    RuntimeConfig,
    StoryCluster,
    SynthesizedArticle,
)
from sumsaar.ingestion.images import extract_lead_image
from sumsaar.ingestion.storage import LocalCompressedStorage
from sumsaar.llm import LLM, LLMArticle
from sumsaar.rss import parse_date_utc


class ModelAndStorageTests(TestCase):
    def test_raw_article_hot_and_cold_archive_get_content(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalCompressedStorage(base_dir=tmpdir)
            uri = storage.save_json('raw_articles/1', {'content': 'Archived body text'})

            hot = RawArticle.objects.create(
                url='https://example.com/hot',
                source_type='rss',
                source_data={'title': 'Hot', 'content': 'Hot body text'},
            )
            cold = RawArticle.objects.create(
                url='https://example.com/cold',
                source_type='reddit',
                source_data={'title': 'Cold'},
                is_archived=True,
                archive_uri=uri,
            )

            self.assertEqual(hot.get_content(), 'Hot body text')
            with patch('chitrapat.models.ingestion.get_storage_backend', return_value=storage):
                self.assertEqual(cold.get_content(), 'Archived body text')

    def test_datasource_and_runtime_config(self):
        ds = DataSource.objects.create(
            name='EnergyWire',
            url='https://energywire.example.com/rss',
            source_type='rss',
            rate_limit_rpm=20,
        )
        cfg = RuntimeConfig.objects.create(key='RAW_ARTICLE_RETENTION_DAYS', value=14)
        self.assertEqual(str(ds), 'EnergyWire (rss)')
        self.assertEqual(cfg.value, 14)


class IngestionHelperTests(TestCase):
    def test_parse_date_utc_handles_missing_and_timezones(self):
        self.assertIsNone(parse_date_utc(None))
        self.assertIsNone(parse_date_utc(''))
        dt = parse_date_utc('Wed, 23 Dec 2026 10:00:00 +0530')
        self.assertIsNotNone(dt)
        self.assertEqual(dt.hour, 4)
        self.assertEqual(dt.minute, 30)

    def test_extract_lead_image_filters_junk_and_flags_representational(self):
        junk_html = '<meta property="og:image" content="https://example.com/favicon.png">'
        res_junk = extract_lead_image(html=junk_html)
        self.assertEqual(res_junk['lead_image'], '')

        repr_html = (
            '<meta property="og:image" content="https://example.com/substation.jpg">'
            '<meta property="og:image:alt" content="Representational file photo of power grid">'
        )
        res_repr = extract_lead_image(html=repr_html)
        self.assertEqual(res_repr['lead_image'], 'https://example.com/substation.jpg')
        self.assertTrue(res_repr['is_representational'])


class LLMClientTests(TestCase):
    def test_llm_generate_raises_instead_of_swallowing_errors(self):
        client = LLM(base_url='http://localhost:11434/v1', model='qwen3.5:4b')
        client.client = MagicMock()
        client.client.chat.completions.create.side_effect = RuntimeError('LLM timeout')

        with self.assertRaises(RuntimeError):
            client.generate('test prompt', schema_model=LLMArticle)


class APIEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.cluster = StoryCluster.objects.create(
            title='Grid Battery Rollout',
            status='developing',
            horizon='breaking',
        )
        ClusterEntity.objects.create(
            cluster=self.cluster,
            entity='national grid',
            entity_type='ORG',
        )
        self.article = SynthesizedArticle.objects.create(
            cluster=self.cluster,
            headline='National Grid Expands Storage to 4.2 GW',
            content='Utilities finalized 4.2 GW of LFP battery storage.',
            sources=['https://example.com/1'],
            facts_timeline=[{'entity': 'Capacity', 'value': '4.2 GW'}],
        )
        self.raw = RawArticle.objects.create(
            url='https://example.com/1',
            source_type='rss',
            source_data={'title': 'Source 1', 'content': 'Full article body'},
        )
        ArticleVector.objects.create(
            article=self.article,
            embedding=[0.0] * 384,
        )
        PipelineEvent.objects.create(
            feed_id=1,
            source_type='rss',
            stage='fetch',
            outcome='ok',
            duration_ms=120,
        )

    def test_articles_and_raw_endpoints(self):
        res_list = self.client.get('/api/articles/?sort=newest')
        self.assertEqual(res_list.status_code, status.HTTP_200_OK)
        self.assertEqual(res_list.data['count'], 1)
        self.assertEqual(res_list.data['results'][0]['headline'], self.article.headline)

        res_detail = self.client.get(f'/api/articles/{self.article.id}/')
        self.assertEqual(res_detail.status_code, status.HTTP_200_OK)
        self.assertEqual(res_detail.data['cluster_id'], self.cluster.id)

        res_raw = self.client.get(f'/api/raw-articles/{self.raw.id}/')
        self.assertEqual(res_raw.status_code, status.HTTP_200_OK)
        self.assertEqual(res_raw.data['content'], 'Full article body')

    def test_pipeline_overview_and_fetch_trigger(self):
        res_pipe = self.client.get('/api/pipeline/')
        self.assertEqual(res_pipe.status_code, status.HTTP_200_OK)
        self.assertEqual(res_pipe.data['raw_articles'], 1)
        self.assertEqual(res_pipe.data['synthesized_articles'], 1)

        with patch('chitrapat.views.operations.fetch_articles_task.delay') as mock_delay:
            res_fetch = self.client.post('/api/fetch-articles/')
            self.assertEqual(res_fetch.status_code, status.HTTP_202_ACCEPTED)
            mock_delay.assert_called_once()

    def test_hybrid_search_endpoint(self):
        with patch(
            'chitrapat.views.search.hybrid_search',
            return_value=[{'article': self.article, 'rrf_score': 0.032787}],
        ):
            res = self.client.get('/api/search/?q=battery')
            self.assertEqual(res.status_code, status.HTTP_200_OK)
            self.assertEqual(res.data['count'], 1)
            self.assertEqual(res.data['results'][0]['rrf_score'], 0.032787)

    def test_ops_sources_clusters_analytics_and_config_endpoints(self):
        # Create and update DataSource
        res_create = self.client.post(
            '/api/sources/',
            {
                'name': 'r/LocalLLaMA',
                'url': 'https://reddit.com/r/LocalLLaMA/.rss',
                'source_type': 'reddit',
                'rate_limit_rpm': 58,
            },
            format='json',
        )
        self.assertEqual(res_create.status_code, status.HTTP_201_CREATED)
        src_id = res_create.data['id']

        res_patch = self.client.patch(
            f'/api/sources/{src_id}/', {'is_active': False}, format='json'
        )
        self.assertEqual(res_patch.status_code, status.HTTP_200_OK)
        self.assertFalse(res_patch.data['is_active'])

        res_delete = self.client.delete(f'/api/sources/{src_id}/')
        self.assertEqual(res_delete.status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(DataSource.objects.filter(pk=src_id).exists())

        # Cluster status & manual add/remove item
        res_settle = self.client.post(f'/api/clusters/{self.cluster.id}/settled/')
        self.assertEqual(res_settle.status_code, status.HTTP_200_OK)
        self.assertEqual(res_settle.data['status'], 'settled')

        extra_raw = RawArticle.objects.create(
            url='https://example.com/2',
            source_type='twitter',
            source_data={'title': 'Extra', 'content': 'More details'},
        )
        res_add = self.client.post(
            f'/api/clusters/{self.cluster.id}/items/',
            {'raw_article_id': extra_raw.id, 'operation': 'add'},
            format='json',
        )
        self.assertEqual(res_add.status_code, status.HTTP_200_OK)
        self.assertIn(extra_raw.url, res_add.data['sources'])

        # Keyword analytics & RuntimeConfig
        res_kw = self.client.get('/api/analytics/keywords/?timeframe=7d')
        self.assertEqual(res_kw.status_code, status.HTTP_200_OK)
        self.assertEqual(res_kw.data['timeframe'], '7d')

        res_cfg = self.client.post(
            '/api/config/',
            {'configs': [{'key': 'RAW_ARTICLE_RETENTION_DAYS', 'value': 10}]},
            format='json',
        )
        self.assertEqual(res_cfg.status_code, status.HTTP_200_OK)
        self.assertEqual(
            RuntimeConfig.objects.get(key='RAW_ARTICLE_RETENTION_DAYS').value, 10
        )
