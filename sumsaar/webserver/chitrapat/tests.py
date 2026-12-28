from datetime import timedelta
from io import StringIO
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.contrib.auth.models import User
from django.contrib.postgres.search import SearchVector
from django.core.management import call_command
from django.test import TestCase
from django.utils import timezone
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
from chitrapat.tasks import (
    archive_expired_raw_articles,
    compact_developing_clusters,
    resynthesize_developing_clusters,
)
from sumsaar.ingestion.images import extract_lead_image
from sumsaar.ingestion.storage import LocalCompressedStorage
from sumsaar.llm import FactExtractorOutput, FactItem, LLM, LLMArticle
from sumsaar.nlp.verifier import verify_event_match
from sumsaar.pipeline import process_incoming_article, settle_stale_developing_clusters
from sumsaar.rss import ingest_source, parse_date_utc
from sumsaar.search import hybrid_search
from sumsaar.timeline import normalize_facts_timeline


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
        res_list = self.client.get('/api/articles/?sort=last_modified')
        self.assertEqual(res_list.status_code, status.HTTP_200_OK)
        self.assertEqual(res_list.data['count'], 1)
        self.assertEqual(res_list.data['results'][0]['headline'], self.article.headline)

        # Create a second article, then touch the first article so it is last_modified
        c2 = StoryCluster.objects.create(title='Newer Cluster', status='developing')
        a2 = SynthesizedArticle.objects.create(cluster=c2, headline='Newer Added', content='Body 2')
        SynthesizedArticle.objects.filter(pk=self.article.id).update(
            updated_at=timezone.now() + timedelta(minutes=5)
        )
        res_mod = self.client.get('/api/articles/?sort=last_modified')
        self.assertEqual(res_mod.data['results'][0]['id'], self.article.id)
        res_new = self.client.get('/api/articles/?sort=newest')
        self.assertEqual(res_new.data['results'][0]['id'], a2.id)

        ClusterEntity.objects.create(cluster=c2, entity='Israel', entity_type='GPE')
        res_topic = self.client.get('/api/articles/?topic=Israel')
        self.assertEqual(res_topic.status_code, status.HTTP_200_OK)
        self.assertEqual(res_topic.data['count'], 1)
        self.assertEqual(res_topic.data['results'][0]['id'], a2.id)

        res_sources = self.client.get('/api/articles/?sort=sources')
        self.assertEqual(res_sources.status_code, status.HTTP_200_OK)
        self.assertEqual(res_sources.data['results'][0]['id'], self.article.id)

        # wire_mode filter + related_stories
        a2.sources = ['https://example.com/s1', 'https://example.com/s2']
        a2.save(update_fields=['sources'])
        self.assertEqual(self.client.get('/api/articles/?wire_mode=multi').data['results'][0]['id'], a2.id)
        self.assertEqual(self.client.get('/api/articles/?wire_mode=wires').data['results'][0]['id'], self.article.id)

        vec = [0.05] * 384
        ArticleVector.objects.update_or_create(
            article=self.article,
            defaults={'embedding': vec, 'embedding_model': 'BAAI/bge-small-en-v1.5'},
        )
        ArticleVector.objects.update_or_create(
            article=a2,
            defaults={'embedding': vec, 'embedding_model': 'BAAI/bge-small-en-v1.5'},
        )
        res_rel = self.client.get(f'/api/articles/{self.article.id}/')
        self.assertEqual(len(res_rel.data['related_stories']), 1)
        self.assertEqual(res_rel.data['related_stories'][0]['id'], a2.id)

        res_detail = self.client.get(f'/api/articles/{self.article.id}/')
        self.assertEqual(res_detail.status_code, status.HTTP_200_OK)
        self.assertEqual(res_detail.data['cluster_id'], self.cluster.id)
        self.assertEqual(res_detail.data['source_details'][0]['raw_article_id'], self.raw.id)
        self.assertEqual(res_detail.data['source_details'][0]['title'], 'Source 1')

        res_raw = self.client.get(f'/api/raw-articles/{self.raw.id}/')
        self.assertEqual(res_raw.status_code, status.HTTP_200_OK)
        self.assertEqual(res_raw.data['content'], 'Full article body')

    def test_pipeline_overview_and_fetch_trigger(self):
        with patch(
            'chitrapat.views.operations._probe_llm_hardware',
            return_value={
                'backend': 'openai_compatible',
                'status': 'unknown',
                'compute_mode': 'cpu_or_remote',
                'vram_used_gb': None,
                'ram_used_gb': None,
                'loaded_models': [],
            },
        ):
            res_pipe = self.client.get('/api/pipeline/')
        self.assertEqual(res_pipe.status_code, status.HTTP_200_OK)
        self.assertEqual(res_pipe.data['raw_articles'], 1)
        self.assertEqual(res_pipe.data['synthesized_articles'], 1)
        self.assertEqual(res_pipe.data['hardware_and_models']['embedder_device'], 'cpu')
        self.assertEqual(
            res_pipe.data['hardware_and_models']['llm']['compute_mode'], 'cpu_or_remote'
        )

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

    def test_bulk_source_actions_and_cluster_lead_image_split_merge(self):
        ds1 = DataSource.objects.create(
            name='Feed A', url='https://a.example.com/rss', source_type='rss'
        )
        res_pause = self.client.post(
            '/api/sources/bulk/', {'ids': [ds1.id], 'action': 'pause'}, format='json'
        )
        self.assertEqual(res_pause.status_code, status.HTTP_200_OK)
        ds1.refresh_from_db()
        self.assertFalse(ds1.is_active)

        res_img = self.client.post(
            f'/api/clusters/{self.cluster.id}/lead-image/',
            {'lead_image': {'url': 'https://img.example.com/1.jpg', 'is_representational': False}},
            format='json',
        )
        self.assertEqual(res_img.status_code, status.HTTP_200_OK)
        self.article.refresh_from_db()
        self.assertEqual(self.article.lead_image['url'], 'https://img.example.com/1.jpg')

        self.article.sources = ['https://example.com/1', 'https://example.com/2']
        self.article.save(update_fields=['sources'])
        res_split = self.client.post(
            f'/api/clusters/{self.cluster.id}/split/',
            {'urls': ['https://example.com/2']},
            format='json',
        )
        self.assertEqual(res_split.status_code, status.HTTP_200_OK)
        new_cid = res_split.data['new_cluster_id']

        res_merge = self.client.post(
            f'/api/clusters/{self.cluster.id}/merge/',
            {'source_cluster_id': new_cid},
            format='json',
        )
        self.assertEqual(res_merge.status_code, status.HTTP_200_OK)
        self.assertEqual(StoryCluster.objects.get(pk=new_cid).status, 'archived')

    def test_auth_preferences_and_interactions(self):
        User.objects.create_user(username='reader1', password='secret123')
        res_login = self.client.post(
            '/api/auth/login/', {'username': 'reader1', 'password': 'secret123'}, format='json'
        )
        self.assertEqual(res_login.status_code, status.HTTP_200_OK)

        res_prefs = self.client.put(
            '/api/preferences/',
            {
                'followed_topics': ['AI & Tech'],
                'excluded_topics': ['Sports'],
                'ui_preferences': {'page_size': 24, 'theme': 'dark'},
            },
            format='json',
        )
        self.assertEqual(res_prefs.status_code, status.HTTP_200_OK)
        self.assertEqual(res_prefs.data['followed_topics'], ['AI & Tech'])
        self.assertEqual(res_prefs.data['page_size'], 24)
        self.assertEqual(res_prefs.data['ui_preferences']['theme'], 'dark')

        res_bad = self.client.put(
            '/api/preferences/',
            {'ui_preferences': {'unknown_knob': True}},
            format='json',
        )
        self.assertEqual(res_bad.status_code, status.HTTP_400_BAD_REQUEST)

        res_like = self.client.post(
            f'/api/articles/{self.article.id}/interact/',
            {'interaction_type': 'like'},
            format='json',
        )
        self.assertEqual(res_like.status_code, status.HTTP_200_OK)
        self.assertTrue(res_like.data['active'])

        res_follow = self.client.post(
            f'/api/articles/{self.article.id}/interact/',
            {'interaction_type': 'follow'},
            format='json',
        )
        self.assertEqual(res_follow.status_code, status.HTTP_200_OK)
        self.assertTrue(res_follow.data['active'])

        res_list = self.client.get('/api/articles/')
        item = res_list.data['results'][0]
        self.assertEqual(item['likes_count'], 1)
        self.assertTrue(item['liked'])
        self.assertTrue(item['followed'])


class PipelineAndSearchIntegrationTests(TestCase):
    def test_hybrid_search_postgres_rrf(self):
        cluster = StoryCluster.objects.create(title='Battery Grid')
        art = SynthesizedArticle.objects.create(
            cluster=cluster,
            headline='Battery Storage Expands to 4.2 GW',
            content='Grid operators deployed 4.2 GW of LFP battery storage.',
            sources=['https://example.com/grid'],
        )
        SynthesizedArticle.objects.filter(pk=art.pk).update(
            search_vector=SearchVector('headline', 'content')
        )
        vec = [0.01] * 384
        ArticleVector.objects.create(article=art, embedding=vec)

        with patch('sumsaar.search.embed_text', return_value=vec):
            hits = hybrid_search('battery storage')
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]['article'].id, art.id)
            self.assertGreater(hits[0]['rrf_score'], 0)

    def test_verify_event_match_rejects_location_conflict(self):
        with patch(
            'sumsaar.nlp.verifier.extract_entities',
            side_effect=[[('new delhi', 'GPE')], [('mumbai', 'GPE')]],
        ):
            passed, details = verify_event_match('Flood in New Delhi', 'Flood in Mumbai')
            self.assertFalse(passed)
            self.assertEqual(details['reason'], 'location_conflict')

    def test_process_incoming_article_creates_and_merges(self):
        raw1 = RawArticle.objects.create(
            url='https://example.com/new-1',
            source_type='rss',
            source_data={'title': 'Solar Tender', 'content': 'State clears 2 GW solar tender.'},
        )
        vec = [0.02] * 384
        with (
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.extract_entities', return_value=[('2 gw', 'QUANTITY')]),
            patch(
                'sumsaar.pipeline.Summarizer.generate',
                return_value=LLMArticle(
                    title='State Clears 2 GW Solar Tender',
                    content='Officials approved a 2 GW solar tender.',
                    keywords=['Energy', 'Policy'],
                    facts_timeline=[FactItem(entity='Capacity', value='2 GW')],
                ),
            ),
        ):
            process_incoming_article(raw1.id)

        self.assertEqual(StoryCluster.objects.count(), 1)
        art = SynthesizedArticle.objects.first()
        self.assertEqual(art.topics, ['Energy', 'Policy'])

        raw2 = RawArticle.objects.create(
            url='https://example.com/update-2',
            source_type='rss',
            source_data={'title': 'Solar Tender Raised', 'content': 'Tender raised to 2.5 GW.'},
        )
        with (
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.verify_event_match', return_value=(True, {'rerank_score': 0.9})),
            patch('sumsaar.pipeline.extract_entities', return_value=[('2.5 gw', 'QUANTITY')]),
            patch(
                'sumsaar.pipeline.FactExtractor.generate',
                return_value=FactExtractorOutput(
                    facts=[FactItem(entity='Capacity', value='2.5 GW')]
                ),
            ),
            patch(
                'sumsaar.pipeline.StoryUpdater.generate',
                return_value=LLMArticle(
                    title='State Raises Solar Tender to 2.5 GW',
                    content='Officials raised the solar tender to 2.5 GW.',
                    keywords=['Energy'],
                    facts_timeline=[
                        FactItem(entity='Capacity', value='2.5 GW', conflict_resolved=True)
                    ],
                ),
            ),
        ):
            process_incoming_article(raw2.id)

        art.refresh_from_db()
        self.assertEqual(len(art.sources), 2)
        self.assertEqual(art.headline, 'State Raises Solar Tender to 2.5 GW')

    def test_archive_expired_raw_articles_task(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalCompressedStorage(base_dir=tmpdir)
            old_raw = RawArticle.objects.create(
                url='https://example.com/old',
                source_type='rss',
                source_data={'title': 'Old News', 'content': 'Archived long text'},
            )
            RawArticle.objects.filter(pk=old_raw.pk).update(
                fetched_at=timezone.now() - timedelta(days=10)
            )
            with patch('chitrapat.tasks.get_storage_backend', return_value=storage):
                count = archive_expired_raw_articles()
            self.assertEqual(count, 1)
            old_raw.refresh_from_db()
            self.assertTrue(old_raw.is_archived)
            with patch('chitrapat.models.ingestion.get_storage_backend', return_value=storage):
                self.assertEqual(old_raw.get_content(), 'Archived long text')

    def test_ingest_source_rss_watermark_and_rate_limit(self):
        src = DataSource.objects.create(
            name='Example RSS',
            url='https://example.com/rss.xml',
            source_type='rss',
            rate_limit_rpm=30,
            last_watermark=parse_date_utc('2026-04-10T10:00:00Z'),
        )
        old_entry = SimpleNamespace(
            link='https://example.com/old-item',
            title='Stale Item',
            published='2026-04-10T09:00:00Z',
            summary='Short summary',
            get=lambda k, d=None: [],
        )
        new_entry = SimpleNamespace(
            link='https://example.com/new-item',
            title='Fresh Breaking Item',
            published='2026-04-10T12:00:00Z',
            summary='Detailed news content ' * 20,
            get=lambda k, d=None: [],
        )
        fake_feed = SimpleNamespace(bozo=False, entries=[old_entry, new_entry])
        limiter_ok = MagicMock()
        limiter_ok.acquire.return_value = True

        with (
            patch('sumsaar.rss.get_rate_limiter', return_value=limiter_ok),
            patch('sumsaar.rss.feedparser.parse', return_value=fake_feed),
            patch('sumsaar.rss.current_app.send_task') as mock_send,
        ):
            count = ingest_source(src)

        self.assertEqual(count, 1)
        self.assertEqual(RawArticle.objects.filter(url='https://example.com/new-item').count(), 1)
        self.assertEqual(RawArticle.objects.filter(url='https://example.com/old-item').count(), 0)
        mock_send.assert_called_once()
        src.refresh_from_db()
        self.assertEqual(src.last_watermark, parse_date_utc('2026-04-10T12:00:00Z'))

        limiter_blocked = MagicMock()
        limiter_blocked.acquire.return_value = False
        with patch('sumsaar.rss.get_rate_limiter', return_value=limiter_blocked):
            self.assertEqual(ingest_source(src), 0)
        self.assertTrue(
            PipelineEvent.objects.filter(feed_id=src.id, error_code='rate_limited').exists()
        )

    def test_resynthesize_developing_clusters_targeted_and_all(self):
        c1 = StoryCluster.objects.create(status='developing')
        c2 = StoryCluster.objects.create(status='developing')
        a1 = SynthesizedArticle.objects.create(
            cluster=c1,
            headline='Initial C1',
            content='Old body 1',
            facts_timeline=[{'entity': 'Rate', 'value': '5%'}],
        )
        a2 = SynthesizedArticle.objects.create(
            cluster=c2,
            headline='Initial C2',
            content='Old body 2',
            facts_timeline=[{'entity': 'Rate', 'value': '6%'}],
        )
        with patch(
            'chitrapat.tasks.Summarizer.generate',
            return_value=LLMArticle(title='Updated Title', content='Updated Body'),
        ):
            self.assertEqual(resynthesize_developing_clusters(cluster_id=c1.id), 1)
        a1.refresh_from_db()
        a2.refresh_from_db()
        self.assertEqual(a1.headline, 'Updated Title')
        self.assertEqual(a2.headline, 'Initial C2')

        with patch(
            'chitrapat.tasks.Summarizer.generate',
            return_value=LLMArticle(title='Sweep Title', content='Sweep Body'),
        ):
            self.assertEqual(resynthesize_developing_clusters(), 2)
        a2.refresh_from_db()
        self.assertEqual(a2.headline, 'Sweep Title')

    def test_compact_developing_clusters_uses_raw_articles_and_archives_duplicate(self):
        RawArticle.objects.create(
            url='https://example.com/hasina-1',
            source_type='rss',
            source_data={'title': 'Hasina Border Update', 'content': 'Primary raw detail one.'},
        )
        RawArticle.objects.create(
            url='https://example.com/hasina-2',
            source_type='rss',
            source_data={'title': 'Hasina Flight Plan', 'content': 'Primary raw detail two.'},
        )
        c1 = StoryCluster.objects.create(title='Hasina 1', status='developing')
        c2 = StoryCluster.objects.create(title='Hasina 2', status='developing')
        a1 = SynthesizedArticle.objects.create(
            cluster=c1,
            headline='Hasina Border Update',
            content='Summary 1',
            sources=['https://example.com/hasina-1'],
            facts_timeline=[{'entity': 'Hasina', 'value': 'Border update'}],
        )
        a2 = SynthesizedArticle.objects.create(
            cluster=c2,
            headline='Hasina Flight Plan',
            content='Summary 2',
            sources=['https://example.com/hasina-2'],
            facts_timeline=[{'entity': 'Awami League', 'value': 'Booked flights'}],
        )
        vec = [0.04] * 384
        ArticleVector.objects.create(article=a1, embedding=vec, embedding_model='BAAI/bge-small-en-v1.5')
        ArticleVector.objects.create(article=a2, embedding=vec, embedding_model='BAAI/bge-small-en-v1.5')

        captured_prompts = []

        def fake_generate(prompt, schema_model=None):
            captured_prompts.append(prompt)
            return LLMArticle(
                title='Compacted Hasina Return Story',
                content='Merged primary synthesis.',
                keywords=['Bangladesh', 'Sheikh Hasina'],
            )

        with (
            patch('sumsaar.pipeline.verify_event_match', return_value=(True, {'rerank_score': 0.8})),
            patch('sumsaar.pipeline.Summarizer.generate', side_effect=fake_generate),
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.extract_entities', return_value=[('bangladesh', 'GPE')]),
        ):
            merged = compact_developing_clusters(max_distance=0.28)

        self.assertEqual(merged, 1)
        self.assertIn('Primary raw detail one.', captured_prompts[0])
        self.assertIn('Primary raw detail two.', captured_prompts[0])
        c1.refresh_from_db()
        c2.refresh_from_db()
        archived = [c for c in (c1, c2) if c.status == 'archived']
        kept = [c for c in (c1, c2) if c.status == 'developing']
        self.assertEqual(len(archived), 1)
        self.assertEqual(len(kept), 1)
        kept_art = kept[0].articles.first()
        self.assertEqual(len(kept_art.sources), 2)
        self.assertEqual(ArticleVector.objects.filter(article__cluster=archived[0]).count(), 0)

    def test_normalize_facts_timeline_sorts_chronologically_and_drops_meta_dates(self):
        raw_facts = [
            {'entity': 'Article Publication Date', 'value': 'December 23, 2026', 'timestamp': ''},
            {'entity': 'Expected Return', 'value': 'Move to Kolkata on December 26, 2026', 'timestamp': ''},
            {'entity': 'Fled Bangladesh', 'value': 'August 2024', 'timestamp': ''},
            {'entity': 'July Uprising', 'value': 'Crackdown on protesters during July 2024', 'timestamp': ''},
            {'entity': 'Tribunal Sentence', 'value': 'Death sentence in absentia in November 2025', 'timestamp': ''},
        ]
        norm = normalize_facts_timeline(raw_facts)
        entities = [f['entity'] for f in norm]
        self.assertNotIn('Article Publication Date', entities)
        self.assertEqual(
            entities,
            ['July Uprising', 'Fled Bangladesh', 'Tribunal Sentence', 'Expected Return'],
        )
        self.assertEqual(norm[0]['timestamp'], 'July 2024')
        self.assertEqual(norm[1]['value'], 'Fled Bangladesh')

    def test_settle_stale_developing_clusters_and_reopen_on_merge(self):
        stale_breaking = StoryCluster.objects.create(title='Old Breaking', status='developing', horizon='breaking')
        fresh_breaking = StoryCluster.objects.create(title='Fresh Breaking', status='developing', horizon='breaking')
        active_long = StoryCluster.objects.create(title='Ongoing Trade Deal', status='developing', horizon='long_running')

        StoryCluster.objects.filter(pk=stale_breaking.pk).update(
            last_updated=timezone.now() - timedelta(hours=100)
        )
        StoryCluster.objects.filter(pk=active_long.pk).update(
            last_updated=timezone.now() - timedelta(days=10)
        )

        settled = settle_stale_developing_clusters()
        self.assertEqual(settled, 1)
        stale_breaking.refresh_from_db()
        fresh_breaking.refresh_from_db()
        active_long.refresh_from_db()
        self.assertEqual(stale_breaking.status, 'settled')
        self.assertEqual(fresh_breaking.status, 'developing')
        self.assertEqual(active_long.status, 'developing')

        # Merging a new update into a settled cluster re-opens it to developing
        art = SynthesizedArticle.objects.create(
            cluster=stale_breaking,
            headline='Old Breaking',
            content='Initial story',
            sources=['https://example.com/1'],
        )
        vec = [0.07] * 384
        ArticleVector.objects.create(article=art, embedding=vec, embedding_model='BAAI/bge-small-en-v1.5')
        raw = RawArticle.objects.create(
            url='https://example.com/follow-up',
            source_type='rss',
            source_data={'title': 'New Development', 'content': 'New development arrived.'},
        )
        with (
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.verify_event_match', return_value=(True, {'rerank_score': 0.9})),
            patch('sumsaar.pipeline.extract_entities', return_value=[('dhaka', 'GPE')]),
            patch('sumsaar.pipeline.FactExtractor.generate', return_value=FactExtractorOutput(facts=[])),
            patch(
                'sumsaar.pipeline.StoryUpdater.generate',
                return_value=LLMArticle(title='Reopened Story', content='Updated content'),
            ),
        ):
            process_incoming_article(raw.id)

        stale_breaking.refresh_from_db()
        self.assertEqual(stale_breaking.status, 'developing')

    def test_management_commands_seed_datasources_and_reembed_vectors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(f'{tmpdir}/feeds.csv', 'w', encoding='utf-8') as fd:
                fd.write('link,feed_type\nhttps://good.example.com/rss,story\nhttps://bad.example.com/rss,story\n')
            with open(f'{tmpdir}/feeds_blacklist.csv', 'w', encoding='utf-8') as fd:
                fd.write('substring\nbad.example.com\n')

            out = StringIO()
            with patch.dict('chitrapat.management.commands.seed_datasources.PROJECT_DIRS', {'runtime': tmpdir}):
                call_command('seed_datasources', stdout=out)

            self.assertTrue(DataSource.objects.filter(url='https://good.example.com/rss', is_active=True).exists())
            self.assertTrue(DataSource.objects.filter(url='https://bad.example.com/rss', is_blacklisted=True).exists())
            self.assertIn('Seeded 2 DataSources', out.getvalue())

        cluster = StoryCluster.objects.create(status='developing')
        art = SynthesizedArticle.objects.create(cluster=cluster, headline='Vector H', content='Vector B')
        vec = ArticleVector.objects.create(
            article=art,
            embedding=[0.01] * 384,
            embedding_model='old-model',
        )
        out_re = StringIO()
        with patch('chitrapat.management.commands.reembed_vectors.embed_text', return_value=[0.09] * 384):
            call_command('reembed_vectors', stdout=out_re)
        vec.refresh_from_db()
        self.assertAlmostEqual(vec.embedding[0], 0.09, places=4)
        self.assertIn('Re-embedded 1 vectors', out_re.getvalue())
