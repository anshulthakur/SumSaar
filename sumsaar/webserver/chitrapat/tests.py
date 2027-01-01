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
    UserProfile,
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

    def test_llm_generate_accumulates_streaming_chunks(self):
        from types import SimpleNamespace

        client = LLM(base_url='http://localhost:8080/v1', api_key='test-key', model='qwen3.5:4b')
        client.client = MagicMock()
        chunks = [
            SimpleNamespace(choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(content='{"tldr": ', refusal=None))]),
            SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', delta=SimpleNamespace(content='"Streamed OK."}', refusal=None))]),
        ]
        client.client.chat.completions.create.return_value = iter(chunks)

        from sumsaar.llm import TldrOutput

        out = client.generate('test prompt', schema_model=TldrOutput)
        self.assertEqual(out.tldr, 'Streamed OK.')
        _, call_kwargs = client.client.chat.completions.create.call_args
        self.assertTrue(call_kwargs['stream'])


class APIEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.staff_user = User.objects.create_user(
            username='ops_admin', password='secret', is_staff=True
        )
        self.reader_user = User.objects.create_user(
            username='reader_nonstaff', password='secret', is_staff=False
        )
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

        # Bad date_from -> 400; anonymous followed_only=1 without topics -> 0 results
        self.assertEqual(self.client.get('/api/articles/?date_from=bad-date').status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(self.client.get('/api/articles/?followed_only=1').data['count'], 0)

        res_detail = self.client.get(f'/api/articles/{self.article.id}/')
        self.assertEqual(res_detail.status_code, status.HTTP_200_OK)
        self.assertEqual(res_detail.data['cluster_id'], self.cluster.id)
        self.assertEqual(res_detail.data['source_details'][0]['raw_article_id'], self.raw.id)
        self.assertEqual(res_detail.data['source_details'][0]['title'], 'Source 1')

        res_raw = self.client.get(f'/api/raw-articles/{self.raw.id}/')
        self.assertEqual(res_raw.status_code, status.HTTP_200_OK)
        self.assertEqual(res_raw.data['content'], 'Full article body')

    def test_pipeline_overview_and_fetch_trigger(self):
        self.assertEqual(self.client.get('/api/pipeline/').status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(self.client.get('/api/raw-articles/').status_code, status.HTTP_403_FORBIDDEN)
        self.client.force_authenticate(user=self.reader_user)
        self.assertEqual(self.client.get('/api/pipeline/').status_code, status.HTTP_403_FORBIDDEN)
        self.client.force_authenticate(user=self.staff_user)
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

        with patch('chitrapat.views.operations.fetch_articles_task.apply_async') as mock_apply:
            res_fetch = self.client.post('/api/fetch-articles/')
            self.assertEqual(res_fetch.status_code, status.HTTP_202_ACCEPTED)
            mock_apply.assert_called_once()
            self.assertEqual(mock_apply.call_args.kwargs['priority'], 0)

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
        self.client.force_authenticate(user=self.staff_user)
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
        self.client.force_authenticate(user=self.staff_user)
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
        new_art = SynthesizedArticle.objects.get(cluster_id=new_cid)
        new_art.facts_timeline = [{'entity': 'SplitFact', 'value': 'Moved fact', 'timestamp': '2026-12-27'}]
        new_art.save(update_fields=['facts_timeline'])

        res_merge = self.client.post(
            f'/api/clusters/{self.cluster.id}/merge/',
            {'source_cluster_id': new_cid},
            format='json',
        )
        self.assertEqual(res_merge.status_code, status.HTTP_200_OK)
        self.assertEqual(StoryCluster.objects.get(pk=new_cid).status, 'merged')
        self.article.refresh_from_db()
        self.assertTrue(
            any(f.get('entity') == 'SplitFact' for f in self.article.facts_timeline)
        )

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

        # Validation errors return 400 instead of 500
        self.assertEqual(
            self.client.put('/api/preferences/', {'followed_topics': 'not-a-list'}, format='json').status_code,
            status.HTTP_400_BAD_REQUEST,
        )
        self.assertEqual(
            self.client.post(
                f'/api/articles/{self.article.id}/interact/',
                {'interaction_type': 'invalid_type'},
                format='json',
            ).status_code,
            status.HTTP_400_BAD_REQUEST,
        )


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

    def test_verify_event_match_allows_strong_rerank_with_low_ner_jaccard(self):
        class _FakeReranker:
            def rerank(self, _q, docs):
                return [8.1 for _ in docs]

        with (
            patch(
                'sumsaar.nlp.verifier.extract_entities',
                side_effect=[
                    [('faa', 'ORG')],
                    [('the federal aviation administration', 'ORG')],
                ],
            ),
            patch('sumsaar.nlp.verifier.get_reranker', return_value=_FakeReranker()),
        ):
            passed, details = verify_event_match(
                'Two F-16 jets collide at Tucson airport',
                'Two US F-16 fighter jets collide at Tucson International Airport',
            )
            self.assertTrue(passed)
            self.assertGreaterEqual(details['rerank_score'], 1.0)

    def test_ingest_source_rss_http_error_logs_status_instead_of_mismatched_tag(self):
        import requests as req_lib

        src = DataSource.objects.create(
            name='Blocked RSS',
            source_type='rss',
            url='https://blocked.example.com/feed',
            rate_limit_rpm=60,
        )
        fake_resp = MagicMock()
        fake_resp.status_code = 403
        fake_resp.reason = 'Forbidden'
        http_err = req_lib.HTTPError('403 Forbidden', response=fake_resp)
        fake_resp.raise_for_status.side_effect = http_err

        with (
            patch('sumsaar.rss.is_url_allowed_by_robots', return_value=True),
            patch('sumsaar.rss.requests.get', return_value=fake_resp),
        ):
            ingested = ingest_source(src)

        self.assertEqual(ingested, 0)
        ev = PipelineEvent.objects.filter(feed_id=src.id, stage='fetch', outcome='error').latest('id')
        self.assertEqual(ev.error_code, 'http_403')
        self.assertIn('HTTP 403 Forbidden', ev.detail)

    def test_process_incoming_article_creates_and_merges(self):
        from sumsaar.runtime_config import invalidate_runtime_config_cache

        RuntimeConfig.objects.update_or_create(
            key='MIN_SOURCES_FOR_FULL_SYNTHESIS', defaults={'value': 1}
        )
        invalidate_runtime_config_cache()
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
                'sumsaar.pipeline.TimelineReconciler.generate',
                return_value=FactExtractorOutput(
                    facts=[
                        FactItem(
                            entity='Capacity',
                            value='2.5 GW',
                            source='https://example.com/update-2',
                            conflict_resolved=True,
                        )
                    ]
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
        self.assertTrue(art.facts_timeline[0]['conflict_resolved'])
        self.assertEqual(art.facts_timeline[0]['source'], 'https://example.com/update-2')
        self.assertTrue(PipelineEvent.objects.filter(stage='extract_facts', outcome='ok').exists())
        self.assertTrue(PipelineEvent.objects.filter(stage='reconcile', outcome='ok').exists())
        self.assertTrue(PipelineEvent.objects.filter(stage='llm', outcome='ok').exists())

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

        fake_resp = MagicMock(content=b'<rss/>', status_code=200)
        with (
            patch('sumsaar.rss.get_rate_limiter', return_value=limiter_ok),
            patch('sumsaar.rss.requests.get', return_value=fake_resp),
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
        with (
            patch(
                'sumsaar.pipeline.Summarizer.generate',
                return_value=LLMArticle(title='Updated Title', content='Updated Body [1].'),
            ),
            patch('sumsaar.pipeline.embed_text', return_value=[0.03] * 384),
            patch('sumsaar.pipeline.extract_entities', return_value=[('rate', 'ORG')]),
        ):
            self.assertEqual(resynthesize_developing_clusters(cluster_id=c1.id), 1)
        a1.refresh_from_db()
        a2.refresh_from_db()
        self.assertEqual(a1.headline, 'Updated Title')
        self.assertIsNotNone(a1.search_vector)
        self.assertTrue(ArticleVector.objects.filter(article=a1).exists())
        self.assertEqual(a2.headline, 'Initial C2')

        with (
            patch(
                'sumsaar.pipeline.Summarizer.generate',
                return_value=LLMArticle(title='Sweep Title', content='Sweep Body [1].'),
            ),
            patch('sumsaar.pipeline.embed_text', return_value=[0.03] * 384),
            patch('sumsaar.pipeline.extract_entities', return_value=[('rate', 'ORG')]),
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
        merged_clusters = [c for c in (c1, c2) if c.status == 'merged']
        kept = [c for c in (c1, c2) if c.status == 'developing']
        self.assertEqual(len(merged_clusters), 1)
        self.assertEqual(len(kept), 1)
        kept_art = kept[0].articles.first()
        self.assertEqual(len(kept_art.sources), 2)
        self.assertEqual(ArticleVector.objects.filter(article__cluster=merged_clusters[0]).count(), 0)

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

        # Non-merged archived cluster also re-opens on new update, while merged never matches
        stale_breaking.status = 'archived'
        stale_breaking.save(update_fields=['status'])
        raw2 = RawArticle.objects.create(
            url='https://example.com/follow-up-2',
            source_type='rss',
            source_data={'title': 'Reopen Archived', 'content': 'Archived story updated.'},
        )
        with (
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.verify_event_match', return_value=(True, {'rerank_score': 0.9})),
            patch('sumsaar.pipeline.extract_entities', return_value=[('dhaka', 'GPE')]),
            patch('sumsaar.pipeline.FactExtractor.generate', return_value=FactExtractorOutput(facts=[])),
            patch(
                'sumsaar.pipeline.StoryUpdater.generate',
                return_value=LLMArticle(title='Reopened Archived Story', content='Updated content'),
            ),
        ):
            process_incoming_article(raw2.id)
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


class ExpandedCoverageTests(TestCase):
    """Section J coverage for auth/ops permissions, crawler, rate limiter, image ranking, and LLM."""

    def setUp(self):
        self.client = APIClient()
        self.reader = User.objects.create_user(username='reader_j', password='pw')
        self.staff = User.objects.create_user(username='staff_j', password='pw', is_staff=True)
        self.cluster = StoryCluster.objects.create(title='Section J Story', status='developing')
        self.article = SynthesizedArticle.objects.create(
            cluster=self.cluster,
            headline='Section J Headline',
            content='Global markets rallied today [1].',
            topics=['Finance'],
            sources=['https://example.com/j1'],
        )
        SynthesizedArticle.objects.filter(pk=self.article.pk).update(
            search_vector=SearchVector('headline', 'content')
        )

    def test_ops_require_auth_and_raw_article_permissions(self):
        for endpoint in ['/api/pipeline/', '/api/sources/', '/api/raw-articles/', '/api/config/']:
            res_anon = self.client.get(endpoint)
            self.assertIn(res_anon.status_code, (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN))

        self.client.force_authenticate(user=self.reader)
        res_reader = self.client.get('/api/pipeline/')
        self.assertEqual(res_reader.status_code, status.HTTP_403_FORBIDDEN)

        self.client.force_authenticate(user=self.staff)
        res_staff = self.client.get('/api/pipeline/')
        self.assertEqual(res_staff.status_code, status.HTTP_200_OK)

    def test_auth_me_login_logout_and_hybrid_search_flags(self):
        res_me_anon = self.client.get('/api/auth/me/')
        self.assertEqual(res_me_anon.status_code, status.HTTP_200_OK)
        self.assertFalse(res_me_anon.data['authenticated'])

        res_bad = self.client.post(
            '/api/auth/login/', {'username': 'reader_j', 'password': 'wrong'}, format='json'
        )
        self.assertEqual(res_bad.status_code, status.HTTP_401_UNAUTHORIZED)

        res_ok = self.client.post(
            '/api/auth/login/', {'username': 'reader_j', 'password': 'pw'}, format='json'
        )
        self.assertEqual(res_ok.status_code, status.HTTP_200_OK)

        self.client.post(
            f'/api/articles/{self.article.id}/interact/', {'interaction_type': 'bookmark'}, format='json'
        )
        merged_cluster = StoryCluster.objects.create(title='Merged Out', status='merged')
        merged_art = SynthesizedArticle.objects.create(
            cluster=merged_cluster,
            headline='Section J Merged Headline',
            content='Global markets rallied today.',
        )
        SynthesizedArticle.objects.filter(pk=merged_art.pk).update(
            search_vector=SearchVector('headline', 'content')
        )

        with patch('sumsaar.search.embed_text', return_value=[0.1] * 384):
            res_search = self.client.get('/api/search/?q=markets')
        self.assertEqual(res_search.status_code, status.HTTP_200_OK)
        returned_ids = [r['id'] for r in res_search.data['results']]
        self.assertIn(self.article.id, returned_ids)
        self.assertNotIn(merged_art.id, returned_ids)
        hit = next(r for r in res_search.data['results'] if r['id'] == self.article.id)
        self.assertTrue(hit['bookmarked'])

        res_logout = self.client.post('/api/auth/logout/')
        self.assertEqual(res_logout.status_code, status.HTTP_200_OK)
        self.assertFalse(self.client.get('/api/auth/me/').data['authenticated'])

    def test_rate_limiter_crawler_and_llm_role_overrides(self):
        from sumsaar.ingestion import rank_cluster_images
        from sumsaar.ingestion.rate_limiter import RedisRateLimiter
        from sumsaar.llm import LLM

        limiter = RedisRateLimiter(redis_url='redis://localhost:6379/0')
        with patch.object(limiter, '_script', return_value=1):
            self.assertTrue(limiter.acquire('source:1', 5))
        with patch.object(limiter, '_script', return_value=0):
            self.assertFalse(limiter.acquire('source:1', 5))

        with patch('sumsaar.ingestion.images.embed_text', return_value=[1.0, 0.0]):
            ranked = rank_cluster_images('Headline', [
                {'lead_image': 'https://a.com/rep.jpg', 'is_representational': True},
                {'lead_image': 'https://a.com/event.jpg', 'is_representational': False},
            ])
        self.assertEqual(ranked['lead_image'], 'https://a.com/event.jpg')

        with patch(
            'sumsaar.llm.get_runtime_config',
            side_effect=lambda k, d: (
                {
                    'Default': {
                        'model': 'custom-model',
                        'reasoning': 'off',
                        'base_url': 'https://api.example.com/v1',
                        'api_key': 'sk-test-key',
                    }
                }
                if k == 'LLM_ROLE_OVERRIDES'
                else d
            ),
        ):
            llm = LLM()
            self.assertEqual(llm.model, 'custom-model')
            self.assertFalse(llm._is_ollama)

        mock_choice = MagicMock()
        mock_choice.finish_reason = 'length'
        mock_choice.message.content = None
        mock_choice.message.refusal = None
        with patch.object(llm.client.chat.completions, 'create', return_value=MagicMock(choices=[mock_choice])):
            with self.assertRaises(ValueError):
                llm.generate('test prompt', schema_model=None)

    def test_pipeline_events_search_by_id_stage_and_detail(self):
        from chitrapat.models import PipelineEvent

        self.client.force_authenticate(user=self.staff)
        ev_llm = PipelineEvent.objects.create(
            feed_id=12,
            stage='llm',
            outcome='ok',
            duration_ms=7500,
            detail='Summarizer created Cluster #1',
        )
        PipelineEvent.objects.create(
            feed_id=99,
            stage='fetch',
            outcome='error',
            error_code='timeout',
            detail='Request timed out',
        )

        res_id = self.client.get(f'/api/events/?q=%23{ev_llm.id}')
        self.assertEqual(res_id.status_code, status.HTTP_200_OK)
        self.assertEqual(res_id.data['count'], 1)
        self.assertEqual(res_id.data['results'][0]['id'], ev_llm.id)

        res_stage = self.client.get('/api/events/?stage=fetch&q=timeout')
        self.assertEqual(res_stage.status_code, status.HTTP_200_OK)
        self.assertEqual(res_stage.data['count'], 1)
        self.assertEqual(res_stage.data['results'][0]['stage'], 'fetch')

    def test_telemetry_noop_when_otel_endpoint_unset(self):
        import sumsaar.telemetry as telemetry

        with (
            patch.object(telemetry, '_tracer', None),
            patch.object(telemetry, '_initialized', False),
            patch.dict('os.environ', {'OTEL_EXPORTER_OTLP_ENDPOINT': ''}, clear=False),
        ):
            self.assertFalse(telemetry.init_llm_telemetry())
            with telemetry.trace_span('noop_span', {'k': 'v'}) as span:
                self.assertIsNone(span)

    def test_articles_filter_by_cluster_id_and_status(self):
        settled_cluster = StoryCluster.objects.create(title='Settled Story', status='settled')
        SynthesizedArticle.objects.create(
            cluster=settled_cluster,
            headline='Settled Headline',
            content='Settled body.',
        )
        res_id = self.client.get(f'/api/articles/?q=%23{settled_cluster.id}')
        self.assertEqual(res_id.status_code, status.HTTP_200_OK)
        self.assertEqual(res_id.data['count'], 1)
        self.assertEqual(res_id.data['results'][0]['cluster_id'], settled_cluster.id)

        res_status = self.client.get('/api/articles/?status=settled')
        self.assertEqual(res_status.status_code, status.HTTP_200_OK)
        self.assertEqual(res_status.data['count'], 1)
        self.assertEqual(res_status.data['results'][0]['status'], 'settled')

    def test_pipeline_overview_stage_latencies(self):
        from chitrapat.models import PipelineEvent

        self.client.force_authenticate(user=self.staff)
        PipelineEvent.objects.create(stage='cluster', outcome='ok', duration_ms=120)
        PipelineEvent.objects.create(stage='llm', outcome='ok', duration_ms=4200)
        PipelineEvent.objects.create(stage='llm', outcome='ok', duration_ms=8200)

        res = self.client.get('/api/pipeline/')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        lat = res.data['stage_latencies_24h']
        self.assertEqual(lat['cluster']['avg_ms'], 120)
        self.assertEqual(lat['llm']['samples'], 2)
        self.assertEqual(lat['llm']['max_ms'], 8200)
        self.assertGreaterEqual(lat['llm']['p95_ms'], lat['llm']['p50_ms'])

    def test_source_content_mode_and_render_mode_hints(self):
        from sumsaar.rss import _extract_entry_content_with_meta

        self.client.force_authenticate(user=self.staff)
        res_bad = self.client.post(
            '/api/sources/',
            {
                'name': 'Bad Hint',
                'url': 'https://example.com/bad-hint.xml',
                'source_type': 'rss',
                'config': {'content_mode': 'invalid_mode'},
            },
            format='json',
        )
        self.assertEqual(res_bad.status_code, status.HTTP_400_BAD_REQUEST)

        res_ok = self.client.post(
            '/api/sources/',
            {
                'name': 'Legacy Title Feed',
                'url': 'https://example.com/legacy.xml',
                'source_type': 'rss',
                'config': {'feed_type': 'title', 'render_mode': 'js'},
            },
            format='json',
        )
        self.assertEqual(res_ok.status_code, status.HTTP_201_CREATED)
        self.assertEqual(res_ok.data['config']['content_mode'], 'blurb')
        self.assertEqual(res_ok.data['config']['render_mode'], 'js')

        with patch('sumsaar.rss.scrape_with_playwright', return_value=('<html/>', 'JS body')) as pw_mock:
            _, text, used_pw = _extract_entry_content_with_meta(
                'https://example.com/a',
                '<p>' + ('A' * 400) + '</p>',
                content_mode='blurb',
                render_mode='js',
            )
            self.assertTrue(used_pw)
            self.assertEqual(text, 'JS body')
            pw_mock.assert_called_once()

        with patch('sumsaar.rss.trafilatura.fetch_url') as tf_mock:
            _, text_full, _ = _extract_entry_content_with_meta(
                'https://example.com/b',
                '<p>Short full RSS story.</p>',
                content_mode='full',
                render_mode='ssr',
            )
            self.assertEqual(text_full, 'Short full RSS story.')
            tf_mock.assert_not_called()

    def test_format_tagged_facts_and_context_split(self):
        from sumsaar.pipeline import format_tagged_facts

        facts = [
            {
                'entity': 'Treaty',
                'value': 'Extradition treaty excludes political offenses.',
                'timestamp': '',
                'source': 'https://example.com/a',
                'conflict_resolved': False,
            },
            {
                'entity': 'Arrival',
                'value': 'Delegation arrived in Dhaka.',
                'timestamp': '2026-12-26',
                'source': 'https://example.com/b',
                'conflict_resolved': True,
            },
        ]
        dated_block, context_block = format_tagged_facts(
            facts, ['https://example.com/a', 'https://example.com/b']
        )
        self.assertIn('[2026-12-26] [2] Arrival: Delegation arrived in Dhaka. (updated)', dated_block)
        self.assertIn('[1] Treaty: Extradition treaty excludes political offenses.', context_block)

    def test_source_discover_endpoint_feeds_web_only_and_ssrf_guard(self):
        self.client.force_authenticate(user=self.staff)
        res_ssrf = self.client.post(
            '/api/sources/discover/', {'url': 'http://127.0.0.1:8000/secret'}, format='json'
        )
        self.assertEqual(res_ssrf.status_code, status.HTTP_200_OK)
        self.assertEqual(res_ssrf.data['status'], 'unreachable')

        html_with_feed = (
            '<html><head><title>Example News</title>'
            '<link rel="alternate" type="application/rss+xml" title="Top Stories" href="/feed.xml">'
            '</head><body><p>' + ('Hello world ' * 60) + '</p></body></html>'
        ).encode()
        rss_xml = (
            b'<rss version="2.0"><channel><title>Example Top</title>'
            b'<item><title>One</title><link>https://example.com/1</link><description>Short</description></item>'
            b'</channel></rss>'
        )

        with (
            patch('chitrapat.discovery._validate_public_url', side_effect=lambda u: u),
            patch(
                'chitrapat.discovery._fetch_limited',
                side_effect=[
                    (200, 'text/html', html_with_feed),
                    (200, 'application/rss+xml', rss_xml),
                ],
            ),
        ):
            res_feed = self.client.post(
                '/api/sources/discover/', {'url': 'https://example.com'}, format='json'
            )
        self.assertEqual(res_feed.status_code, status.HTTP_200_OK)
        self.assertEqual(res_feed.data['status'], 'feeds_found')
        self.assertEqual(res_feed.data['discovered_feeds'][0]['url'], 'https://example.com/feed.xml')
        self.assertEqual(res_feed.data['discovered_feeds'][0]['suggested_content_mode'], 'blurb')

        spa_html = b'<html><head><title>SPA</title></head><body><div id="root"></div>Please enable JavaScript.</body></html>'
        with (
            patch('chitrapat.discovery._validate_public_url', side_effect=lambda u: u),
            patch(
                'chitrapat.discovery._fetch_limited',
                side_effect=[(200, 'text/html', spa_html), Exception('404'), Exception('404'), Exception('404')],
            ),
        ):
            res_web = self.client.post(
                '/api/sources/discover/', {'url': 'https://spa.example.com'}, format='json'
            )
        self.assertEqual(res_web.data['status'], 'web_only')
        self.assertEqual(res_web.data['recommended_render_mode'], 'js')

    def test_timeline_reconciler_role_override_and_cache_invalidation(self):
        from sumsaar.llm import TimelineReconciler

        self.client.force_authenticate(user=self.staff)
        res = self.client.post(
            '/api/config/',
            {
                'configs': [
                    {
                        'key': 'LLM_ROLE_OVERRIDES',
                        'value': {
                            'TimelineReconciler': {
                                'base_url': 'https://reconciler.example.com/v1',
                                'model': 'fast-reconcile-model',
                                'reasoning': 'off',
                                'api_key': 'sk-rec',
                                'max_tokens': 1536,
                            }
                        },
                    }
                ]
            },
            format='json',
        )
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        rec = TimelineReconciler()
        self.assertEqual(rec.model, 'fast-reconcile-model')
        self.assertEqual(rec.base_url, 'https://reconciler.example.com/v1')
        self.assertEqual(rec.max_tokens, 1536)
        self.assertFalse(rec._is_ollama)

    def test_topics_endpoint_and_bookmarked_only_filter(self):
        res_topics = self.client.get('/api/topics/')
        self.assertEqual(res_topics.status_code, status.HTTP_200_OK)
        self.assertIn('Finance', res_topics.data['results'])

        self.client.force_authenticate(user=self.reader)
        self.client.post(
            f'/api/articles/{self.article.id}/interact/', {'interaction_type': 'bookmark'}, format='json'
        )
        res_bm = self.client.get('/api/articles/?bookmarked_only=1')
        self.assertEqual(res_bm.status_code, status.HTTP_200_OK)
        self.assertEqual(res_bm.data['count'], 1)
        self.assertEqual(res_bm.data['results'][0]['id'], self.article.id)

    def test_downvote_mutual_exclusion_interest_vector_and_suppression(self):
        vec_a = [1.0] + [0.0] * 383
        vec_b = [1.0] + [0.0] * 383
        vec_c = [0.0, 1.0] + [0.0] * 382

        ArticleVector.objects.create(article=self.article, embedding=vec_a)

        cluster_b = StoryCluster.objects.create(status='developing')
        article_b = SynthesizedArticle.objects.create(
            cluster=cluster_b,
            headline='Similar Unwanted Story',
            content='Body B',
            topics=['Finance'],
        )
        ArticleVector.objects.create(article=article_b, embedding=vec_b)

        cluster_c = StoryCluster.objects.create(status='developing')
        article_c = SynthesizedArticle.objects.create(
            cluster=cluster_c,
            headline='Different Finance Story',
            content='Body C',
            topics=['Finance'],
        )
        ArticleVector.objects.create(article=article_c, embedding=vec_c)

        self.client.force_authenticate(user=self.reader)
        profile, _ = UserProfile.objects.get_or_create(user=self.reader)
        profile.followed_topics = ['Finance']
        profile.save()

        # 1. Like sets active=True and nudges interest_vector positively toward vec_a (+0.15)
        res_like = self.client.post(
            f'/api/articles/{self.article.id}/interact/', {'interaction_type': 'like'}, format='json'
        )
        self.assertEqual(res_like.status_code, status.HTTP_200_OK)
        self.assertTrue(res_like.data['active'])
        self.assertEqual(res_like.data['interaction_type'], 'like')

        profile.refresh_from_db()
        self.assertIsNotNone(profile.interest_vector)
        self.assertGreater(profile.interest_vector[0], 0.0)

        # 2. Downvote removes like, sets downvoted=True, and shifts interest_vector negatively (-0.25)
        res_down = self.client.post(
            f'/api/articles/{self.article.id}/interact/', {'interaction_type': 'downvote'}, format='json'
        )
        self.assertEqual(res_down.status_code, status.HTTP_200_OK)
        self.assertTrue(res_down.data['active'])
        self.assertEqual(res_down.data['interaction_type'], 'downvote')

        # Make interest_vector strongly negative on dim 0 so cosine distance to vec_b is > 1.20
        profile.interest_vector = [-1.0] + [0.0] * 383
        profile.save()

        res_list = self.client.get('/api/articles/')
        self.assertEqual(res_list.status_code, status.HTTP_200_OK)
        item_map = {item['id']: item for item in res_list.data['results']}
        self.assertEqual(item_map[self.article.id]['likes_count'], 0)
        self.assertFalse(item_map[self.article.id]['liked'])
        self.assertEqual(item_map[self.article.id]['downvotes_count'], 1)
        self.assertTrue(item_map[self.article.id]['downvoted'])

        # 3. For You (?topics=Finance&followed_only=1) excludes downvoted article and suppresses negatively aligned article_b
        res_for_you = self.client.get('/api/articles/?topics=Finance&followed_only=1')
        self.assertEqual(res_for_you.status_code, status.HTTP_200_OK)
        returned_ids = [item['id'] for item in res_for_you.data['results']]
        self.assertNotIn(self.article.id, returned_ids)
        self.assertNotIn(article_b.id, returned_ids)
        self.assertIn(article_c.id, returned_ids)

    def test_feedback_analytics_endpoint(self):
        # Reader cannot access ops analytics
        self.client.force_authenticate(user=self.reader)
        res_forbidden = self.client.get('/api/analytics/feedback/?timeframe=7d')
        self.assertEqual(res_forbidden.status_code, status.HTTP_403_FORBIDDEN)

        # Create downvotes & likes on self.article (self.cluster)
        self.client.post(
            f'/api/articles/{self.article.id}/interact/', {'interaction_type': 'downvote'}, format='json'
        )
        self.client.force_authenticate(user=self.staff)
        res = self.client.get('/api/analytics/feedback/?timeframe=7d')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.assertEqual(res.data['timeframe'], '7d')
        self.assertEqual(len(res.data['clusters']), 1)
        self.assertEqual(res.data['clusters'][0]['cluster_id'], self.cluster.id)
        self.assertEqual(res.data['clusters'][0]['downvotes'], 1)
        self.assertEqual(len(res.data['topics']), 1)
        self.assertEqual(res.data['topics'][0]['topic'], 'Finance')
        self.assertEqual(res.data['topics'][0]['downvotes'], 1)
        self.assertEqual(res.data['topics'][0]['downvote_ratio'], 1.0)

    def test_feedback_analytics_corpus_normalization_prevents_broad_topic_penalty(self):
        # 1 downvoted article tagged ['Kerala', 'Lottery'] vs 5 normal/liked ['Kerala'] articles
        lottery_cluster = StoryCluster.objects.create(title='Kerala Lottery Draw', status='developing')
        lottery_art = SynthesizedArticle.objects.create(
            cluster=lottery_cluster,
            headline='Kerala Lottery Results',
            content='Daily draw.',
            topics=['Kerala', 'Lottery'],
            sources=[],
        )
        self.client.force_authenticate(user=self.reader)
        self.client.post(
            f'/api/articles/{lottery_art.id}/interact/', {'interaction_type': 'downvote'}, format='json'
        )
        for idx in range(5):
            c = StoryCluster.objects.create(title=f'Kerala Infra {idx}', status='developing')
            art = SynthesizedArticle.objects.create(
                cluster=c,
                headline=f'Kerala Infrastructure Update {idx}',
                content='New bridge.',
                topics=['Kerala'],
                sources=[],
            )
            if idx < 2:
                self.client.post(
                    f'/api/articles/{art.id}/interact/', {'interaction_type': 'like'}, format='json'
                )

        self.client.force_authenticate(user=self.staff)
        res = self.client.get('/api/analytics/feedback/?timeframe=7d')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        topic_names = [t['topic'] for t in res.data['topics']]
        self.assertIn('Lottery', topic_names)
        self.assertIn('Kerala', topic_names)
        self.assertLess(topic_names.index('Lottery'), topic_names.index('Kerala'))
        by_topic = {t['topic']: t for t in res.data['topics']}
        self.assertEqual(by_topic['Kerala']['total_clusters'], 6)
        self.assertEqual(by_topic['Kerala']['clusters'], 1)
        self.assertGreater(by_topic['Lottery']['score'], by_topic['Kerala']['score'])

    def test_proactive_noise_gate_drops_lottery_and_respects_runtime_config(self):
        from sumsaar.ingestion.noise_filter import is_noise_article
        from sumsaar.pipeline import process_incoming_article
        from sumsaar.runtime_config import invalidate_runtime_config_cache

        invalidate_runtime_config_cache()
        noisy_raw = RawArticle.objects.create(
            url='https://reputed-paper.example.com/kerala-lottery-results-today',
            source_type='rss',
            source_data={
                'title': 'Kerala Lottery Results Today: Check Winning Numbers',
                'content': 'Here are the official Kerala lottery results for the weekly draw.',
            },
        )
        process_incoming_article(noisy_raw.id)
        self.assertFalse(
            SynthesizedArticle.objects.filter(sources__contains=[noisy_raw.url]).exists()
        )
        ev = PipelineEvent.objects.filter(
            stage='dedup',
            outcome='dropped',
            error_code='noise_filtered',
            detail__icontains=f'RawArticle #{noisy_raw.id}',
        ).first()
        self.assertIsNotNone(ev)
        self.assertIn('Kerala Lottery Results Today', ev.detail)

        # Staff can rescue/reprocess a dropped RawArticle bypassing the noise gate
        from unittest.mock import patch

        self.client.force_authenticate(user=self.staff)
        res_ov = self.client.get('/api/pipeline/')
        self.assertEqual(res_ov.status_code, status.HTTP_200_OK)
        self.assertEqual(res_ov.data['noise_filtered_24h'], 1)
        with patch('chitrapat.tasks.process_item_task.apply_async') as mock_apply:
            res_reprocess = self.client.post(f'/api/raw-articles/{noisy_raw.id}/reprocess/')
        self.assertEqual(res_reprocess.status_code, status.HTTP_200_OK)
        self.assertTrue(res_reprocess.data['bypass_noise_gate'])
        mock_apply.assert_called_once_with(
            args=(noisy_raw.id,), kwargs={'bypass_noise_gate': True}, priority=0
        )

        RuntimeConfig.objects.update_or_create(key='ENABLE_NOISE_GATE', defaults={'value': False})
        invalidate_runtime_config_cache()
        flagged, _ = is_noise_article('Kerala Lottery Results Today', 'Weekly draw numbers')
        self.assertFalse(flagged)

        RuntimeConfig.objects.update_or_create(key='ENABLE_NOISE_GATE', defaults={'value': True})
        RuntimeConfig.objects.update_or_create(
            key='NOISE_FILTER_PATTERNS', defaults={'value': ['celebrity gossip']}
        )
        invalidate_runtime_config_cache()
        flagged_custom, pat = is_noise_article('Top Celebrity Gossip Today', 'Rumor roundup')
        self.assertTrue(flagged_custom)
        self.assertEqual(pat, 'celebrity gossip')
        invalidate_runtime_config_cache()

    def test_retrospective_prune_rejected_hides_from_feed_search_map_and_analytics(self):
        self.client.force_authenticate(user=self.reader)
        self.client.post(
            f'/api/articles/{self.article.id}/interact/', {'interaction_type': 'downvote'}, format='json'
        )
        self.article.countries = ['IN']
        self.article.save(update_fields=['countries'])

        self.client.force_authenticate(user=self.staff)
        res = self.client.post(f'/api/clusters/{self.cluster.id}/rejected/')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.assertEqual(res.data['status'], 'rejected')
        self.cluster.refresh_from_db()
        self.assertEqual(self.cluster.status, 'rejected')
        self.assertFalse(ArticleVector.objects.filter(article=self.article).exists())

        res_list = self.client.get('/api/articles/')
        self.assertEqual(res_list.status_code, status.HTTP_200_OK)
        self.assertNotIn(self.article.id, [a['id'] for a in res_list.data['results']])

        res_fb = self.client.get('/api/analytics/feedback/?timeframe=7d')
        self.assertEqual(res_fb.status_code, status.HTTP_200_OK)
        self.assertEqual(res_fb.data['clusters'], [])

        res_map = self.client.get('/api/map/countries/')
        self.assertEqual(res_map.status_code, status.HTTP_200_OK)
        in_row = next((r for r in res_map.data['results'] if r['code'] == 'IN'), None)
        self.assertIsNone(in_row)

    def test_daily_brief_snapshot_personalization_and_endpoints(self):
        from unittest.mock import patch
        from sumsaar.brief import generate_and_save_daily_brief

        c_global = StoryCluster.objects.create(title='Global Summit', status='developing')
        SynthesizedArticle.objects.create(
            cluster=c_global,
            headline='Global AI Safety Accord Signed',
            content='TL;DR: Major economies signed a binding safety pact.\n\nDetails follow.',
            topics=['AI & Tech'],
            countries=['US'],
            sources=['https://a.example/1', 'https://b.example/2', 'https://c.example/3', 'https://d.example/4'],
        )
        c_india = StoryCluster.objects.create(title='India Grid', status='developing')
        SynthesizedArticle.objects.create(
            cluster=c_india,
            headline='National Power Grid Expansion Cleared',
            content='TL;DR: New interstate transmission lines approved.\n\nDetails.',
            topics=['Infrastructure'],
            countries=['IN'],
            sources=['https://e.example/1', 'https://f.example/2'],
        )
        c_rejected = StoryCluster.objects.create(title='Lottery Spam', status='rejected')
        SynthesizedArticle.objects.create(
            cluster=c_rejected,
            headline='Daily Lottery Numbers',
            content='Lottery draw.',
            topics=['Lottery'],
            countries=['IN'],
            sources=['https://g.example/1', 'https://h.example/2'],
        )

        brief = generate_and_save_daily_brief(use_llm=False)
        self.assertEqual(brief.edition, 'rolling_24h')
        self.assertTrue(
            PipelineEvent.objects.filter(stage='daily_brief', outcome='ok').exists()
        )
        all_headlines = [it['headline'] for s in brief.sections for it in s['items']]
        self.assertIn('Global AI Safety Accord Signed', all_headlines)
        self.assertIn('National Power Grid Expansion Cleared', all_headlines)
        self.assertNotIn('Daily Lottery Numbers', all_headlines)

        # Guest with no cookie/IP header stays global (''), even if CF-IPCountry is present
        res_guest_global = self.client.get('/api/brief/', HTTP_CF_IPCOUNTRY='US')
        self.assertEqual(res_guest_global.status_code, status.HTTP_200_OK)
        self.assertEqual(res_guest_global.data['user_country'], '')

        # Guest with sumsaar_home_country cookie gets regional boost
        self.client.cookies['sumsaar_home_country'] = 'IN'
        res_guest_cookie = self.client.get('/api/brief/')
        self.assertEqual(res_guest_cookie.status_code, status.HTTP_200_OK)
        self.assertEqual(res_guest_cookie.data['user_country'], 'IN')
        self.client.cookies.pop('sumsaar_home_country', None)

        self.client.force_authenticate(user=self.reader)
        res_pref = self.client.put('/api/preferences/', {'home_country': 'IN'}, format='json')
        self.assertEqual(res_pref.status_code, status.HTTP_200_OK)
        self.assertEqual(res_pref.data['home_country'], 'IN')

        res_brief = self.client.get('/api/brief/')
        self.assertEqual(res_brief.status_code, status.HTTP_200_OK)
        self.assertEqual(res_brief.data['user_country'], 'IN')
        highlights = {h['headline']: h for h in res_brief.data['personalized_highlights']}
        self.assertIn('Global AI Safety Accord Signed', highlights)
        self.assertIn('National Power Grid Expansion Cleared', highlights)
        self.assertIn('Regional (IN)', highlights['National Power Grid Expansion Cleared']['relevance_reasons'])

        res_forbidden = self.client.post('/api/brief/refresh/')
        self.assertEqual(res_forbidden.status_code, status.HTTP_403_FORBIDDEN)

        self.client.force_authenticate(user=self.staff)
        with patch('chitrapat.tasks.generate_daily_brief_task.apply_async') as mock_apply:
            res_refresh = self.client.post('/api/brief/refresh/')
        self.assertEqual(res_refresh.status_code, status.HTTP_200_OK)
        mock_apply.assert_called_once_with(args=(), kwargs={}, priority=0)

    def test_inaccuracy_flag_submission_and_ops_resolution(self):
        # Guest and authenticated users can flag summary sections or timeline items
        self.client.force_authenticate(user=None)
        res_guest = self.client.post(
            f'/api/articles/{self.article.id}/flag/',
            {
                'target_type': 'summary',
                'target_index': 0,
                'target_excerpt': 'Rate was 5.0%.',
                'reason': 'Actually 5.25%',
            },
            format='json',
        )
        self.assertEqual(res_guest.status_code, status.HTTP_201_CREATED)
        flag_id = res_guest.data['id']

        self.client.force_authenticate(user=self.reader)
        res_reader = self.client.post(
            f'/api/articles/{self.article.id}/flag/',
            {
                'target_type': 'timeline',
                'target_index': 1,
                'target_excerpt': 'RBI met on Monday',
                'reason': 'Wrong date',
            },
            format='json',
        )
        self.assertEqual(res_reader.status_code, status.HTTP_201_CREATED)

        # Non-staff cannot resolve flags
        res_forbid = self.client.post(f'/api/flags/{flag_id}/resolved/')
        self.assertEqual(res_forbid.status_code, status.HTTP_403_FORBIDDEN)

        # Staff sees open flags in feedback analytics and can resolve them
        self.client.force_authenticate(user=self.staff)
        res_fb = self.client.get('/api/analytics/feedback/?timeframe=7d')
        self.assertEqual(res_fb.status_code, status.HTTP_200_OK)
        self.assertEqual(len(res_fb.data['flags']), 2)

        res_res = self.client.post(f'/api/flags/{flag_id}/resolved/')
        self.assertEqual(res_res.status_code, status.HTTP_200_OK)
        self.assertEqual(res_res.data['status'], 'resolved')

        res_fb_after = self.client.get('/api/analytics/feedback/?timeframe=7d')
        self.assertEqual(len(res_fb_after.data['flags']), 1)

    def test_pipeline_event_outcome_filter_and_single_batch_retry(self):
        from unittest.mock import patch

        r1 = RawArticle.objects.create(
            url='https://retry.example/1',
            source_type='rss',
            source_data={'title': 'Retry 1', 'content': 'Body 1'},
        )
        r2 = RawArticle.objects.create(
            url='https://retry.example/2',
            source_type='rss',
            source_data={'title': 'Retry 2', 'content': 'Body 2'},
        )
        ev1 = PipelineEvent.objects.create(
            stage='llm',
            outcome='error',
            error_code='InternalServerError',
            detail=f'RawArticle #{r1.id}: Error code: 502',
        )
        ev2 = PipelineEvent.objects.create(
            stage='llm',
            outcome='error',
            error_code='InternalServerError',
            detail=f'RawArticle #{r2.id}: Error code: 502',
        )
        PipelineEvent.objects.create(
            stage='llm',
            outcome='ok',
            detail=f'RawArticle #{r1.id}: ok',
        )

        self.client.force_authenticate(user=self.staff)
        res_err = self.client.get('/api/events/?outcome=error')
        self.assertEqual(res_err.status_code, status.HTTP_200_OK)
        self.assertEqual({row['id'] for row in res_err.data['results']}, {ev1.id, ev2.id})

        with patch('chitrapat.tasks.process_item_task.apply_async') as mock_apply:
            res_retry = self.client.post(
                '/api/events/retry/',
                {'event_ids': [ev1.id, ev2.id]},
                format='json',
            )
        self.assertEqual(res_retry.status_code, status.HTTP_200_OK)
        self.assertEqual(res_retry.data['queued'], 2)
        self.assertEqual(res_retry.data['priority'], 'immediate')
        self.assertEqual(mock_apply.call_count, 2)
        self.assertEqual(mock_apply.call_args.kwargs['priority'], 0)

        with patch('chitrapat.tasks.process_item_task.apply_async') as mock_apply_normal:
            res_normal = self.client.post(
                '/api/events/retry/',
                {'event_ids': [ev1.id], 'priority': 'normal'},
                format='json',
            )
        self.assertEqual(res_normal.status_code, status.HTTP_200_OK)
        self.assertEqual(res_normal.data['priority'], 'normal')
        self.assertEqual(mock_apply_normal.call_args.kwargs['priority'], 9)

    def test_downvote_without_prior_likes_does_not_seed_negative_interest_vector(self):
        UserProfile.objects.filter(user=self.reader).delete()
        ArticleVector.objects.update_or_create(
            article=self.article,
            defaults={'embedding_model': 'BAAI/bge-small-en-v1.5', 'embedding': [0.1] * 384},
        )
        self.client.force_authenticate(user=self.reader)
        res = self.client.post(
            f'/api/articles/{self.article.id}/interact/', {'interaction_type': 'downvote'}, format='json'
        )
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        prof = UserProfile.objects.get(user=self.reader)
        self.assertIsNone(prof.interest_vector)

    def test_suggested_muted_topics_inference_and_rectification(self):
        c1 = StoryCluster.objects.create(title='Lottery 1', status='developing')
        a1 = SynthesizedArticle.objects.create(
            cluster=c1, headline='Lottery Draw 1', content='Numbers.', topics=['Kerala', 'Lottery'], sources=[]
        )
        c2 = StoryCluster.objects.create(title='Lottery 2', status='developing')
        a2 = SynthesizedArticle.objects.create(
            cluster=c2, headline='Lottery Draw 2', content='Numbers.', topics=['Kerala', 'Lottery'], sources=[]
        )
        c3 = StoryCluster.objects.create(title='Kerala Bridge', status='developing')
        a3 = SynthesizedArticle.objects.create(
            cluster=c3, headline='Kerala Bridge Opens', content='Infra.', topics=['Kerala'], sources=[]
        )

        self.client.force_authenticate(user=self.reader)
        self.client.post(f'/api/articles/{a1.id}/interact/', {'interaction_type': 'downvote'}, format='json')
        self.client.post(f'/api/articles/{a2.id}/interact/', {'interaction_type': 'downvote'}, format='json')
        self.client.post(f'/api/articles/{a3.id}/interact/', {'interaction_type': 'like'}, format='json')

        res_prefs = self.client.get('/api/preferences/')
        self.assertEqual(res_prefs.status_code, status.HTTP_200_OK)
        suggested_names = [s['topic'] for s in res_prefs.data['suggested_muted_topics']]
        self.assertIn('Lottery', suggested_names)
        self.assertNotIn('Kerala', suggested_names)

        # User rectifies / dismisses Lottery from disliked suggestions
        res_dismiss = self.client.put(
            '/api/preferences/',
            {'ui_preferences': {'dismissed_muted_topics': ['Lottery']}},
            format='json',
        )
        self.assertEqual(res_dismiss.status_code, status.HTTP_200_OK)
        self.assertNotIn(
            'Lottery', [s['topic'] for s in res_dismiss.data['suggested_muted_topics']]
        )

    def test_compliance_narada_bot_robots_and_noai(self):
        from sumsaar.ingestion.compliance import (
            get_bot_user_agent,
            has_noai_directive,
            is_url_allowed_by_robots,
            _ROBOTS_CACHE,
        )

        self.assertIn('narada-bot/1.0', get_bot_user_agent())
        self.assertIn('sumsaar.com/bot', get_bot_user_agent())
        self.assertTrue(has_noai_directive(html='<meta name="robots" content="noai">'))
        self.assertTrue(has_noai_directive(headers={'X-Robots-Tag': 'noimageai'}))
        self.assertFalse(has_noai_directive(html='<meta name="robots" content="index,follow">'))

        _ROBOTS_CACHE.clear()
        robots_resp = MagicMock(
            status_code=200,
            text='User-agent: narada-bot\nDisallow: /private/\n',
        )
        with patch('sumsaar.ingestion.compliance.requests.get', return_value=robots_resp):
            self.assertFalse(is_url_allowed_by_robots('https://blocked.example.com/private/1'))
            self.assertTrue(is_url_allowed_by_robots('https://blocked.example.com/public/1'))

    def test_single_source_guardrail_keeps_facts_timeline_and_image_toggle(self):
        from sumsaar.runtime_config import invalidate_runtime_config_cache

        RuntimeConfig.objects.update_or_create(
            key='MIN_SOURCES_FOR_FULL_SYNTHESIS', defaults={'value': 2}
        )
        invalidate_runtime_config_cache()
        raw = RawArticle.objects.create(
            url='https://example.com/wire-1',
            source_type='rss',
            source_data={
                'title': 'Central Bank Holds Rates',
                'content': 'The central bank held interest rates steady at 5.25 percent on Tuesday.',
                'lead_image': 'https://img.example.com/bank.jpg',
            },
        )
        vec = [0.05] * 384
        with (
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.extract_entities', return_value=[('central bank', 'ORG')]),
            patch(
                'sumsaar.pipeline.FactExtractor.generate',
                return_value=FactExtractorOutput(
                    tldr='The central bank held interest rates steady at 5.25%.',
                    facts=[
                        FactItem(date='2026-12-29', entity='Policy Rate', value='5.25%')
                    ],
                ),
            ) as fact_mock,
            patch('sumsaar.pipeline.Summarizer.generate') as sum_mock,
        ):
            process_incoming_article(raw.id)

        fact_mock.assert_called_once()
        prompt_arg = fact_mock.call_args[0][0]
        self.assertIn('Published Date:', prompt_arg)
        sum_mock.assert_not_called()
        art = SynthesizedArticle.objects.get(headline='Central Bank Holds Rates')
        self.assertEqual(art.content, 'TL;DR: The central bank held interest rates steady at 5.25%.')
        self.assertEqual(len(art.facts_timeline), 1)
        self.assertEqual(art.facts_timeline[0]['value'], '5.25%')

        # ENABLE_SCRAPED_IMAGES=False suppresses lead_image in API response
        RuntimeConfig.objects.update_or_create(
            key='ENABLE_SCRAPED_IMAGES', defaults={'value': False}
        )
        invalidate_runtime_config_cache()
        res = self.client.get('/api/articles/')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        for item in res.data['results']:
            self.assertEqual(item['lead_image'], {})

    def test_country_map_stats_and_multi_country_filter(self):
        ClusterEntity.objects.create(cluster=self.cluster, entity='India', entity_type='GPE')
        ClusterEntity.objects.create(cluster=self.cluster, entity='New Delhi', entity_type='GPE')

        c2 = StoryCluster.objects.create(status='developing')
        a2 = SynthesizedArticle.objects.create(
            cluster=c2,
            headline='US and India Trade Talks',
            content='Talks held in Washington.',
            topics=['Finance'],
        )
        ClusterEntity.objects.create(cluster=c2, entity='USA', entity_type='GPE')
        ClusterEntity.objects.create(cluster=c2, entity='India', entity_type='GPE')

        c_merged = StoryCluster.objects.create(status='merged')
        SynthesizedArticle.objects.create(
            cluster=c_merged,
            headline='Merged Story',
            content='Ignored',
            topics=['World'],
        )
        ClusterEntity.objects.create(cluster=c_merged, entity='Bangladesh', entity_type='GPE')

        res_map = self.client.get('/api/map/countries/')
        self.assertEqual(res_map.status_code, status.HTTP_200_OK)
        by_code = {r['code']: r for r in res_map.data['results']}
        self.assertEqual(by_code['IN']['count'], 2)
        self.assertEqual(by_code['US']['count'], 1)
        self.assertNotIn('BD', by_code)

        # Any (OR): IN or US -> returns both self.article and a2
        res_any = self.client.get('/api/articles/?countries=IN,US&countries_mode=any')
        self.assertEqual(res_any.status_code, status.HTTP_200_OK)
        self.assertEqual(res_any.data['count'], 2)

        # All (AND): IN and US -> returns only a2
        res_all = self.client.get('/api/articles/?countries=IN,US&countries_mode=all')
        self.assertEqual(res_all.status_code, status.HTTP_200_OK)
        self.assertEqual(res_all.data['count'], 1)
        self.assertEqual(res_all.data['results'][0]['id'], a2.id)

    def test_normalize_facts_timeline_deduplicates_near_identical_paraphrases(self):
        facts = [
            {
                'entity': 'K. Jayakumar',
                'value': 'Appointed as TDB president in November 2025, after P.S. Prasanth stepped down following a probe in connection with the alleged theft of gold from the temple.',
                'timestamp': 'November 2025',
                'source': 'https://www.thehindu.com/story',
                'conflict_resolved': True,
            },
            {
                'entity': 'K. Jayakumar',
                'value': 'Appointed as TDB president in November 2025, after P.S. Prasanth stepped down following a probe into alleged gold theft.',
                'timestamp': 'November 2025',
                'source': '',
                'conflict_resolved': False,
            },
            {
                'entity': 'K. Jayakumar',
                'value': 'Appointed as TDB president in November 2025 after P.S. Prasanth stepped down following a probe into alleged gold theft.',
                'timestamp': 'November 2025',
                'source': '[4]',
                'conflict_resolved': False,
            },
            {
                'entity': 'K. Jayakumar',
                'value': 'Collapsed after experiencing uneasiness during shrine descent following Mandala Pooja.',
                'timestamp': 'Sunday night, December 27, 2026',
                'source': '',
                'conflict_resolved': False,
            },
            {
                'entity': 'K. Jayakumar',
                'value': 'Collapsed after experiencing uneasiness during shrine descent following the Mandala Pooja.',
                'timestamp': 'Sunday night, December 27, 2026',
                'source': '[6]',
                'conflict_resolved': False,
            },
            {
                'entity': 'P.C. Vishnunadh',
                'value': "Informed media about Jayakumar's death after midnight.",
                'timestamp': 'Sunday night, December 27, 2026',
                'source': '',
                'conflict_resolved': False,
            },
            {
                'entity': 'P.C. Vishnunadh',
                'value': 'Informed media about K Jayakumar\'s death after midnight.',
                'timestamp': 'Sunday night, December 27, 2026',
                'source': '[6]',
                'conflict_resolved': False,
            },
        ]
        result = normalize_facts_timeline(facts)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]['source'], 'https://www.thehindu.com/story')

        day_first = normalize_facts_timeline(
            [{'entity': 'UN Security Council', 'value': 'Emergency meeting on 29th December 2026.', 'timestamp': ''}]
        )
        self.assertEqual(day_first[0]['timestamp'], '29th December 2026')

    def test_primary_countries_from_llm_without_gpe_mentions(self):
        from sumsaar.runtime_config import invalidate_runtime_config_cache

        RuntimeConfig.objects.update_or_create(
            key='MIN_SOURCES_FOR_FULL_SYNTHESIS', defaults={'value': 2}
        )
        invalidate_runtime_config_cache()
        raw = RawArticle.objects.create(
            url='https://example.com/netanyahu-eisenkot',
            source_type='rss',
            source_data={
                'title': 'Netanyahu Meets Eisenkot Over Cabinet Policy',
                'content': 'Netanyahu and Eisenkot discussed security policy on Monday.',
                'date': '2026-12-29',
            },
        )
        vec = [0.09] * 384
        with (
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.extract_entities', return_value=[('netanyahu', 'PERSON'), ('eisenkot', 'PERSON')]),
            patch(
                'sumsaar.pipeline.FactExtractor.generate',
                return_value=FactExtractorOutput(
                    facts=[FactItem(date='2026-12-29', entity='Netanyahu', value='Met Eisenkot.')],
                    primary_countries=['Israel'],
                ),
            ),
        ):
            process_incoming_article(raw.id)

        art = SynthesizedArticle.objects.get(headline='Netanyahu Meets Eisenkot Over Cabinet Policy')
        self.assertEqual(art.countries, ['IL'])

        res_map = self.client.get('/api/map/countries/')
        self.assertEqual(res_map.status_code, status.HTTP_200_OK)
        by_code = {r['code']: r for r in res_map.data['results']}
        self.assertEqual(by_code['IL']['count'], 1)

        res_il = self.client.get('/api/articles/?countries=IL')
        self.assertEqual(res_il.status_code, status.HTTP_200_OK)
        self.assertEqual(res_il.data['count'], 1)
        self.assertEqual(res_il.data['results'][0]['id'], art.id)

    def test_timeline_reconciler_preserves_dated_facts_beyond_40(self):
        existing_dated = [
            {
                'entity': f'Dated Event {i}',
                'value': f'Milestone {i} occurred.',
                'timestamp': f'2026-12-0{i + 1}',
                'source': 'https://example.com/1',
                'conflict_resolved': False,
            }
            for i in range(5)
        ]
        existing_context = [
            {
                'entity': f'Context {i}',
                'value': f'Background detail {i}.',
                'timestamp': '',
                'source': 'https://example.com/1',
                'conflict_resolved': False,
            }
            for i in range(42)
        ]
        cluster = StoryCluster.objects.create(title='Large Story', status='developing')
        art = SynthesizedArticle.objects.create(
            cluster=cluster,
            headline='Large Story',
            content='Initial narrative.',
            sources=['https://example.com/1'],
            facts_timeline=existing_dated + existing_context,
        )
        vec = [0.11] * 384
        ArticleVector.objects.create(article=art, embedding=vec)

        raw = RawArticle.objects.create(
            url='https://example.com/2',
            source_type='rss',
            source_data={'title': 'Update', 'content': 'New event on Dec 28.', 'date': '2026-12-28'},
        )

        def echo_reconcile(prompt, schema_model=None):
            # Simulate reconciler returning only the facts it was actually passed + the new fact
            return FactExtractorOutput(
                facts=[
                    FactItem(entity='New Event', value='Occurred Dec 28.', timestamp='2026-12-28', source='https://example.com/2')
                ]
                + [
                    FactItem(**f)
                    for f in existing_dated
                    if f['entity'] in prompt
                ]
            )

        with (
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.verify_event_matches_batch', return_value=[(True, {'reason': 'ok'})]),
            patch(
                'sumsaar.pipeline.FactExtractor.generate',
                return_value=FactExtractorOutput(
                    facts=[FactItem(entity='New Event', value='Occurred Dec 28.', timestamp='2026-12-28')]
                ),
            ),
            patch('sumsaar.pipeline.TimelineReconciler.generate', side_effect=echo_reconcile),
            patch(
                'sumsaar.pipeline.StoryUpdater.generate',
                return_value=LLMArticle(title='Large Story', content='Updated narrative.'),
            ),
        ):
            process_incoming_article(raw.id)

        art.refresh_from_db()
        dated_entities = {f['entity'] for f in art.facts_timeline if f.get('timestamp')}
        for i in range(5):
            self.assertIn(f'Dated Event {i}', dated_entities)
        self.assertIn('New Event', dated_entities)

    def test_chunked_reconciler_routes_historical_facts_to_matching_chunk(self):
        from sumsaar.llm import TimelineReconciler
        from sumsaar.pipeline import _reconcile_facts_chunked

        # Create 20 facts (~430 chars each -> > 4000 chars per chunk -> 2019 and 2026 in separate chunks)
        old_facts = [
            {
                'entity': f'Old Event {i}',
                'value': 'Historical treaty milestone ' + ('x' * 280),
                'timestamp': f'2019-05-{i + 1:02d}',
                'source': 'https://example.com/old',
                'conflict_resolved': False,
            }
            for i in range(12)
        ]
        recent_facts = [
            {
                'entity': f'Recent Event {i}',
                'value': 'Recent summit update ' + ('y' * 220),
                'timestamp': f'2026-12-1{i}',
                'source': 'https://example.com/new',
                'conflict_resolved': False,
            }
            for i in range(8)
        ]
        existing = old_facts + recent_facts

        calls = []

        def fake_reconcile(prompt, schema_model=None):
            calls.append(prompt)
            return FactExtractorOutput(
                facts=[
                    FactItem(**f) for f in old_facts
                ]
                + [
                    FactItem(
                        entity='Unearthed 2019 Memo',
                        value='Signed on May 4, 2019.',
                        timestamp='2019-05-04',
                        source='https://example.com/archive',
                    )
                ]
            )

        reconciler = TimelineReconciler()
        reconciler.num_ctx = 1000  # budget = max(4000, 2000) = 4000 chars -> splits into 2 chunks
        with patch.object(reconciler, 'generate', side_effect=fake_reconcile):
            result = _reconcile_facts_chunked(
                existing_facts=existing,
                extracted_facts_list=[
                    {
                        'entity': 'Unearthed 2019 Memo',
                        'value': 'Signed on May 4, 2019.',
                        'timestamp': '2019-05-04',
                        'source': 'https://example.com/archive',
                        'conflict_resolved': False,
                    }
                ],
                raw_article_url='https://example.com/archive',
                source_num=3,
                reconciler=reconciler,
            )

        # Only the 2019 chunk should be sent to the LLM; the 2026 chunk stays untouched
        self.assertEqual(len(calls), 1)
        self.assertIn('Old Event 0', calls[0])
        self.assertNotIn('Recent Event 0', calls[0])
        entities = {f['entity'] for f in result}
        self.assertIn('Unearthed 2019 Memo', entities)
        self.assertIn('Recent Event 0', entities)

    def test_chunked_reconciler_iterates_across_five_year_splits(self):
        from sumsaar.llm import TimelineReconciler
        from sumsaar.pipeline import _reconcile_facts_chunked

        years = [2022, 2023, 2024, 2025, 2026]
        existing = []
        for yr in years:
            for i in range(8):
                existing.append(
                    {
                        'entity': f'Milestone {yr}-{i}',
                        'value': f'Year {yr} development ' + ('z' * 340),
                        'timestamp': f'{yr}-06-{i + 1:02d}',
                        'source': f'https://example.com/{yr}',
                        'conflict_resolved': False,
                    }
                )

        review_facts = [
            {
                'entity': f'Review Note {yr}',
                'value': f'Retrospective update for {yr}.',
                'timestamp': f'{yr}-06-15',
                'source': 'https://example.com/review',
                'conflict_resolved': False,
            }
            for yr in years
        ]

        seen_prompts = []

        def fake_reconcile(prompt, schema_model=None):
            seen_prompts.append(prompt)
            for yr in years:
                if f'Milestone {yr}-0' in prompt:
                    return FactExtractorOutput(
                        facts=[
                            FactItem(**f) for f in existing if f['timestamp'].startswith(str(yr))
                        ]
                        + [
                            FactItem(
                                entity=f'Review Note {yr}',
                                value=f'Retrospective update for {yr}.',
                                timestamp=f'{yr}-06-15',
                                source='https://example.com/review',
                            )
                        ]
                    )
            return FactExtractorOutput(facts=[])

        reconciler = TimelineReconciler()
        reconciler.num_ctx = 1000  # 4000-char budget -> each year (~4600 chars) sits in its own chunk
        with patch.object(reconciler, 'generate', side_effect=fake_reconcile):
            result = _reconcile_facts_chunked(
                existing_facts=existing,
                extracted_facts_list=review_facts,
                raw_article_url='https://example.com/review',
                source_num=5,
                reconciler=reconciler,
            )

        self.assertEqual(len(seen_prompts), 5)
        for idx, yr in enumerate(years):
            self.assertIn(f'Milestone {yr}-0', seen_prompts[idx])
            self.assertIn(f'Review Note {yr}', seen_prompts[idx])
        result_entities = {f['entity'] for f in result}
        for yr in years:
            self.assertIn(f'Review Note {yr}', result_entities)
            self.assertIn(f'Milestone {yr}-0', result_entities)

    def test_thematic_topic_expansion_matches_related_articles(self):
        c = StoryCluster.objects.create(title='AI Release', status='developing')
        art = SynthesizedArticle.objects.create(
            cluster=c,
            headline='OpenAI Unveils Next Reasoning Model',
            content='New semiconductor and AI advances.',
            topics=['Artificial Intelligence'],
        )
        res_topic = self.client.get('/api/articles/?topic=AI+%26+Tech')
        self.assertEqual(res_topic.status_code, status.HTTP_200_OK)
        self.assertEqual(res_topic.data['count'], 1)
        self.assertEqual(res_topic.data['results'][0]['id'], art.id)

        self.client.force_authenticate(user=self.reader)
        res_for_you = self.client.get('/api/articles/?topics=AI+%26+Tech&followed_only=1')
        self.assertEqual(res_for_you.status_code, status.HTTP_200_OK)
        self.assertEqual(res_for_you.data['count'], 1)
        self.assertEqual(res_for_you.data['results'][0]['id'], art.id)

    def test_llm_tldr_is_prepended_without_db_column(self):
        from sumsaar.pipeline import _build_single_source_snippet, _with_tldr

        combined = _with_tldr('Central bank held rates at 5.25%.', 'Full briefing body.')
        self.assertEqual(combined, 'TL;DR: Central bank held rates at 5.25%.\n\nFull briefing body.')
        self.assertEqual(_with_tldr('Ignored', combined), combined)

        fallback = _with_tldr('', '## Heading\nFirst sentence here. Second sentence here.')
        self.assertTrue(fallback.startswith('TL;DR: First sentence here.'))

        dirty = (
            '35 medicines fail quality tests - Edited byVivek Dubey - Published OnDec 29, 2026 | 07:54 IST '
            '- Last Updated OnDec 29, 2026 | 07:54 IST State and central regulators flagged essential drugs.'
        )
        cleaned = _build_single_source_snippet(dirty, title='35 medicines fail quality tests')
        self.assertTrue(cleaned.startswith('State and central regulators flagged essential drugs.'))
        self.assertNotIn('Edited by', cleaned)
        self.assertNotIn('Published On', cleaned)

    def test_tldr_generator_step_runs_when_primary_tldr_empty(self):
        from sumsaar.llm import TldrOutput

        RuntimeConfig.objects.update_or_create(
            key='MIN_SOURCES_FOR_FULL_SYNTHESIS', defaults={'value': 2}
        )
        raw = RawArticle.objects.create(
            url='https://example.com/hp-record',
            source_type='rss',
            source_data={
                'title': "HBO's Harry Potter series sets viewership record",
                'content': "Edited byVivek Dubey - Published OnDec 29, 2026 | 08:58 IST HBO's new series drew 20 million viewers.",
                'date': '2026-12-29',
            },
        )
        vec = [0.17] * 384
        with (
            patch('sumsaar.pipeline.embed_text', return_value=vec),
            patch('sumsaar.pipeline.extract_entities', return_value=[('hbo', 'ORG')]),
            patch(
                'sumsaar.pipeline.FactExtractor.generate',
                return_value=FactExtractorOutput(tldr='', facts=[]),
            ),
            patch(
                'sumsaar.pipeline.TldrGenerator.generate',
                return_value=TldrOutput(
                    tldr="HBO's Harry Potter series set a network record with 20 million viewers."
                ),
            ) as tldr_mock,
        ):
            process_incoming_article(raw.id)

        tldr_mock.assert_called_once()
        art = SynthesizedArticle.objects.get(
            headline="HBO's Harry Potter series sets viewership record"
        )
        self.assertEqual(
            art.content,
            "TL;DR: HBO's Harry Potter series set a network record with 20 million viewers.",
        )
        self.assertTrue(
            PipelineEvent.objects.filter(stage='tldr', outcome='ok').exists()
        )

