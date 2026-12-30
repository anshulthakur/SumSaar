import csv
import os

from django.core.management.base import BaseCommand
from django_celery_beat.models import CrontabSchedule, PeriodicTask

from chitrapat.models import DataSource, RuntimeConfig
from sumsaar.settings import PROJECT_DIRS, RAW_ARTICLE_RETENTION_DAYS


class Command(BaseCommand):
    help = 'Seed DB DataSources from runtime CSVs, RuntimeConfig defaults, and disabled Beat schedules.'

    def handle(self, *args, **options):
        runtime_dir = PROJECT_DIRS.get('runtime')
        feeds_csv = os.path.join(runtime_dir, 'feeds.csv')
        blacklist_csv = os.path.join(runtime_dir, 'feeds_blacklist.csv')

        blacklisted_substrings = []
        if os.path.exists(blacklist_csv):
            with open(blacklist_csv, 'r', encoding='utf-8') as fd:
                for row in csv.DictReader(fd):
                    sub = (row.get('substring') or '').strip()
                    if sub:
                        blacklisted_substrings.append(sub)

        created_sources = 0
        if os.path.exists(feeds_csv):
            with open(feeds_csv, 'r', encoding='utf-8') as fd:
                for row in csv.DictReader(fd):
                    url = (row.get('link') or '').strip()
                    if not url:
                        continue
                    is_blacklisted = any(sub in url for sub in blacklisted_substrings)
                    _, created = DataSource.objects.get_or_create(
                        url=url,
                        defaults={
                            'name': url.split('/')[2] if '://' in url else url[:60],
                            'source_type': 'rss',
                            'is_active': not is_blacklisted,
                            'is_blacklisted': is_blacklisted,
                            'rate_limit_rpm': 30,
                            'config': {'feed_type': row.get('feed_type', 'story')},
                        },
                    )
                    if created:
                        created_sources += 1

        RuntimeConfig.objects.get_or_create(
            key='RAW_ARTICLE_RETENTION_DAYS',
            defaults={'value': RAW_ARTICLE_RETENTION_DAYS},
        )

        # Seed Celery Beat schedules DISABLED by default for safe dev control
        schedules = [
            ('fetch_articles_every_15m', 'chitrapat.tasks.fetch_articles_task', '*/15', '*', '*', '*', '*', 'ingestion'),
            ('resynthesize_developing_6h', 'chitrapat.tasks.resynthesize_developing_clusters', '0', '*/6', '*', '*', '*', 'llm'),
            ('compact_developing_clusters_2h', 'chitrapat.tasks.compact_developing_clusters', '0', '*/2', '*', '*', '*', 'llm'),
            ('generate_daily_brief_4h', 'chitrapat.tasks.generate_daily_brief_task', '0', '*/4', '*', '*', '*', 'llm'),
            ('archive_expired_raw_daily', 'chitrapat.tasks.archive_expired_raw_articles', '0', '2', '*', '*', '*', 'ingestion'),
        ]
        created_tasks = 0
        for name, task, m, h, dom, moy, dow, queue in schedules:
            cron, _ = CrontabSchedule.objects.get_or_create(
                minute=m,
                hour=h,
                day_of_month=dom,
                month_of_year=moy,
                day_of_week=dow,
            )
            _, created = PeriodicTask.objects.get_or_create(
                name=name,
                defaults={
                    'task': task,
                    'crontab': cron,
                    'queue': queue,
                    'enabled': False,
                },
            )
            if created:
                created_tasks += 1

        self.stdout.write(
            self.style.SUCCESS(
                f'Seeded {created_sources} DataSources and {created_tasks} disabled PeriodicTasks.'
            )
        )
