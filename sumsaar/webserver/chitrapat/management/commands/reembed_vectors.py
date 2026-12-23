from django.core.management.base import BaseCommand

from chitrapat.models import ArticleVector
from sumsaar.nlp import embed_text
from sumsaar.settings import EMBEDDING_MODEL


class Command(BaseCommand):
    help = 'Re-embed existing ArticleVector rows using the configured EMBEDDING_MODEL.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--force',
            action='store_true',
            help='Re-embed all rows even if embedding_model already matches.',
        )

    def handle(self, *args, **options):
        qs = ArticleVector.objects.select_related('article')
        if not options['force']:
            qs = qs.exclude(embedding_model=EMBEDDING_MODEL)

        total = qs.count()
        if total == 0:
            self.stdout.write(
                self.style.SUCCESS(
                    f'All ArticleVector rows already use {EMBEDDING_MODEL}.'
                )
            )
            return

        for idx, vec in enumerate(qs.iterator(), start=1):
            text = f'{vec.article.headline}\n{vec.article.content}'
            vec.embedding = embed_text(text)
            vec.embedding_model = EMBEDDING_MODEL
            vec.save(update_fields=['embedding', 'embedding_model'])
            self.stdout.write(f'[{idx}/{total}] Re-embedded article #{vec.article_id}')

        self.stdout.write(
            self.style.SUCCESS(f'Re-embedded {total} vectors with {EMBEDDING_MODEL}.')
        )
