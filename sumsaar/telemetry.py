from contextlib import contextmanager
import logging
import os
import threading

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()
_initialized = False
_tracer = None


def init_llm_telemetry(service_name: str = 'sumsaar-pipeline') -> bool:
    """
    Lazily initialize OpenTelemetry + OpenInference OpenAI instrumentation
    when OTEL_EXPORTER_OTLP_ENDPOINT is configured. No-op with zero overhead otherwise.
    """
    global _initialized, _tracer
    endpoint = (os.getenv('OTEL_EXPORTER_OTLP_ENDPOINT') or '').strip()
    if not endpoint:
        return False

    with _init_lock:
        if _initialized:
            return True
        try:
            from openinference.instrumentation.openai import OpenAIInstrumentor
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            provider = TracerProvider(resource=Resource.create({'service.name': service_name}))
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
            trace.set_tracer_provider(provider)
            OpenAIInstrumentor().instrument(tracer_provider=provider)
            _tracer = trace.get_tracer(service_name)
            _initialized = True
            logger.info('Initialized OpenTelemetry LLM tracing -> %s', endpoint)
            return True
        except Exception as exc:
            logger.warning('OpenTelemetry initialization skipped: %s', exc)
            _initialized = True
            return False


@contextmanager
def trace_span(name: str, attributes: dict | None = None):
    """Wrap a pipeline stage in an OTel span when telemetry is enabled; no-op otherwise."""
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, v)
        yield span
