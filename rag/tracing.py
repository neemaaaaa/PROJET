"""Observabilité avec Langfuse. Optionnelle : sans clés LANGFUSE_*, l'application marche pareil
et rien n'est envoyé. Les clés sont lues à l'appel (pas à l'import) pour que les Secrets
Streamlit, chargés après les imports, soient pris en compte."""
import os
from contextlib import nullcontext
from functools import wraps


def enabled():
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def observe(name, as_type="span"):
    """Décorateur : chaque appel de la fonction devient une étape (span) de la trace,
    avec sa durée. as_type : span, generation, retriever…
    Entrées et sorties ne sont PAS capturées automatiquement : Langfuse sérialiserait tous les
    arguments, y compris retriever et llm (modèle d'embedding, clients…) → +3 à 5 s par question,
    mesuré. Chaque fonction envoie elle-même ce qui est utile avec log_step(input=..., output=...)."""
    def decorator(fn):
        traced = []
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            if not traced:
                from langfuse import observe as langfuse_observe
                traced.append(langfuse_observe(name=name, as_type=as_type, capture_input=False, capture_output=False)(fn))
            return traced[0](*args, **kwargs)
        return wrapper
    return decorator


def log_step(**fields):
    """Complète l'étape en cours : input=, output=, metadata=, level='WARNING'…"""
    if enabled():
        from langfuse import get_client
        get_client().update_current_span(**fields)


def log_generation(model, usage, **fields):
    """Complète l'appel LLM en cours : modèle et tokens (pour suivre la consommation)."""
    if enabled():
        from langfuse import get_client
        get_client().update_current_generation(model=model, usage_details={
            "input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0)}, **fields)


def conversation(session_id, version=None, tags=None):
    """À placer autour d'un tour : relie toutes les traces d'une même conversation (Sessions)."""
    if not enabled():
        return nullcontext()
    from langfuse import propagate_attributes
    return propagate_attributes(session_id=session_id, version=version, tags=tags)


def current_trace_url():
    if not enabled():
        return None
    from langfuse import get_client
    client = get_client()
    trace_id = client.get_current_trace_id()
    return client.get_trace_url(trace_id=trace_id) if trace_id else None


def flush():
    if enabled():
        from langfuse import get_client
        get_client().flush()
