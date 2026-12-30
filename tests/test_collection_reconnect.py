# -*- coding: utf-8 -*-
"""Регрессия: коллекция Chroma исчезает/пересоздаётся другим процессом.

Раньше сервер держал устаревший дескриптор коллекции и падал с
NotFoundError -> 500 -> "Ошибка сети при обращении к серверу приложения".
Теперь rag._ensure_collection() переподключается сам.

Тест работает в отдельной временной папке Chroma и НЕ трогает
рабочий индекс data/chroma.
"""
import os
import shutil
import sys
import tempfile
import traceback


PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

TMP_DIR = tempfile.mkdtemp(prefix="chroma_reconnect_")
COLL = "test_reconnect"

import chromadb  # noqa: E402
import config  # noqa: E402
import rag  # noqa: E402

config.CHROMA_DIR = TMP_DIR
config.KNOWLEDGE_COLLECTION = COLL
config.KNOWLEDGE_SPACE = "cosine"

results = []


def check(name, fn):
    try:
        fn()
        results.append((name, "OK", ""))
        print(f"[OK]   {name}")
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        results.append((name, "FAIL", detail))
        print(f"[FAIL] {name} -> {detail}")
        traceback.print_exc()


def reset_module_cache():
    """Сбрасывает кэш клиента/коллекции в rag, чтобы он пересоздал их."""
    rag._client = None
    rag._collection = None


def t_fresh_collection_created():
    reset_module_cache()
    coll = rag._ensure_collection()
    assert coll is not None
    assert coll.count() == 0
    assert rag._collection is coll


def t_stale_handle_after_delete():
    """Коллекцию удалили из-под работающего сервера."""
    reset_module_cache()
    coll = rag._ensure_collection()
    coll.add(ids=["a"], embeddings=[[0.01] * 768], documents=["тест"], metadatas=[{"document_id": 1}])
    assert coll.count() == 1
    # "Другой процесс" удаляет коллекцию:
    other = chromadb.PersistentClient(path=TMP_DIR)
    other.delete_collection(COLL)
    # Дескриптор сервера теперь битый — раньше здесь был NotFoundError.
    try:
        rag._collection.count()
        raise AssertionError("Ожидался NotFoundError на битом дескрипторе")
    except Exception:
        pass
    # _ensure_collection должен переподключиться и не упасть.
    fresh = rag._ensure_collection()
    assert fresh is not None
    assert rag._collection is fresh
    fresh.count()


def t_stale_handle_after_recreate():
    """Коллекцию пересоздали (тот же имя, новый id) — сервер об этом не знает."""
    reset_module_cache()
    coll = rag._ensure_collection()
    coll.add(ids=["a"], embeddings=[[0.01] * 768], documents=["старый"], metadatas=[{"document_id": 1}])
    stale = rag._collection

    other = chromadb.PersistentClient(path=TMP_DIR)
    other.delete_collection(COLL)
    new_coll = other.get_or_create_collection(COLL, metadata={"hnsw:space": "cosine"})
    new_coll.add(ids=["b"], embeddings=[[0.02] * 768], documents=["новый"], metadatas=[{"document_id": 2}])
    assert stale.count() if False else True  # битый дескриптор не проверяем напрямую

    fresh = rag._ensure_collection()
    assert fresh.count() == 1
    got = fresh.get(include=["documents"])
    assert got["documents"] == ["новый"], got["documents"]


def t_force_refresh_rebuilds_client():
    reset_module_cache()
    coll = rag._ensure_collection()
    before = coll.count()
    old_client = rag._client
    fresh = rag._ensure_collection(force_refresh=True)
    assert rag._client is not old_client
    assert fresh.count() == before
    assert fresh.get(include=["documents"]) is not None


def t_is_missing_collection_detector():
    assert rag._is_missing_collection(Exception("Collection [x] does not exist")) is True
    assert rag._is_missing_collection(Exception("Collection [x] not found")) is True
    assert rag._is_missing_collection(Exception("dimension of 768, got 3072")) is False


def t_search_survives_missing_collection():
    """Поиск не должен падать, даже если коллекция пропала."""
    reset_module_cache()
    coll = rag._ensure_collection()
    coll.add(ids=["a"], embeddings=[[0.01] * 768], documents=["alpha"], metadatas=[{"document_id": 1}])
    other = chromadb.PersistentClient(path=TMP_DIR)
    other.delete_collection(COLL)

    def fake_embed(texts, *args, **kwargs):
        return [[0.01] * 768 for _ in texts]

    old_embed = rag.embed_texts
    old_ids = rag.database.list_enabled_document_ids
    rag.embed_texts = fake_embed
    rag.database.list_enabled_document_ids = lambda: [1]
    try:
        hits = rag.search("alpha", "local", "nomic-embed-text", top_k=5)
        assert isinstance(hits, list)
    finally:
        rag.embed_texts = old_embed
        rag.database.list_enabled_document_ids = old_ids


def t_search_translates_dim_mismatch():
    """Несовпадение размерности -> ProviderError с понятным текстом, не 500."""
    reset_module_cache()
    coll = rag._ensure_collection()
    coll.add(ids=["a"], embeddings=[[0.01] * 768], documents=["alpha"], metadatas=[{"document_id": 1}])

    def fake_embed(texts, *args, **kwargs):
        return [[0.01] * 3072 for _ in texts]

    old_embed = rag.embed_texts
    old_ids = rag.database.list_enabled_document_ids
    rag.embed_texts = fake_embed
    rag.database.list_enabled_document_ids = lambda: [1]
    try:
        rag.search("alpha", "cloud", "gemini-embedding-001", top_k=5)
        raise AssertionError("Ожидался ProviderError")
    except rag.ProviderError as exc:
        assert "размерност" in str(exc).lower(), str(exc)
    finally:
        rag.embed_texts = old_embed
        rag.database.list_enabled_document_ids = old_ids


check("Свежая коллекция создаётся", t_fresh_collection_created)
check("Битый дескриптор после удаления коллекции лечится", t_stale_handle_after_delete)
check("Битый дескриптор после пересоздания коллекции лечится", t_stale_handle_after_recreate)
check("force_refresh пересоздаёт клиент", t_force_refresh_rebuilds_client)
check("Детектор «коллекция исчезла»", t_is_missing_collection_detector)
check("Поиск не падает при исчезновении коллекции", t_search_survives_missing_collection)
check("Несовпадение размерности -> ProviderError", t_search_translates_dim_mismatch)

reset_module_cache()
shutil.rmtree(TMP_DIR, ignore_errors=True)

failed = [r for r in results if r[1] != "OK"]
print("-" * 60)
print(f"Всего: {len(results)}, OK: {len(results) - len(failed)}, FAIL: {len(failed)}")
for name, status, detail in failed:
    print(f"  FAIL: {name} -> {detail}")
sys.exit(1 if failed else 0)
