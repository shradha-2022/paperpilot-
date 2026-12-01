"""Unit tests for Phase 9 Offline Demo Mode and UI theme assets."""

from pathlib import Path
import chromadb
from core.demo import load_demo_workspace


def test_styles_css_exists():
    ui_dir = Path(__file__).resolve().parent.parent / "ui"
    css_file = ui_dir / "styles.css"
    assert css_file.exists()
    assert ".pp-stat-card" in css_file.read_text(encoding="utf-8")
    assert (ui_dir / "bot_avatar.svg").exists()


def test_load_demo_workspace_offline(monkeypatch, tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    col = client.get_or_create_collection("test_demo", metadata={"hnsw:space": "cosine"})

    monkeypatch.setattr(
        "core.demo.get_embedding_model",
        lambda: (_ for _ in ()).throw(RuntimeError("Offline")),
    )

    bundle = load_demo_workspace(collection=col)
    assert len(bundle["papers"]) == 3
    assert col.count() == 5
    assert "arxiv:2408.10343" in bundle["reviews"]
    assert len(bundle["compare_df"]) == 3
    assert len(bundle["chat_messages"]) == 2