from pathlib import Path

from face_alg.registry import FaceRegistry


def test_registry_enroll_search_delete(tmp_path: Path):
    db = tmp_path / "registry.json"
    registry = FaceRegistry(path=db)

    pid, version = registry.enroll(name="alice", images=["img_a", "img_b"], meta={"team": "qa"})
    assert pid
    assert version == 1

    emb = registry._build_embedding(["img_a", "img_b"])
    top = registry.search(emb, top_k=1)
    assert top
    assert top[0]["person_id"] == pid

    assert registry.delete(pid) is True
    assert registry.delete(pid) is False
