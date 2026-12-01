"""Test GPU backend (model giả) + client chạy thật, nối với nhau qua HTTP giả lập (không mạng)."""
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from demo.backend.server import build_mock_engine, create_app  # noqa: E402
from demo.core.live import LiveClient, LiveError  # noqa: E402

TOKEN = "secret"
PASSAGES = [{"chunk_id": f"c{i}", "title": f"Bird {i}", "text": f"Robins are birds number {i}.", "score": 1.0 / i,
             "rank": i, "rrf_score": 0.1} for i in range(1, 6)]


@pytest.fixture(scope="module")
def engine():
    return build_mock_engine()


@pytest.fixture()
def backend(engine):
    return TestClient(create_app(engine, TOKEN, {"mock": True}))


def image_file(tmp_path):
    path = tmp_path / "bird.png"
    Image.new("RGB", (32, 24), (120, 30, 30)).save(path)
    return path


def make_transport(backend, reranker=True, calls=None):
    """Giả lập mạng: host "gpu" -> backend FastAPI thật (model giả); host "ret" -> Retrieval giả."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "gpu":
            r = backend.request(request.method, request.url.path, headers=dict(request.headers),
                                content=request.content)
            return httpx.Response(r.status_code, content=r.content, headers={"content-type": "application/json"})
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "reranker": {"model": "x"} if reranker else None})
        body = json.loads(request.content)
        if calls is not None:
            calls.append(body)
        assert len(body["query_vector"]) == 1024 and body["top_k_retrieval"] == 50
        return httpx.Response(200, json={"passages": PASSAGES, "timings_ms": {}})
    return httpx.MockTransport(handler)


def test_engine_answer_matches_ranking(engine):
    """Đáp án engine chọn phải là ứng viên xếp đầu theo scoring.rank_candidates."""
    from demo.core.scoring import rank_candidates

    img = Image.new("RGB", (16, 16))
    ctx = {"adv1": PASSAGES[:2], "adv2": PASSAGES[:2]}
    out = engine.answer(img, "What kind of bird is this?", ctx)
    assert out["candidates"] and out["chosen"] == rank_candidates(out["candidates"])[0]["answer"]
    assert set(out["anchors"]) == {"adv1", "adv2"}
    assert all("noctx" in c and "ctx_adv2" in c for c in out["candidates"])
    # Không có đoạn văn: không có đáp án neo, điểm có-context = điểm không-context
    bare = engine.answer(img, "What kind of bird is this?", {})
    assert bare["anchors"] == {} and all(c["ctx_adv2"] == c["noctx"] for c in bare["candidates"])


def test_backend_token_and_validation(backend, tmp_path):
    files = {"image": ("a.png", image_file(tmp_path).read_bytes(), "image/png")}
    assert backend.get("/health").json()["status"] == "ok"
    assert backend.post("/hyde", files=files, data={"question": "q"}).status_code == 401
    h = {"X-Demo-Token": TOKEN}
    r = backend.post("/hyde", files=files, data={"question": "What bird?"}, headers=h)
    assert r.status_code == 200 and len(r.json()["query_vector"]) == 1024
    bad = backend.post("/answer", files=files, data={"question": "q", "contexts": "[1]"}, headers=h)
    assert bad.status_code == 422
    not_img = {"image": ("a.png", b"not an image", "image/png")}
    assert backend.post("/hyde", files=not_img, data={"question": "q"}, headers=h).status_code == 422


def test_live_end_to_end(backend, tmp_path):
    calls = []
    client = LiveClient("http://gpu", "http://ret", TOKEN, transport=make_transport(backend, True, calls))
    steps = []
    res = client.run(image_file(tmp_path), "What kind of bird is this?", steps.append)
    assert len(steps) == 3
    assert [c["rerank"] for c in calls] == [False, True]          # adv1 rồi adv2
    assert res["ranked"][0]["answer"] == res["answer"]["chosen"]
    assert "query_vector" not in res["hyde"] and res["hyde"]["vector_dim"] == 1024
    assert res["notes"] == [] and res["passages"]["adv2"][0]["title"] == "Bird 1"
    assert {"hyde", "retrieval", "answer"} <= set(res["timings"])


def test_live_without_reranker_warns(backend, tmp_path):
    calls = []
    client = LiveClient("http://gpu", "http://ret", TOKEN, transport=make_transport(backend, False, calls))
    res = client.run(image_file(tmp_path), "What kind of bird is this?")
    assert [c["rerank"] for c in calls] == [False]
    assert res["notes"] and "reranker" in res["notes"][0]


def test_live_errors(backend, tmp_path):
    client = LiveClient("http://gpu", "http://ret", "wrong", transport=make_transport(backend))
    with pytest.raises(LiveError, match="mã truy cập"):
        client.run(image_file(tmp_path), "What bird?")
    with pytest.raises(LiveError, match="câu hỏi"):
        client.run(image_file(tmp_path), "  ")

    def down(request):
        raise httpx.ConnectError("down")
    off = LiveClient("http://gpu", "http://ret", TOKEN, transport=httpx.MockTransport(down))
    assert "error" in off.health()["backend"] and "error" in off.health()["retrieval"]
    with pytest.raises(LiveError, match="GPU backend"):
        off.run(image_file(tmp_path), "What bird?")
