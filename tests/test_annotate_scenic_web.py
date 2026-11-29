from __future__ import annotations

import ast
import http.client
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.annotation.annotate_scenic_web import (
    DEFAULT_COLUMNS,
    UNUSABLE_REASONS,
    AnnotatorConfig,
    AnnotatorState,
    ApiError,
    PathPolicy,
    _safe_image_path,
    _sample_stratified,
    make_handler,
    parse_args,
)


def fixture_state(tmp_path: Path) -> AnnotatorState:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "tile.png").write_bytes(b"png")
    labels = raw / "labels.csv"
    labels.write_text(
        "image_path,region,selection_reason\ntile.png,west,disagreement\n"
    )
    policy = PathPolicy(project_root=tmp_path, local_roots=(tmp_path,))
    return AnnotatorState(
        AnnotatorConfig(
            labels_csv=str(labels),
            raw_dir=str(raw),
            annotations_csv=str(raw / "labels_human.csv"),
            annotator_id="alice",
        ),
        path_policy=policy,
    )


def test_cli_defaults_loopback_and_remote_requires_opt_in() -> None:
    assert parse_args([]).host == "127.0.0.1"
    with pytest.raises(SystemExit):
        parse_args(["--host", "0.0.0.0"])
    with pytest.raises(SystemExit):
        parse_args(["--host", "0.0.0.0", "--allow-remote"])
    with pytest.raises(SystemExit):
        parse_args(
            ["--host", "0.0.0.0", "--allow-remote", "--session-token", "secret123"]
        )
    parsed = parse_args(
        [
            "--host",
            "0.0.0.0",
            "--allow-remote",
            "--session-token",
            "secret123",
            "--tls-cert",
            "server.crt",
            "--tls-key",
            "server.key",
        ]
    )
    assert parsed.allow_remote is True
    assert parsed.session_token == "secret123"


def test_paths_and_image_paths_fail_closed(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    with pytest.raises(Exception):
        state.path_policy.resolve_local("/etc/passwd", kind="labels_csv")
    with pytest.raises(Exception):
        _safe_image_path("../secret")
    with pytest.raises(Exception):
        _safe_image_path("s3://bucket/key")


def test_load_save_revisit_and_resume(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    loaded = state.load_batch({})
    assert loaded["batch_size"] == 1
    saved = state.save_annotation(
        {
            "image_path": "tile.png",
            "scenic_human": 8,
            "confidence": "high",
            "notes": "clear",
        }
    )
    assert saved["record"]["annotator_id"] == "alice"
    assert state.get_annotation("tile.png")["record"]["scenic_human"] == 8
    resumed = state.load_batch({})
    assert resumed["progress"]["completed"] == 1
    summary = state.summary()
    assert summary["confidence"]["high"] == 1
    assert summary["coverage"] == {"west": {"completed": 1, "total": 1}}
    assert Path(state.progress_path).exists()
    assert (
        list(
            __import__("pandas").read_csv(tmp_path / "raw" / "labels_human.csv").columns
        )
        == DEFAULT_COLUMNS
    )


def test_server_identity_cannot_be_impersonated(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    state.load_batch({})
    with pytest.raises(Exception):
        state.save_annotation(
            {"image_path": "tile.png", "scenic_human": 4, "annotator_id": "mallory"}
        )


def test_concurrent_upserts_retain_unrelated_rows(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    raw = tmp_path / "raw"
    (raw / "other.png").write_bytes(b"png")
    (raw / "labels.csv").write_text(
        "image_path,region\ntile.png,west\nother.png,south\n"
    )
    state.load_batch({})
    # Both requests target different identities and therefore must survive the merge.
    errors: list[Exception] = []

    def save(path: str) -> None:
        try:
            state.save_annotation({"image_path": path, "scenic_human": 5})
        except Exception as exc:  # pragma: no cover - assertion below reports it
            errors.append(exc)

    threads = [
        threading.Thread(target=save, args=(path,))
        for path in ("tile.png", "other.png")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert len(__import__("pandas").read_csv(raw / "labels_human.csv")) == 2


def test_summary_reports_defined_overlap_consistency(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    state.load_batch({})
    annotations = tmp_path / "raw" / "labels_human.csv"
    annotations.write_text(
        "image_path,scenic_human,confidence,skip,annotator_id,timestamp,notes\n"
        "tile.png,7,high,False,alice,2026-01-01T00:00:00Z,\n"
        "tile.png,8,medium,False,bob,2026-01-01T00:01:00Z,\n"
    )

    summary = state.summary()

    assert summary["overlap_consistency"] == {
        "tiles_with_overlap": 1,
        "within_one_point_fraction": 1.0,
        "definition": "fraction of multi-annotator tiles with score range <= 1",
    }


def test_blind_qa_overlap_is_exposed_without_restoring_prior_answer(
    tmp_path: Path,
) -> None:
    state = fixture_state(tmp_path)
    state.load_batch({})
    state.save_annotation(
        {
            "image_path": "tile.png",
            "scenic_human": 5,
            "confidence": "high",
            "skip": False,
            "notes": "earlier answer",
        }
    )
    batch_csv = tmp_path / "qa_batch.csv"
    batch_csv.write_text(
        "image_path,is_qa_overlap,selection_reason\ntile.png,True,qa\n"
    )

    loaded = state.load_batch({"batch_csv": str(batch_csv)})
    assert loaded["batch"][0]["is_qa_overlap"] is True
    assert state.get_annotation("tile.png") == {
        "found": False,
        "image_path": "tile.png",
    }


def test_remote_session_bootstrap_and_authenticated_access(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    session_token = "secret_session_token_12345"
    handler_class = make_handler(state, remote=True, session_token=session_token)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class)
    host, port = server.server_address
    server_thread = threading.Thread(target=server.serve_forever)
    server_thread.daemon = True
    server_thread.start()
    try:
        url_base = f"http://{host}:{port}"

        # 1. Access protected route without cookie -> 401 Unauthorized
        req_unauth = urllib.request.Request(f"{url_base}/api/state")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_unauth)
        assert exc_info.value.code == 401

        # 2. Bootstrap session without proof -> 401 Unauthorized
        req_no_proof = urllib.request.Request(f"{url_base}/api/session")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_no_proof)
        assert exc_info.value.code == 401

        # 3. Bootstrap session with wrong bearer proof -> 401 Unauthorized
        req_wrong_proof = urllib.request.Request(
            f"{url_base}/api/session",
            headers={"Authorization": "Bearer wrong_token"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_wrong_proof)
        assert exc_info.value.code == 401

        # 4. Bootstrap session with correct bearer proof -> 200 OK & Set-Cookie
        req_bootstrap = urllib.request.Request(
            f"{url_base}/api/session",
            headers={"Authorization": f"Bearer {session_token}"},
        )
        with urllib.request.urlopen(req_bootstrap) as resp:
            assert resp.status == 200
            cookie_header = resp.headers.get("Set-Cookie")
            assert cookie_header is not None
            assert "scenic_session=secret_session_token_12345" in cookie_header
            assert "HttpOnly" in cookie_header
            assert "SameSite=Strict" in cookie_header
            assert "Secure" in cookie_header
            body = resp.read().decode("utf-8")
            assert "secret_session_token_12345" not in body

        # 5. Access protected route with cookie -> 200 OK
        req_auth = urllib.request.Request(
            f"{url_base}/api/state",
            headers={"Cookie": f"scenic_session={session_token}"},
        )
        with urllib.request.urlopen(req_auth) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["schema_version"] == 1
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()


def test_strict_annotations_csv_schema_validation(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    annotations_file = tmp_path / "raw" / "labels_human.csv"
    # Write CSV missing required column 'confidence'
    annotations_file.write_text(
        "image_path,scenic_human,skip,annotator_id,timestamp,notes\ntile.png,5,False,alice,2026-01-01T00:00:00Z,note\n"
    )
    with pytest.raises(ApiError) as exc_info:
        state.load_batch({})
    assert exc_info.value.code == "invalid_annotations_schema"

    annotations_file.write_text(
        "image_path,scenic_human,confidence,skip,annotator_id,timestamp,notes\ntile.png,5,high,False,alice,2026-01-01T00:00:00Z,note\n"
    )
    state.load_batch({})

    # Write CSV with extra column
    annotations_file.write_text(
        "image_path,scenic_human,confidence,skip,annotator_id,timestamp,notes,extra\ntile.png,5,high,False,alice,2026-01-01T00:00:00Z,note,extra_val\n"
    )
    with pytest.raises(ApiError) as exc_info:
        state.get_annotation("tile.png")
    assert exc_info.value.code == "invalid_annotations_schema"

    # Write valid 7-column header CSV
    annotations_file.write_text(
        "image_path,scenic_human,confidence,skip,annotator_id,timestamp,notes\ntile.png,5,high,False,alice,2026-01-01T00:00:00Z,note\n"
    )
    res = state.get_annotation("tile.png")
    assert res["found"] is True
    assert res["record"]["notes"] == "note"


@pytest.mark.parametrize(
    ("reason", "notes", "error_code"),
    [
        (None, "", "unusable_reason_required"),
        ("", "", "unusable_reason_required"),
        (None, "[unusable: missing_imagery]", "unusable_reason_required"),
        ("unsupported", "", "invalid_unusable_reason"),
        ("missing_imagery, duplicate", "", "invalid_unusable_reason"),
        ("missing_imagery", "duplicate", "invalid_unusable_reason"),
        (
            "missing_imagery",
            "[unusable: missing_imagery] duplicate",
            "invalid_unusable_reason",
        ),
    ],
)
def test_save_rejects_invalid_skips_before_any_persistence(
    tmp_path: Path,
    reason: str | None,
    notes: str,
    error_code: str,
) -> None:
    state = fixture_state(tmp_path)
    state.load_batch({})
    state.save_annotation({"image_path": "tile.png", "scenic_human": 8})
    annotations_path = Path(state.config.annotations_csv)
    progress_path = Path(state.progress_path)
    annotations_before = annotations_path.read_bytes()
    progress_before = progress_path.read_bytes()

    with pytest.raises(ApiError) as exc_info:
        state.save_annotation(
            {
                "image_path": "tile.png",
                "skip": True,
                "unusable_reason": reason,
                "notes": notes,
            }
        )

    assert exc_info.value.status == 400
    assert exc_info.value.code == error_code
    assert "Unusable Reason" in exc_info.value.message
    assert annotations_path.read_bytes() == annotations_before
    assert progress_path.read_bytes() == progress_before


@pytest.mark.parametrize("reason", UNUSABLE_REASONS)
def test_save_accepts_each_supported_skip_reason(tmp_path: Path, reason: str) -> None:
    state = fixture_state(tmp_path)
    loaded = state.load_batch({})
    assert loaded["unusable_reasons"] == sorted(UNUSABLE_REASONS)

    saved = state.save_annotation(
        {
            "image_path": "tile.png",
            "skip": True,
            "unusable_reason": reason,
            "notes": "clear",
        }
    )

    assert saved["saved"] is True
    assert saved["record"]["notes"] == f"[unusable: {reason}] clear"
    frame = pd.read_csv(state.config.annotations_csv)
    assert bool(frame.iloc[0]["skip"]) is True
    assert frame.iloc[0]["notes"] == saved["record"]["notes"]


@pytest.mark.parametrize("reason", ["", "unsupported", "missing_imagery"])
def test_notebook_save_cell_uses_shared_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    notebook = (
        Path(__file__).resolve().parents[1] / "notebooks" / "annotate_scenic.mo.py"
    )
    module = ast.parse(notebook.read_text(encoding="utf-8"))
    save_cell = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(child, ast.Attribute) and child.attr == "save_annotation"
            for child in ast.walk(node)
        )
    )
    save_cell.decorator_list = []
    namespace: dict = {}
    exec(
        compile(ast.Module(body=[save_cell], type_ignores=[]), str(notebook), "exec"),
        namespace,
    )
    state = fixture_state(tmp_path)
    state.load_batch({})
    payloads: list[dict] = []
    save_annotation = state.save_annotation

    def save(payload: dict) -> dict:
        payloads.append(payload)
        return save_annotation(payload)

    monkeypatch.setattr(state, "save_annotation", save)
    (result,) = namespace["_"](
        ApiError=ApiError,
        annotator_state=state,
        image_path="tile.png",
        mo=SimpleNamespace(callout=lambda message, **kwargs: message),
        ui_conf=SimpleNamespace(value="medium"),
        ui_notes=SimpleNamespace(value="clear"),
        ui_save_click=SimpleNamespace(value=True),
        ui_score=SimpleNamespace(value=5),
        ui_skip=SimpleNamespace(value=True),
        ui_unusable_reason=SimpleNamespace(value=reason),
    )

    assert len(payloads) == 1
    assert payloads[0]["unusable_reason"] == reason
    assert result["saved"] is (reason == "missing_imagery")
    if result["saved"]:
        assert pd.read_csv(state.config.annotations_csv).iloc[0]["notes"] == (
            "[unusable: missing_imagery] clear"
        )
    else:
        assert "Unusable Reason" in result["error"]
        assert not Path(state.config.annotations_csv).exists()


def test_explicit_unusable_reason_persistence_and_restoration(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    state.load_batch({})

    # 1. Save annotation with explicit unusable reason and user notes
    saved = state.save_annotation(
        {
            "image_path": "tile.png",
            "skip": True,
            "unusable_reason": "missing_imagery",
            "notes": "blurry photo",
        }
    )
    assert saved["saved"] is True

    # Check 7-column CSV record on disk
    df = __import__("pandas").read_csv(tmp_path / "raw" / "labels_human.csv")
    assert list(df.columns) == DEFAULT_COLUMNS
    assert df.iloc[0]["notes"] == "[unusable: missing_imagery] blurry photo"

    # Check progress state JSON
    progress_file = tmp_path / "raw" / "labels_human.annotation_progress.json"
    progress_data = json.loads(progress_file.read_text(encoding="utf-8"))
    assert (
        progress_data["batches"][state.batch_id]["alice"]["unusable"]["tile.png"]
        == "missing_imagery"
    )

    # 2. Get annotation with progress file intact -> restores reason and user notes
    res = state.get_annotation("tile.png")
    assert res["unusable_reason"] == "missing_imagery"
    assert res["record"]["notes"] == "blurry photo"

    # 3. Simulate progress state loss by removing progress JSON file
    progress_file.unlink()

    # Restoration from formatted notes in 7-column CSV record
    res_restored = state.get_annotation("tile.png")
    assert res_restored["unusable_reason"] == "missing_imagery"
    assert res_restored["record"]["notes"] == "blurry photo"

    # 4. Save with unusable_reason and empty notes
    state.save_annotation(
        {
            "image_path": "tile.png",
            "skip": True,
            "unusable_reason": "excessive_water",
            "notes": "",
        }
    )
    df2 = __import__("pandas").read_csv(tmp_path / "raw" / "labels_human.csv")
    assert list(df2.columns) == DEFAULT_COLUMNS
    assert df2.iloc[0]["notes"] == "[unusable: excessive_water]"

    progress_file.unlink()
    res_empty_notes = state.get_annotation("tile.png")
    assert res_empty_notes["unusable_reason"] == "excessive_water"
    assert res_empty_notes["record"]["notes"] == ""


def test_conflicting_csv_and_sidecar_unusable_reason_precedence(tmp_path: Path) -> None:
    import pandas as pd

    state = fixture_state(tmp_path)
    state.load_batch({})

    # 1. Save annotation initially with excessive_water in progress sidecar
    state.save_annotation(
        {
            "image_path": "tile.png",
            "skip": True,
            "unusable_reason": "excessive_water",
            "notes": "initial note",
        }
    )

    csv_path = tmp_path / "raw" / "labels_human.csv"

    # 2. Conflicting CSV notes reason vs sidecar reason: CSV reason must win
    df = pd.read_csv(csv_path)
    df.loc[df["image_path"] == "tile.png", "notes"] = (
        "[unusable: missing_imagery] csv specific note"
    )
    df.to_csv(csv_path, index=False)

    res_conflict = state.get_annotation("tile.png")
    assert res_conflict["found"] is True
    assert res_conflict["unusable_reason"] == "missing_imagery"
    assert res_conflict["record"]["notes"] == "csv specific note"

    # 3. Legacy record lacking encoded CSV reason: sidecar fallback must still work
    df.loc[df["image_path"] == "tile.png", "notes"] = (
        "legacy note without unusable prefix"
    )
    df.to_csv(csv_path, index=False)

    res_legacy = state.get_annotation("tile.png")
    assert res_legacy["found"] is True
    assert res_legacy["unusable_reason"] == "excessive_water"
    assert res_legacy["record"]["notes"] == "legacy note without unusable prefix"


def test_stratified_sampling_caps_classes_to_requested_slots() -> None:
    frame = pd.DataFrame(
        {"image_path": [f"{i}.png" for i in range(8)], "class_id": range(8)}
    )
    sampled = _sample_stratified(frame, n=3, seed=42)
    assert len(sampled) == 3
    assert sampled["image_path"].is_unique
    pd.testing.assert_frame_equal(sampled, _sample_stratified(frame, n=3, seed=42))
    assert _sample_stratified(frame, n=0, seed=42).empty


@pytest.mark.parametrize(
    ("method", "path", "headers"),
    [
        ("GET", "/api/state", [("Host", "attacker.example")]),
        ("GET", "/api/session", [("Host", "attacker.example")]),
        (
            "POST",
            "/api/progress",
            [("Host", "attacker.example"), ("Origin", "http://attacker.example")],
        ),
        ("POST", "/api/progress", [("Host", "attacker.example")]),
        ("GET", "/api/state", [("Host", "127.0.0.1"), ("Host", "attacker.example")]),
        ("GET", "/api/state", []),
    ],
)
def test_untrusted_authorities_reject_before_read_or_mutation(
    tmp_path: Path, method: str, path: str, headers: list[tuple[str, str]]
) -> None:
    state = fixture_state(tmp_path)
    state.load_batch({})
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address)
    try:
        connection.putrequest(method, path, skip_host=True)
        for key, value in headers:
            connection.putheader(key, value)
        body = b'{"cursor":0}'
        if method == "POST":
            connection.putheader("Content-Type", "application/json")
            connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body if method == "POST" else None)
        response = connection.getresponse()
        assert response.status == 403
        assert json.loads(response.read())["error"]["code"] == "untrusted_host"
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_loopback_and_explicit_trusted_authorities_are_accepted(tmp_path: Path) -> None:
    state = fixture_state(tmp_path)
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler(state, trusted_authorities=("scenic.example:443",)),
    )
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        for authority in (
            f"127.0.0.1:{server.server_port}",
            f"localhost:{server.server_port}",
            "scenic.example:443",
        ):
            connection = http.client.HTTPConnection(*server.server_address)
            try:
                connection.request("GET", "/api/state", headers={"Host": authority})
                response = connection.getresponse()
                assert response.status == 200
                assert json.loads(response.read())["config"]["annotator_id"] == "alice"
            finally:
                connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_save_is_bound_to_batch_scope_and_rejected_after_batch_switch(
    tmp_path: Path,
) -> None:
    state = fixture_state(tmp_path)
    raw = tmp_path / "raw"
    (raw / "other.png").write_bytes(b"png")
    (raw / "labels.csv").write_text(
        "image_path,region\ntile.png,west\nother.png,south\n"
    )
    token_a = state.load_batch({})["scope_token"]
    batch_csv = tmp_path / "qa_batch.csv"
    batch_csv.write_text("image_path,selection_reason\ntile.png,qa\n")
    token_b = state.load_batch(
        {
            "batch_csv": str(batch_csv),
            "annotations_csv": str(raw / "batch_b_human.csv"),
        }
    )["scope_token"]
    assert token_a and token_b and token_a != token_b

    # A save bound to batch A must not cross-persist into batch B's file even
    # though the image exists in both batches.
    with pytest.raises(ApiError) as exc_info:
        state.save_annotation(
            {"image_path": "tile.png", "scenic_human": 8, "scope_token": token_a},
            require_scope=True,
        )
    assert exc_info.value.code == "scope_mismatch"
    for path in (raw / "labels_human.csv", raw / "batch_b_human.csv"):
        assert not path.exists() or pd.read_csv(path).empty

    saved = state.save_annotation(
        {"image_path": "tile.png", "scenic_human": 8, "scope_token": token_b},
        require_scope=True,
    )
    assert saved["saved"] is True
    assert len(pd.read_csv(raw / "batch_b_human.csv")) == 1
    assert not (raw / "labels_human.csv").exists()


def test_web_saves_require_scope_token_and_reject_cross_batch_saves(
    tmp_path: Path,
) -> None:
    state = fixture_state(tmp_path)
    raw = tmp_path / "raw"
    batch_csv = tmp_path / "qa_batch.csv"
    batch_csv.write_text("image_path,selection_reason\ntile.png,qa\n")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    thread = threading.Thread(target=server.serve_forever)
    thread.start()

    def post(path: str, payload: dict) -> tuple[int, dict]:
        connection = http.client.HTTPConnection(*server.server_address)
        try:
            connection.request(
                "POST",
                path,
                body=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    try:
        status, loaded_a = post("/api/load-batch", {"config": {}})
        assert status == 200
        token_a = loaded_a["scope_token"]
        status, loaded_b = post(
            "/api/load-batch",
            {
                "config": {
                    "batch_csv": str(batch_csv),
                    "annotations_csv": str(raw / "batch_b_human.csv"),
                }
            },
        )
        assert status == 200
        token_b = loaded_b["scope_token"]
        assert token_a != token_b

        save = {"image_path": "tile.png", "scenic_human": 8, "confidence": "high"}

        # Unbound saves (no scope token) are refused before any write.
        status, body = post("/api/save-annotation", save)
        assert status == 400
        assert body["error"]["code"] == "scope_required"

        # A save in flight across the batch switch must be rejected, not
        # cross-persisted into batch B's annotations file.
        status, body = post("/api/save-annotation", {**save, "scope_token": token_a})
        assert status == 409
        assert body["error"]["code"] == "scope_mismatch"
        for path in (raw / "labels_human.csv", raw / "batch_b_human.csv"):
            assert not path.exists() or pd.read_csv(path).empty

        status, body = post("/api/progress", {"cursor": 0, "scope_token": token_a})
        assert status == 409
        assert body["error"]["code"] == "scope_mismatch"

        # Browser-side validation cannot bypass the shared skip contract.
        skipped = {"image_path": "tile.png", "skip": True, "scope_token": token_b}
        status, body = post("/api/save-annotation", skipped)
        assert status == 400
        assert body["error"]["code"] == "unusable_reason_required"
        status, body = post(
            "/api/save-annotation", {**skipped, "unusable_reason": "unsupported"}
        )
        assert status == 400
        assert body["error"]["code"] == "invalid_unusable_reason"
        assert not (raw / "batch_b_human.csv").exists()
        status, body = post(
            "/api/save-annotation", {**skipped, "unusable_reason": "missing_imagery"}
        )
        assert status == 200
        assert body["record"]["notes"] == "[unusable: missing_imagery]"

        # Ordinary scored decisions remain unaffected, including upserts.
        status, body = post("/api/save-annotation", {**save, "scope_token": token_b})
        assert status == 200
        assert body["saved"] is True
        assert len(pd.read_csv(raw / "batch_b_human.csv")) == 1
        assert not (raw / "labels_human.csv").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
