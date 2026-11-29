import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _ignored(path: str) -> bool:
    """Apply the repository's Docker globs to a path and its parent directories."""
    parts = path.strip("/").split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts) + 1)]
    ignored = False
    for line in (ROOT / ".dockerignore").read_text().splitlines():
        pattern = line.strip()
        if not pattern or pattern.startswith("#"):
            continue
        include = pattern.startswith("!")
        pattern = pattern.removeprefix("!").strip("/")
        regex = re.escape(pattern)
        regex = regex.replace(r"\*\*/", "(?:.*/)?").replace(r"\*\*", ".*")
        regex = regex.replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
        if any(re.fullmatch(regex, candidate) for candidate in candidates):
            ignored = not include
    return ignored


@pytest.mark.parametrize(
    "path",
    [
        ".worktrees/worker/src/module.py",
        ".todos/state.json",
        ".omp/session.json",
        "scenic_drive.egg-info/PKG-INFO",
        "src/scenic_drive.egg-info/PKG-INFO",
        "build/lib/module.py",
        "src/build/lib/module.py",
        "dist/package.whl",
        "src/dist/package.whl",
        "_compact_search_c.so",
        "src/scenicdriver/route_planner/_compact_search_c.so",
        "src/deep/nested/extension.so",
        "module.pyc",
        "src/deep/nested/module.pyc",
        "__pycache__/module.pyc",
        "src/deep/__pycache__/metadata.json",
    ],
)
def test_host_operator_and_build_state_is_excluded(path: str) -> None:
    assert _ignored(path), f"{path} is admitted to the Docker build context"


def test_runtime_sources_and_copy_inputs_remain_in_context() -> None:
    paths = [
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "AGENTS.md",
        "data/README.md",
        "src/scenicdriver/route_planner/_compact_search_c.c",
    ]
    for directory in ("src", "scripts", "notebooks"):
        paths.extend(
            str(path.relative_to(ROOT)) for path in (ROOT / directory).rglob("*.py")
        )
    paths.extend(
        str(path.relative_to(ROOT))
        for path in (ROOT / "config").rglob("*")
        if path.is_file()
    )
    for path in paths:
        assert not _ignored(path), f"Required runtime input {path} is excluded"


def test_remote_image_builds_and_loads_target_native_library() -> None:
    text = (ROOT / "Dockerfile.remote-training").read_text().replace("\\\n", " ")
    stages = {}
    for stage in re.split(r"^FROM\s+", text, flags=re.MULTILINE)[1:]:
        header, _, body = stage.partition("\n")
        base, name = header.split(" AS ")
        stages[name] = (base, body)
    assert stages["cuda-base"][0].startswith(
        "pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:"
    )
    assert stages["native-builder"][0] == stages["runtime"][0] == "cuda-base"
    build = stages["native-builder"][1]
    assert re.search(r"apt-get install\b[^\n]*\bgcc\b[^\n]*\blibc6-dev\b", build)
    assert "COPY src/scenicdriver/route_planner/_compact_search_c.c ./" in build
    assert (
        "RUN gcc -O3 -shared -fPIC _compact_search_c.c -o _compact_search_c.so -lm"
        in build
    )
    runtime = stages["runtime"][1]
    copy = "COPY --from=native-builder /build/_compact_search_c.so src/scenicdriver/route_planner/_compact_search_c.so"
    assert runtime.index("COPY src/ src/") < runtime.index(copy)
    assert (
        "touch -r src/scenicdriver/route_planner/_compact_search_c.c src/scenicdriver/route_planner/_compact_search_c.so"
        in runtime
    )
    assert (
        "from scenicdriver.route_planner._compact_search import compact_search_available; assert compact_search_available()"
        in runtime
    )
    assert "coreutils" in runtime
    assert "--constraint /tmp/cuda-constraints.txt" in runtime
    assert 'assert torch.version.cuda == "12.8"' in runtime
    assert "apt-get install" in runtime and "libc6-dev" not in runtime


BETA_DOCKERFILES = ("Dockerfile.beta-api", "apps/new_england_north/Dockerfile")
DIGEST = r"@sha256:[0-9a-f]{64}"


def _compose_service(name: str) -> str:
    """Return one top-level service block of compose.beta.yml as text."""
    text = (ROOT / "compose.beta.yml").read_text()
    match = re.search(
        rf"^  {re.escape(name)}:\n((?:    .*\n|\s*\n)+)", text, flags=re.MULTILINE
    )
    assert match, f"compose.beta.yml has no {name} service"
    return match.group(1)


@pytest.mark.parametrize("dockerfile", BETA_DOCKERFILES)
def test_beta_base_images_are_digest_pinned(dockerfile: str) -> None:
    text = (ROOT / dockerfile).read_text()
    stages = set(re.findall(r"^FROM\s+\S+\s+AS\s+(\S+)", text, flags=re.MULTILINE))
    images = re.findall(r"^FROM\s+(\S+)", text, flags=re.MULTILINE)
    images += re.findall(r"^COPY\s+--from=(\S+)", text, flags=re.MULTILINE)
    external = [image for image in images if image not in stages]
    assert external
    for image in external:
        assert re.fullmatch(rf"[\w./-]+:[\w.-]+{DIGEST}", image), image


@pytest.mark.parametrize(
    "dockerfile", ("Dockerfile.beta-api", "Dockerfile.remote-training")
)
def test_uv_image_is_declared_once_as_a_from_stage(dockerfile: str) -> None:
    text = (ROOT / dockerfile).read_text()
    assert len(re.findall(r"astral-sh/uv", text)) == 1
    assert re.search(
        rf"^FROM ghcr\.io/astral-sh/uv:[\w.-]+{DIGEST} AS uv$", text, flags=re.MULTILINE
    )
    assert re.findall(r"^COPY\s+--from=(\S+)", text, flags=re.MULTILINE).count("uv")


def test_beta_api_runs_as_fixed_non_root_user() -> None:
    text = (ROOT / "Dockerfile.beta-api").read_text()
    runtime = text[text.index("AS runtime") :]
    users = re.findall(r"^USER\s+(\S+)", runtime, flags=re.MULTILINE)
    assert users == ["10001:10001"]
    user_at = runtime.index("USER 10001:10001")
    # The native library is checked (never compiled) before dropping root.
    assert runtime.index("compact_search_available()") < user_at
    assert "useradd --system --uid 10001 --gid 10001" in runtime
    assert "chown 10001:10001 data/processed/contrib" in runtime
    assert runtime.index("chown 10001:10001 data/processed/contrib") < user_at
    assert re.search(r"^EXPOSE 8080$", runtime, flags=re.MULTILINE)


def test_beta_frontend_runs_unprivileged_nginx_on_8080() -> None:
    text = (ROOT / "apps/new_england_north/Dockerfile").read_text()
    final = re.findall(r"^FROM\s+(\S+)", text, flags=re.MULTILINE)[-1]
    assert re.fullmatch(
        rf"nginxinc/nginx-unprivileged:\d+\.\d+\.\d+-alpine{DIGEST}", final
    )
    assert "RUN python scripts/deploy/stamp_frontend_version.py --check" in text
    assert not re.search(r"^USER\s+(?:0|root)\b", text, flags=re.MULTILINE)
    assert re.search(r"^EXPOSE 8080$", text, flags=re.MULTILINE)
    conf = (ROOT / "apps/new_england_north/nginx.beta.conf").read_text()
    listens = re.findall(r"^\s*listen\s+([^;]+);", conf, flags=re.MULTILINE)
    assert listens == ["8080", "[::]:8080"]
    assert re.search(r"^\s*absolute_redirect off;", conf, flags=re.MULTILINE)


def test_compose_publishes_frontend_8080_on_host_loopback_80() -> None:
    frontend = _compose_service("frontend")
    assert '- "127.0.0.1:80:8080"' in frontend
    assert "http://127.0.0.1:8080/index.html" in frontend
    api = _compose_service("api")
    assert '- "127.0.0.1:8080:8080"' in api


def test_compose_migrates_contrib_volume_before_api_starts() -> None:
    init = _compose_service("contrib-init")
    api = _compose_service("api")
    image = re.search(r"^    image: (.+)$", api, flags=re.MULTILINE).group(1)
    assert f"    image: {image}\n" in init
    assert "build:" not in init
    assert 'user: "0:0"' in init
    assert (
        'entrypoint: ["chown", "-R", "10001:10001", "/app/data/processed/contrib"]'
        in init
    )
    assert "network_mode: none" in init
    assert "cap_drop: [ALL]" in init
    assert "- contrib-data:/app/data/processed/contrib" in init
    assert re.search(
        r"depends_on:\n\s+contrib-init:\n\s+condition: service_completed_successfully",
        api,
    )
    assert "- contrib-data:/app/data/processed/contrib" in api
