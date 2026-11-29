"""Pure helpers of the render sandbox (``src.utils.render_sandbox``).

Rendering through the sandbox (native environment, scratch directories,
docker isolation, timeouts) is covered by tests/test_v2_sandbox.py.
"""

import pytest

from src.utils import render_sandbox
from src.utils.render_sandbox import RenderSandboxConfig, container_user, is_secret_env_name


SECRETS = {
    "OPENAI_API_KEY": "sk-test-openai",
    "ANTHROPIC_API_KEY": "sk-ant-test",
    "GEMINI_API_KEY": "gemini-test",
    "GOOGLE_API_KEY": "google-test",
    "AZURE_OPENAI_KEY": "azure-test",
    "HF_TOKEN": "hf-test",
    "GITHUB_TOKEN": "ghp-test",
    "AWS_ACCESS_KEY_ID": "AKIA-test",
    "AWS_SECRET_ACCESS_KEY": "aws-secret-test",
    "DB_PASSWORD": "hunter2-test",
    "GOOGLE_APPLICATION_CREDENTIALS": "/home/me/creds-test.json",
    "SSH_AUTH_SOCK": "/tmp/ssh-agent-test.sock",
}


class TestNativeRenderEnvironment:

    @pytest.mark.parametrize("name", sorted(SECRETS))
    def test_secret_names_are_detected(self, name):
        assert is_secret_env_name(name)

    @pytest.mark.parametrize(
        "name",
        ["PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "PYTHONPATH",
         "LANG", "TEXMFHOME", "LOCALAPPDATA", "DOCKER_HOST"],
    )
    def test_render_essentials_are_kept(self, name):
        assert not is_secret_env_name(name)


DOCKER = RenderSandboxConfig(mode="docker")


class TestDockerSandbox:

    def test_root_host_runs_the_container_as_nobody(self, monkeypatch):
        monkeypatch.setattr(render_sandbox.os, "getuid", lambda: 0, raising=False)
        monkeypatch.setattr(render_sandbox.os, "getgid", lambda: 0, raising=False)
        assert container_user(DOCKER) == "65534:65534"

    def test_non_root_host_keeps_its_uid(self, monkeypatch):
        monkeypatch.setattr(render_sandbox.os, "getuid", lambda: 1000, raising=False)
        monkeypatch.setattr(render_sandbox.os, "getgid", lambda: 1000, raising=False)
        assert container_user(DOCKER) == "1000:1000"

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError):
            RenderSandboxConfig(mode="chroot")
