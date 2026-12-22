"""配置与 .env 解析单测（成员 C）。

重点覆盖「没装 python-dotenv 也能读 .env」这条：README 让组员 cp .env.example .env，
如果依赖 python-dotenv 而没装，配置会静默失效。
"""
import os

import pytest

from src.config import Config, apply_env_file, load_config, read_env_file


# --------------------------------------------------------------------------- #
# .env 解析
# --------------------------------------------------------------------------- #
def test_read_env_file_handles_quotes_and_comments(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "\ufeff# 注释\n"
        "EMPTY=\n"
        "SINGLE='a b'\n"
        'DOUBLE="c\\"d"\n'
        "PLAIN=value  # 行尾注释\n"
        "export EXPORTED=1\n",
        encoding="utf-8",
    )
    values = read_env_file(path)
    assert values["EMPTY"] == ""
    assert values["SINGLE"] == "a b"
    assert values["DOUBLE"] == 'c"d'
    assert values["PLAIN"] == "value"
    assert values["EXPORTED"] == "1"


def test_read_env_file_rejects_bad_line_with_lineno(tmp_path):
    path = tmp_path / ".env"
    path.write_text("JUST_A_WORD\n", encoding="utf-8")
    with pytest.raises(ValueError, match="第 1 行"):
        read_env_file(path)


def test_read_env_file_rejects_unclosed_quote(tmp_path):
    path = tmp_path / ".env"
    path.write_text('KEY="unclosed\n', encoding="utf-8")
    with pytest.raises(ValueError, match="引号"):
        read_env_file(path)


# --------------------------------------------------------------------------- #
# 写入进程环境变量
# --------------------------------------------------------------------------- #
def test_apply_env_file_sets_missing_variables(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("DEMO_KEY=from-file\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEMO_KEY", raising=False)

    apply_env_file()

    assert os.environ["DEMO_KEY"] == "from-file"


def test_apply_env_file_does_not_override_process_env(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("DEMO_KEY=from-file\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEMO_KEY", "from-env")

    apply_env_file()

    assert os.environ["DEMO_KEY"] == "from-env"


def test_load_config_reads_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "LLM_BACKEND=mock\nTOP_K=7\nCHUNK_SIZE=300\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    for key in ("TOP_K", "CHUNK_SIZE", "LLM_BACKEND"):
        monkeypatch.delenv(key, raising=False)

    cfg = load_config()

    assert cfg.top_k == 7
    assert cfg.chunk_size == 300
    assert cfg.backend == "mock"


def test_load_config_reads_max_tokens_from_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("MAX_TOKENS=1024\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAX_TOKENS", raising=False)

    assert load_config().max_tokens == 1024


def test_load_config_skips_env_file_when_disabled(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("TOP_K=3\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TOP_K", raising=False)

    assert load_config(load_env_file=False).top_k == 5


# --------------------------------------------------------------------------- #
# 类型与边界校验
# --------------------------------------------------------------------------- #
def test_invalid_int_env_raises_with_key_name(monkeypatch):
    monkeypatch.setenv("MAX_STEPS", "abc")
    with pytest.raises(ValueError, match="MAX_STEPS"):
        load_config(load_env_file=False)


def test_invalid_float_env_raises_with_key_name(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "热")
    with pytest.raises(ValueError, match="TEMPERATURE"):
        load_config(load_env_file=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 3.0},
        {"request_timeout": 0},
        {"max_retries": -1},
        {"backend": "gemini"},
        {"top_k": 99},
        {"chunk_size": 10},
        {"max_tokens": -1},
    ],
)
def test_validate_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()


def test_masked_hides_api_key():
    payload = Config(api_key="sk-secret").masked()
    assert payload["api_key"] == "***"
    assert "sk-secret" not in str(payload)
    assert Config().masked()["api_key"] == ""
