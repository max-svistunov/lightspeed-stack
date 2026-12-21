"""Unit tests for deriving ``inference.providers`` from a configuration's OGX providers.

Since 0.8 the service serves inference through ``inference.providers``. A
configuration that declares none, a lift-and-shift migrated file or a
converted two-file one, gets them derived from the inference providers of
its ``native_override`` or profile when it is loaded, with one ERROR line
printing the block to declare. A declared list always wins untouched.
"""

import logging
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from configuration import AppConfig
from models.config import OpenAIInferenceProviderEntry
from ogx_configuration import (
    derive_inference_providers,
    derive_inference_providers_at_load,
    inference_providers_snippet,
    migrate_config_dumb,
    ogx_inference_sources,
)

OPENAI = {
    "provider_id": "openai",
    "provider_type": "remote::openai",
    "config": {"api_key": "${env.OPENAI_API_KEY}", "base_url": "https://api.example"},
}
MODELS = [
    {
        "model_id": "gpt-4o-mini",
        "provider_id": "openai",
        "provider_model_id": "gpt-4o-mini",
        "model_type": "llm",
    },
    {"model_id": "gpt-4o", "provider_id": "openai", "provider_model_id": "gpt-4o"},
]


def _unified(
    providers: list[dict[str, Any]],
    models: list[dict[str, Any]] | None = None,
    *,
    v2: bool = False,
    inference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a lift-and-shift configuration carrying ``providers`` and ``models``."""
    override: dict[str, Any] = {"version": 2, "providers": {"inference": providers}}
    if models is not None:
        if v2:
            override["registered_resources"] = {"models": models}
        else:
            override["models"] = models
    config: dict[str, Any] = {
        "ogx": {
            "use_as_library_client": True,
            "config": {"baseline": "empty", "native_override": override},
        }
    }
    if inference is not None:
        config["inference"] = inference
    return config


def test_openai_provider_with_registered_models_gets_a_static_catalog() -> None:
    """Registered models become allowed_models and discovery is switched off."""
    derived = derive_inference_providers(_unified([OPENAI], MODELS))
    assert derived == [
        {
            "type": "openai",
            "id": "openai",
            "config": {
                "api_key": "${env.OPENAI_API_KEY}",
                "base_url": "https://api.example",
            },
            "allowed_models": [
                {
                    "name": "gpt-4o-mini",
                    "provider_model_id": "gpt-4o-mini",
                    "model_type": "llm",
                },
                {"name": "gpt-4o", "provider_model_id": "gpt-4o"},
            ],
            "skip_model_discovery": True,
        }
    ]


def test_models_are_read_from_registered_resources_too() -> None:
    """The OGX v2 ``registered_resources.models`` list is used like the older ``models``."""
    derived = derive_inference_providers(_unified([OPENAI], MODELS, v2=True))
    assert [m["name"] for m in derived[0]["allowed_models"]] == [
        "gpt-4o-mini",
        "gpt-4o",
    ]


def test_provider_without_registered_models_keeps_discovery() -> None:
    """No models for the provider: no allow-list, discovery stays on as OGX did."""
    derived = derive_inference_providers(_unified([OPENAI]))
    assert derived == [
        {
            "type": "openai",
            "id": "openai",
            "config": {
                "api_key": "${env.OPENAI_API_KEY}",
                "base_url": "https://api.example",
            },
        }
    ]


def test_ogx_allowed_models_list_is_used_when_nothing_is_registered() -> None:
    """A provider-level ``allowed_models`` list of ids becomes the allow-list."""
    provider = {
        "provider_id": "openai",
        "provider_type": "remote::openai",
        "config": {"api_key": "${env.OPENAI_API_KEY}", "allowed_models": ["gpt-4o"]},
    }
    derived = derive_inference_providers(_unified([provider]))
    assert derived[0]["allowed_models"] == [
        {"name": "gpt-4o", "provider_model_id": "gpt-4o"}
    ]
    assert derived[0]["skip_model_discovery"] is True
    assert "allowed_models" not in derived[0]["config"]


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        (
            {
                "provider_id": "vllm",
                "provider_type": "remote::vllm",
                "config": {
                    "url": "http://vllm:8000/v1",
                    "api_token": "${env.VLLM_API_KEY}",
                    "max_tokens": 4096,
                    "tls_verify": False,
                },
            },
            {
                "type": "vllm",
                "id": "vllm",
                "config": {
                    "base_url": "http://vllm:8000/v1",
                    "api_key": "${env.VLLM_API_KEY}",
                },
                "extra": {"max_tokens": 4096, "tls_verify": False},
            },
        ),
        (
            {
                "provider_id": "google-vertex",
                "provider_type": "remote::vertexai",
                "config": {
                    "project": "${env.VERTEX_AI_PROJECT_ID}",
                    "location": "${env.VERTEX_AI_LOCATION}",
                },
            },
            {
                "type": "vertexai",
                "id": "google-vertex",
                "config": {
                    "project": "${env.VERTEX_AI_PROJECT_ID}",
                    "location": "${env.VERTEX_AI_LOCATION}",
                },
            },
        ),
        (
            {
                "provider_id": "azure",
                "provider_type": "remote::azure",
                "config": {
                    "api_key": "${env.AZURE_API_KEY}",
                    "api_base": "https://x.openai.azure.com",
                    "api_version": "2024-02-01",
                },
            },
            {
                "type": "azure",
                "id": "azure",
                "config": {
                    "api_key": "${env.AZURE_API_KEY}",
                    "base_url": "https://x.openai.azure.com",
                    "api_version": "2024-02-01",
                },
            },
        ),
        (
            {
                "provider_id": "watsonx",
                "provider_type": "remote::watsonx",
                "config": {
                    "url": "https://us-south.ml.cloud.ibm.com",
                    "api_key": "${env.WATSONX_API_KEY}",
                    "project_id": "${env.WATSONX_PROJECT_ID}",
                },
            },
            {
                "type": "watsonx",
                "id": "watsonx",
                "config": {
                    "base_url": "https://us-south.ml.cloud.ibm.com",
                    "api_key": "${env.WATSONX_API_KEY}",
                    "project_id": "${env.WATSONX_PROJECT_ID}",
                },
            },
        ),
        (
            {
                "provider_id": "bedrock",
                "provider_type": "remote::bedrock",
                "config": {"region_name": "us-east-1", "aws_access_key_id": "${env.K}"},
            },
            {
                "type": "bedrock",
                "id": "bedrock",
                "config": {"region": "us-east-1"},
                "extra": {"aws_access_key_id": "${env.K}"},
            },
        ),
    ],
)
def test_each_provider_type_maps_its_config(
    provider: dict[str, Any], expected: dict[str, Any]
) -> None:
    """Known OGX config keys land on the high-level fields, the rest under extra."""
    assert derive_inference_providers(_unified([provider])) == [expected]


def test_embedding_provider_is_derived_only_with_its_models() -> None:
    """sentence-transformers needs an allow-list, so it is derived only when models exist."""
    st = {
        "provider_id": "sentence-transformers",
        "provider_type": "inline::sentence-transformers",
        "config": {},
    }
    assert not derive_inference_providers(_unified([st]))
    embedding = [
        {
            "model_id": "all-mpnet-base-v2",
            "provider_id": "sentence-transformers",
            "provider_model_id": "sentence-transformers/all-mpnet-base-v2",
            "model_type": "embedding",
        }
    ]
    derived = derive_inference_providers(_unified([st], embedding))
    assert derived == [
        {
            "type": "sentence_transformers",
            "id": "sentence-transformers",
            "allowed_models": [
                {
                    "name": "all-mpnet-base-v2",
                    "provider_model_id": "sentence-transformers/all-mpnet-base-v2",
                    "model_type": "embedding",
                }
            ],
            "skip_model_discovery": True,
        }
    ]


def test_conditional_default_baseline_id_is_normalized() -> None:
    """The 0.7 baseline's ``${env.OPENAI_API_KEY:+openai}`` id becomes ``openai``."""
    provider = dict(OPENAI, provider_id="${env.OPENAI_API_KEY:+openai}")
    derived = derive_inference_providers(_unified([provider]))
    assert derived[0]["id"] == "openai"


def test_unsupported_and_duplicate_providers_are_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A type without a registry equivalent, or a repeated id, is reported and left out."""
    ollama = {"provider_id": "ollama", "provider_type": "remote::ollama", "config": {}}
    with caplog.at_level(logging.WARNING, logger="lightspeed_stack.ogx_configuration"):
        derived = derive_inference_providers(_unified([ollama, OPENAI, OPENAI]))
    assert [d["id"] for d in derived] == ["openai"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert "'ollama'" in warnings[0]


def test_declared_providers_win_untouched() -> None:
    """A configuration with its own inference.providers derives nothing."""
    declared = {"providers": [{"type": "vllm", "config": {"base_url": "http://v"}}]}
    assert not derive_inference_providers(
        _unified([OPENAI], MODELS, inference=declared)
    )
    unchanged = _unified([OPENAI], MODELS, inference=declared)
    assert derive_inference_providers_at_load(unchanged, "x.yaml") is unchanged


def test_nothing_to_derive_returns_the_same_object() -> None:
    """Remote mode, the shipped baseline and an empty override derive nothing."""
    for config in (
        {"ogx": {"url": "http://localhost:8321"}},
        {"ogx": {"use_as_library_client": True, "config": {"baseline": "default"}}},
        _unified([]),
    ):
        assert derive_inference_providers_at_load(config, "x.yaml") is config
        assert ogx_inference_sources(config) == ([], [])


def test_profile_is_a_source_when_the_override_brings_no_providers(
    tmp_path: Path,
) -> None:
    """Inference providers of a profile file are derived; a relative profile resolves."""
    (tmp_path / "profile.yaml").write_text(
        yaml.dump({"providers": {"inference": [OPENAI]}, "models": MODELS}),
        encoding="utf-8",
    )
    config = {
        "ogx": {
            "use_as_library_client": True,
            "config": {"profile": "profile.yaml", "native_override": {"server": {}}},
        }
    }
    derived = derive_inference_providers(config, str(tmp_path))
    assert derived[0]["id"] == "openai"
    assert len(derived[0]["allowed_models"]) == 2


def test_loader_adds_the_providers_and_logs_the_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A lift-and-shift file loads with derived providers, the key resolved, and one ERROR."""
    config = _unified([OPENAI], MODELS)
    config.update(
        {
            "name": "migrated",
            "service": {"host": "localhost", "port": 8080, "auth_enabled": False},
            "user_data_collection": {"feedback_enabled": False},
            "inference": {"default_model": "gpt-4o-mini", "default_provider": "openai"},
            "mcp_servers": [],
        }
    )
    path = tmp_path / "lightspeed-stack.yaml"
    path.write_text(yaml.dump(config), encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unit")
    cfg = AppConfig()
    with caplog.at_level(logging.ERROR, logger="lightspeed_stack.ogx_configuration"):
        cfg.load_configuration(str(path))
    providers = cfg.inference.providers
    assert [p.id for p in providers] == ["openai"]
    openai = providers[0]
    assert isinstance(openai, OpenAIInferenceProviderEntry)
    assert openai.skip_model_discovery is True
    assert [m.name for m in openai.allowed_models] == ["gpt-4o-mini", "gpt-4o"]
    assert openai.config.api_key is not None
    assert openai.config.api_key.get_secret_value() == "sk-unit"
    # the override itself stays raw for OGX
    assert cfg.ogx_configuration.config is not None
    override = cast(dict[str, Any], cfg.ogx_configuration.config.native_override)
    assert override["providers"]["inference"][0]["config"]["api_key"] == (
        "${env.OPENAI_API_KEY}"
    )
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "declares no inference.providers" in errors[0]
    assert "skip_model_discovery: true" in errors[0]
    assert "OGX is removed" in errors[0]


def test_snippet_is_the_yaml_to_paste() -> None:
    """The printed block parses back to the derived list under inference.providers."""
    derived = derive_inference_providers(_unified([OPENAI], MODELS))
    parsed = yaml.safe_load(inference_providers_snippet(derived))
    assert parsed == {"inference": {"providers": derived}}


def test_migration_tool_appends_the_block_as_a_comment(tmp_path: Path) -> None:
    """``--migrate-config`` writes the derived block as comments the operator can adopt."""
    run_yaml = {"version": 2, "providers": {"inference": [OPENAI]}, "models": MODELS}
    (tmp_path / "run.yaml").write_text(yaml.dump(run_yaml), encoding="utf-8")
    (tmp_path / "lightspeed-stack.yaml").write_text(
        yaml.dump(
            {
                "name": "legacy",
                "ogx": {
                    "use_as_library_client": True,
                    "library_client_config_path": "run.yaml",
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "unified.yaml"
    migrate_config_dumb(
        str(tmp_path / "run.yaml"), str(tmp_path / "lightspeed-stack.yaml"), str(out)
    )
    text = out.read_text(encoding="utf-8")
    loaded = yaml.safe_load(text)
    assert (
        "inference" not in loaded
    )  # the block is a comment, the file itself is unchanged
    commented = "\n".join(
        line[2:] if line.startswith("# ") else line[1:]
        for line in text.splitlines()
        if line.startswith("#")
        and not line.startswith("# Since")
        and not line.startswith("# file")
        and not line.startswith("# ERROR")
        and not line.startswith("# by")
        and not line.startswith("# (native")
    )
    assert yaml.safe_load(commented)["inference"]["providers"][0]["id"] == "openai"
