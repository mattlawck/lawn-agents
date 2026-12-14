"""Settings loader — merges `config.yaml` and `.env` into a typed object.

`config.yaml` holds non-secret operating configuration (location,
cultivar, thresholds, allowlists). `.env` holds secrets. Both are merged
through Pydantic-Settings and validated at startup; a misconfigured run
dies fast with a clear error.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from lawn_agents.models import ChemicalsConfig, ProgramConfig, WeedsConfig

DEFAULT_CONFIG_PATH = Path("config.yaml")


def confine_to_cwd(path: Path) -> Path:
    """Resolve `path` and reject it unless it sits inside the working directory.

    The CLI runs as the invoking user, so this is not a privilege boundary
    today. It exists for the case where something other than a human
    composes the arguments — an LLM agent driving a CLI could otherwise
    be steered into `--config ../../.ssh/id_rsa`, and a Pydantic error
    would echo part of that file. Written in SonarCloud's documented
    sanitizer shape (realpath + separator-terminated prefix) so the taint
    analysis behind rule S8707 recognizes it.

    Every entry point that takes a config path from argv must call this
    before `Settings.load` (`lawn-agents` and `scripts/ingest_corpus.py`).

    Raises:
        ValueError: If the resolved path escapes the working directory.
    """
    resolved = os.path.realpath(path)
    base_dir = os.path.realpath(Path.cwd())
    if resolved != base_dir and not resolved.startswith(base_dir + os.sep):
        msg = f"--config {str(path)!r} is outside the working directory {base_dir!r}"
        raise ValueError(msg)
    return Path(resolved)


DEFAULT_CHEMICALS_PATH = Path("data/chemicals.yaml")
DEFAULT_WEEDS_PATH = Path("data/weeds.yaml")
DEFAULT_PROGRAM_PATH = Path("data/calendar.yaml")

Provider = Literal["gemini", "anthropic"]
ThinkingLevel = Literal["minimal", "low", "medium", "high"]


class LocationConfig(BaseModel):
    """Geographic and climate-context fields."""

    model_config = ConfigDict(extra="forbid")

    zip: str
    city: str
    state: str
    county_fips: str
    latitude: float
    longitude: float
    coastal: bool = False
    scan_station_triplet: str | None = Field(
        default=None,
        description=(
            "Pin the USDA-NRCS SCAN station, e.g. '2038:SC:SCAN'. When set, "
            "soiltemp skips the /stations lookup entirely — that endpoint "
            "ignores its networkCds/stateCds filters and always returns the "
            "full national list (4,394 rows, 1.6MB, 17-26s), which routinely "
            "exceeds the HTTP timeout. The nearest station to a fixed lat/lon "
            "never changes, so resolving it every run buys nothing."
        ),
    )
    usda_zone: str
    timezone: str = Field(
        default="America/New_York",
        description=(
            "IANA timezone of the lawn, e.g. 'America/New_York'. Every "
            "calendar date (task overdue checks, the planner's <today>, "
            "data-window ends) is derived in this zone, not UTC — see "
            "lawn_agents.clock and issue #91."
        ),
    )

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            msg = f"unknown IANA timezone {value!r}"
            raise ValueError(msg) from exc
        return value


class SubjectConfig(BaseModel):
    """Phase-1 single-subject config. Phase 2 will plural-ize into `subjects`."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["lawn"]
    cultivar: str
    species: str
    installed_year: int | None = None


class ClimateConfig(BaseModel):
    """Climate-derived thresholds used by the planner."""

    model_config = ConfigDict(extra="forbid")

    last_frost: date
    first_frost: date
    green_up_soil_temp_f: int
    dormancy_soil_temp_f: int
    preemergent_spring_soil_temp_f: int
    preemergent_fall_soil_temp_f: int


class RetrievalConfig(BaseModel):
    """Knobs for hybrid retrieval + the weak-result threshold."""

    model_config = ConfigDict(extra="forbid")

    # Hybrid retrieval (ADR 0011). These two knobs existed since Phase 1
    # describing a retriever that did not exist, were removed in the
    # September audit as config advertising a capability the code lacked,
    # and are back now that it does.
    top_k_vector: int = Field(
        default=8, ge=1, le=50, description="Candidates drawn from vector search."
    )
    top_k_bm25: int = Field(
        default=8,
        ge=0,
        le=50,
        description=(
            "Candidates drawn from full-text search. Set 0 to disable and fall back to vector-only."
        ),
    )
    rerank_top_k: int = 5
    # Tiered relevance check (PR-tba):
    #   score < weak    → weak (research subagent fires)
    #   score >= strong → strong (skip extra checks)
    #   between         → run lexical-overlap check; on miss, escalate
    #                     to an LLM relevance gate via the cheap router
    #                     model. Catches semantic mismatches like the
    #                     Japanese-clover→sedge probe in PR #32.
    weak_score_threshold: float = 0.55
    strong_score_threshold: float = 0.70


class SourceTiersConfig(BaseModel):
    """Patterns that map a passage's provenance to a `SourceTier` (ADR 0009).

    Each list holds case-insensitive substrings matched against a
    passage's URL, `source_id`, and `source_title` combined. Substring
    rather than host matching is deliberate: it lets a local corpus PDF
    be tiered by its title (`"Warm Season E-Guide"`) using the same
    mechanism as a URL (`"hgic.clemson.edu"`).

    Precedence is most-specific-first — `label`, then `extension`, then
    `vendor` — because trust travels with the *document*, not the host
    serving it. A Bayer label mirrored on a retailer's site is still a
    label.
    """

    model_config = ConfigDict(extra="forbid")

    label: list[str] = Field(
        default_factory=lambda: [
            "cdms.net",
            "envu.com",
            "greenbook.net",
            "-label",
            "_label",
            "label.pdf",
            "product-guide",
        ]
    )
    extension: list[str] = Field(
        default_factory=lambda: [
            "hgic.clemson.edu",
            "clemson.edu",
            "extension.uga.edu",
            "turffiles.ncsu.edu",
            "content.ces.ncsu.edu",
            "ces.ncsu.edu",
            "edis.ifas.ufl.edu",
            "ifas.ufl.edu",
            ".edu",
            "extension.",
            "usda.gov",
            "noaa.gov",
            "drought.gov",
            "weather.gov",
        ]
    )
    vendor: list[str] = Field(
        default_factory=lambda: [
            "supersod.com",
            "sodsolutions.com",
            "theturfgrassgroup.com",
            "yardmastery.com",
            "domyown.com",
            "siteone.com",
            "scotts.com",
        ]
    )


class KnowledgeConfig(BaseModel):
    """RAG layer configuration."""

    model_config = ConfigDict(extra="forbid")

    corpus_dir: Path
    index_dir: Path
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size_tokens: int = 700
    chunk_overlap_tokens: int = 100
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    source_tiers: SourceTiersConfig = Field(default_factory=SourceTiersConfig)


class GroundingConfig(BaseModel):
    """Claim-support validation (ADR 0010).

    ADR 0003's schema layer only ever checked that a chemical item carried
    a citation, never that the citation supported the claim. These knobs
    control the post-synthesis check that closes that gap.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    snippet_overlap_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of a Citation.snippet's tokens that must appear in the "
            "passage it quotes. Below 1.0 because synthesizer rule 5 permits a "
            "tight paraphrase, and PDF extraction adds whitespace/hyphenation "
            "noise that breaks literal matching for legitimate quotes."
        ),
    )


class TodoistConfig(BaseModel):
    """Todoist is the task store and, in practice, the state layer.

    Tasks are completed when the work is done, so the open-task list is
    the whole picture: an overdue open task means it didn't happen, and a
    task's absence means it did. `TODOIST_API_TOKEN` lives in `.env`.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    project_id: str | None = Field(
        default=None,
        description="Todoist project id that generated tasks are written to.",
    )
    label: str = Field(
        default="lawn-agents",
        description="Label applied to generated tasks so they're filterable.",
    )
    state_file: Path = Field(
        default=Path("data/task_snapshot.json"),
        description=(
            "Where the previous run's open tasks are recorded, so their "
            "absence next run can be read as completion. Derived and "
            "self-correcting — delete it and the next run rebuilds it."
        ),
    )


class ResearchConfig(BaseModel):
    """Self-extending RAG (ADR 0005) configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    domain_allowlist: list[str] = Field(default_factory=list)


class ModelsConfig(BaseModel):
    """Provider selection plus model IDs for routing and synthesis.

    `provider` picks which adapter `build_chat_model` constructs; the
    corresponding `*_API_KEY` must be present in `.env`. See ADR 0006.
    """

    model_config = ConfigDict(extra="forbid")

    provider: Provider = "gemini"
    router: str
    synthesizer: str
    # Gemini 3.x thinking depth per role. None = the model's default
    # (`minimal` on Gemini 3.5 Flash-Lite). Ignored by the Anthropic
    # adapter. See ADR 0012.
    router_thinking_level: ThinkingLevel | None = None
    synthesizer_thinking_level: ThinkingLevel | None = None


class HttpConfig(BaseModel):
    """Shared HTTP-client knobs."""

    model_config = ConfigDict(extra="forbid")

    contact_email: EmailStr
    timeout_seconds: float = 15.0
    retries: int = 3


SinkName = Literal["console", "email", "sms"]


def _default_sinks() -> list[SinkName]:
    return ["console"]


class NotifyConfig(BaseModel):
    """Output sinks for the rendered Recommendation."""

    model_config = ConfigDict(extra="forbid")

    sinks: list[SinkName] = Field(default_factory=_default_sinks)


class AppConfig(BaseModel):
    """The non-secret half of settings, loaded from `config.yaml`."""

    model_config = ConfigDict(extra="forbid")

    location: LocationConfig
    subject: SubjectConfig
    climate: ClimateConfig
    knowledge: KnowledgeConfig
    research: ResearchConfig
    grounding: GroundingConfig = Field(default_factory=GroundingConfig)
    todoist: TodoistConfig = Field(default_factory=TodoistConfig)
    seed_urls: list[str] = Field(default_factory=list)
    chemicals_file: Path = Field(default=DEFAULT_CHEMICALS_PATH)
    weeds_file: Path = Field(default=DEFAULT_WEEDS_PATH)
    program_file: Path = Field(default=DEFAULT_PROGRAM_PATH)
    models: ModelsConfig
    http: HttpConfig
    notify: NotifyConfig


class Settings(BaseSettings):
    """Top-level settings: secrets from `.env`, app config from `config.yaml`.

    Both provider keys are optional at the env layer; a model validator
    enforces that whichever provider is selected in
    `config.yaml > models.provider` has its key present.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    todoist_api_token: SecretStr | None = Field(default=None, alias="TODOIST_API_TOKEN")
    nws_user_agent: str | None = Field(default=None, alias="NWS_USER_AGENT")
    lawn_agents_index_dir: Path | None = Field(default=None, alias="LAWN_AGENTS_INDEX_DIR")

    app: AppConfig
    chemicals: ChemicalsConfig = Field(default_factory=ChemicalsConfig)
    weeds: WeedsConfig = Field(default_factory=WeedsConfig)
    program: ProgramConfig = Field(default_factory=ProgramConfig)

    @model_validator(mode="after")
    def _require_key_for_provider(self) -> Self:
        provider = self.app.models.provider
        key = self.gemini_api_key if provider == "gemini" else self.anthropic_api_key
        if key is None:
            env_name = "GEMINI_API_KEY" if provider == "gemini" else "ANTHROPIC_API_KEY"
            msg = (
                f"models.provider={provider!r} but {env_name} is unset. "
                "Add it to .env (see .env.example)."
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _program_gates_reference_real_thresholds(self) -> Self:
        """Every gate's `threshold_ref` must name a real `ClimateConfig` field.

        Gates carry a field name rather than a number so thresholds stay
        single-sourced. The cost of that indirection is that a typo would
        produce a gate which silently never resolves — precisely the dead
        config this project just finished auditing out. Fail at load.
        """
        valid = set(ClimateConfig.model_fields)
        bad = {
            item.id: item.gate.threshold_ref
            for item in self.program.items
            if item.gate is not None and item.gate.threshold_ref not in valid
        }
        if bad:
            msg = (
                f"calendar gates reference unknown climate thresholds: {bad}. "
                f"Valid fields: {sorted(valid)}"
            )
            raise ValueError(msg)
        return self

    @classmethod
    def load(cls, config_path: Path = DEFAULT_CONFIG_PATH) -> Settings:
        """Load and validate settings from `.env` and the given YAML file.

        Args:
            config_path: Path to `config.yaml`. Defaults to the project root.

        Returns:
            A fully validated `Settings` instance.

        Raises:
            FileNotFoundError: If `config_path` does not exist.
            pydantic.ValidationError: If either source fails validation.
        """
        # Export `.env` to `os.environ` so libraries that read process
        # env vars directly (e.g., huggingface_hub via HF_TOKEN) pick up
        # the values. pydantic-settings reads `.env` separately into our
        # typed fields below; this is complementary, not redundant.
        #
        # We pass an explicit CWD-relative path because `load_dotenv()`
        # with no args calls `find_dotenv()`, which walks up from the
        # *calling file's directory* — so it finds the project `.env`
        # even when CWD is a test tmp path. With an explicit relative
        # path the CWD is respected, matching pydantic-settings'
        # behavior.
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=Path(".env"))

        if not config_path.exists():
            msg = f"config file not found: {config_path}"
            raise FileNotFoundError(msg)
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        app = AppConfig.model_validate(raw)
        chemicals = ChemicalsConfig()
        if app.chemicals_file.exists():
            chemicals_raw = yaml.safe_load(app.chemicals_file.read_text(encoding="utf-8")) or {}
            chemicals = ChemicalsConfig.model_validate(chemicals_raw)
        weeds = WeedsConfig()
        if app.weeds_file.exists():
            weeds_raw = yaml.safe_load(app.weeds_file.read_text(encoding="utf-8")) or {}
            weeds = WeedsConfig.model_validate(weeds_raw)
        program = ProgramConfig()
        if app.program_file.exists():
            program_raw = yaml.safe_load(app.program_file.read_text(encoding="utf-8")) or {}
            program = ProgramConfig.model_validate(program_raw)
        return cls(app=app, chemicals=chemicals, weeds=weeds, program=program)
