"""Forward-looking annual / monthly planner.

Generates a schedule for the configured cultivar + location over the
requested time window. Both `plan_month` and `plan_year` return a
`Recommendation` whose `monthly_actions` carry the scheduled items,
with `earliest` / `latest` dates and conditional gates expressing
when each action belongs.

The never-guess guardrail (ADR 0003) applies — chemical actions still
require citations. Re-prompt + refuse follows the same pattern as the
orchestrator.

The planner shares `fetch_conditions` and `safe_retrieve` with the
orchestrator (via private imports) so condition gathering stays in
one place; it has its own planner-specific system prompt at
`prompts/planner.md`.
"""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from lawn_agents import bridges, synthesis
from lawn_agents.agents import drought, knowledge, soiltemp, weather
from lawn_agents.llm import build_chat_model
from lawn_agents.logging import get_logger
from lawn_agents.models import Recommendation
from lawn_agents.orchestrator import (
    fetch_conditions,
    safe_retrieve,
    thresholds_block,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from lawn_agents.config import (
        AppConfig,
        ClimateConfig,
        GroundingConfig,
        Settings,
        SourceTiersConfig,
    )
    from lawn_agents.llm import ChatModel
    from lawn_agents.models import (
        ChemicalsConfig,
        Conditions,
        DroughtSnapshot,
        Passage,
        SoilSnapshot,
        WeatherSnapshot,
        WeedAlias,
        WeedsConfig,
    )

log = get_logger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"

PlanScope = Literal["month", "year"]


def plan_month(
    year: int,
    month: int,
    settings: Settings,
    *,
    synthesizer: ChatModel | None = None,
    weather_fn: Callable[[AppConfig], WeatherSnapshot | None] | None = None,
    soil_fn: Callable[[AppConfig], SoilSnapshot | None] | None = None,
    drought_fn: Callable[[AppConfig], DroughtSnapshot | None] | None = None,
    retrieve_fn: Callable[[str, AppConfig], list[Passage]] | None = None,
) -> Recommendation:
    """Plan every action that should land within the named month.

    Args:
        year: Target year, e.g. 2026.
        month: Target month (1-12).
        settings: Validated settings.
        synthesizer: Override for the synthesizer `ChatModel` (tests).
        weather_fn: Override for the weather fetcher.
        soil_fn: Override for the soil-temp fetcher.
        drought_fn: Override for the drought fetcher.
        retrieve_fn: Override for the RAG retrieval call.

    Returns:
        A validated `Recommendation` whose `monthly_actions` populate
        the schedule, or a refusal if the never-guess guardrail
        rejected the synthesizer's draft twice in a row.
    """
    if not 1 <= month <= 12:
        msg = f"month must be 1..12, got {month}"
        raise ValueError(msg)
    month_name = calendar.month_name[month]
    target = f"{year}-{month:02d} ({month_name} {year})"
    query = _planner_retrieval_query(
        settings.app, scope="month", target_label=f"{month_name} {year}"
    )
    return _plan(
        scope="month",
        target=target,
        retrieval_query=query,
        settings=settings,
        synthesizer=synthesizer,
        weather_fn=weather_fn,
        soil_fn=soil_fn,
        drought_fn=drought_fn,
        retrieve_fn=retrieve_fn,
    )


def plan_year(
    year: int,
    settings: Settings,
    *,
    synthesizer: ChatModel | None = None,
    weather_fn: Callable[[AppConfig], WeatherSnapshot | None] | None = None,
    soil_fn: Callable[[AppConfig], SoilSnapshot | None] | None = None,
    drought_fn: Callable[[AppConfig], DroughtSnapshot | None] | None = None,
    retrieve_fn: Callable[[str, AppConfig], list[Passage]] | None = None,
) -> Recommendation:
    """Plan a year of actions month-by-month."""
    target = str(year)
    query = _planner_retrieval_query(settings.app, scope="year", target_label=str(year))
    return _plan(
        scope="year",
        target=target,
        retrieval_query=query,
        settings=settings,
        synthesizer=synthesizer,
        weather_fn=weather_fn,
        soil_fn=soil_fn,
        drought_fn=drought_fn,
        retrieve_fn=retrieve_fn,
    )


# --- internals -------------------------------------------------------------


def _plan(
    *,
    scope: PlanScope,
    target: str,
    retrieval_query: str,
    settings: Settings,
    synthesizer: ChatModel | None,
    weather_fn: Callable[[AppConfig], WeatherSnapshot | None] | None,
    soil_fn: Callable[[AppConfig], SoilSnapshot | None] | None,
    drought_fn: Callable[[AppConfig], DroughtSnapshot | None] | None,
    retrieve_fn: Callable[[str, AppConfig], list[Passage]] | None,
) -> Recommendation:
    """Shared body for `plan_month` and `plan_year`."""
    synth_chat = synthesizer or build_chat_model("synthesizer", settings)
    wfn: Callable[[AppConfig], WeatherSnapshot | None] = weather_fn or weather.snapshot
    sfn: Callable[[AppConfig], SoilSnapshot | None] = soil_fn or soiltemp.snapshot
    dfn: Callable[[AppConfig], DroughtSnapshot | None] = drought_fn or drought.snapshot
    rfn: Callable[[str, AppConfig], list[Passage]] = retrieve_fn or knowledge.retrieve

    log.info("planner.start", scope=scope, target=target, query=retrieval_query)

    conditions = fetch_conditions(settings.app, wfn, sfn, dfn)
    weed_matches = bridges.detect_weeds_in_question(target, settings.weeds)
    expanded_query = bridges.expand_query_with_weed_aliases(retrieval_query, weed_matches)
    passages = safe_retrieve(expanded_query, settings.app, rfn)

    return _synthesize_plan_with_guardrail(
        scope=scope,
        target=target,
        conditions=conditions,
        passages=passages,
        chemicals=settings.chemicals,
        weeds=settings.weeds,
        tiers=settings.app.knowledge.source_tiers,
        climate=settings.app.climate,
        grounding_config=settings.app.grounding,
        weed_matches=weed_matches,
        synthesizer=synth_chat,
    )


def _planner_retrieval_query(config: AppConfig, *, scope: PlanScope, target_label: str) -> str:
    """Build a retrieval query covering the cultivar + climate + target."""
    cultivar = config.subject.cultivar
    state = config.location.state
    coastal = "coastal" if config.location.coastal else "inland"
    when = f"in {target_label}" if scope == "month" else f"throughout {target_label}"
    return (
        f"{cultivar} lawn care {when} for {coastal} {state}: "
        "fertilizer, pre-emergent, post-emergent, insecticide, fungicide, "
        "mowing, irrigation, and micronutrient timing."
    )


def _synthesize_plan_with_guardrail(
    *,
    scope: PlanScope,
    target: str,
    conditions: Conditions,
    passages: list[Passage],
    chemicals: ChemicalsConfig,
    weeds: WeedsConfig,
    tiers: SourceTiersConfig,
    climate: ClimateConfig,
    grounding_config: GroundingConfig,
    weed_matches: dict[str, WeedAlias] | None = None,
    synthesizer: ChatModel,
) -> Recommendation:
    weed_matches = (
        weed_matches
        if weed_matches is not None
        else bridges.detect_weeds_in_question(target, weeds)
    )
    user_prompt = _planner_user_prompt(
        scope,
        target,
        conditions,
        passages,
        tiers,
        climate,
        bridges.brand_bridge_text(bridges.detect_brands_in_question(target, chemicals)),
        bridges.weed_bridge_text(weed_matches),
    )
    return synthesis.synthesize_with_guardrails(
        system=_load_prompt("planner.md"),
        user_prompt=user_prompt,
        passages=passages,
        chemicals=chemicals,
        grounding_config=grounding_config,
        synthesizer=synthesizer,
        log_prefix="planner",
        refusal=_refusal,
        schema_failure_reason=(
            "planner output failed schema validation twice; refusing rather than "
            "fabricating a recommendation"
        ),
        grounding_failure_reason=(
            "The retrieved sources do not support the chemical recommendations "
            "in this plan, twice in a row. Refusing rather than scheduling a "
            "product the sources do not discuss."
        ),
    )


def _planner_user_prompt(
    scope: PlanScope,
    target: str,
    conditions: Conditions,
    passages: list[Passage],
    tiers: SourceTiersConfig,
    climate: ClimateConfig,
    brand_bridge: str = "",
    weed_bridge: str = "",
) -> str:
    # as_of is already in the lawn's timezone (orchestrator), so the
    # prompt's <today> and conditions.as_of can never disagree (#91).
    now = conditions.as_of.date().isoformat()
    bridges = "\n\n".join(b for b in (brand_bridge, weed_bridge) if b)
    bridge_block = f"\n\n{bridges}" if bridges else ""
    return (
        f"<today>{now}</today>\n\n"
        f'<plan_target scope="{scope}">{target}</plan_target>{bridge_block}\n\n'
        f"<conditions>\n{conditions.model_dump_json(indent=2)}\n</conditions>\n\n"
        f"{thresholds_block(climate)}\n\n"
        f"<sources>\n{knowledge.format_sources(passages, tiers)}\n</sources>"
    )


def _load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def _refusal(reason: str) -> Recommendation:
    return Recommendation(
        headline="Unable to produce a plan.",
        conditions_summary="",
        refused=True,
        refusal_reason=reason,
    )
