from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from .llm import generate_strategic_recommendations_and_mitigations


RISK_FIELDS = {
    "Financial": "financial_risk",
    "Market": "market_risk",
    "Technical": "technical_risk",
    "Operational": "operational_risk",
    "Competition & Regulatory": "competition_regulatory_risk",
}


class MitigationState(TypedDict, total=False):
    provider: str
    risk_data: dict[str, Any]
    project_context: dict[str, Any]
    market_context: dict[str, Any]
    swot_context: dict[str, Any]
    feasibility_context: dict[str, Any]
    ingested_summary: dict[str, Any]
    identified_risks: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    strategies: list[dict[str, Any]]
    executive_summary: str
    ai_provider: str
    fallback_reason: str
    validation_errors: list[str]
    retry_count: int
    workflow_steps: list[dict[str, Any]]
    workflow_status: str
    final_report: dict[str, Any]
    result: dict[str, Any]


def _upsert_step(
    steps: list[dict[str, Any]],
    key: str,
    title: str,
    subtitle: str,
    status: str,
    detail: str,
) -> list[dict[str, Any]]:
    updated = [s for s in steps if s.get("key") != key]
    updated.append({
        "key": key,
        "title": title,
        "subtitle": subtitle,
        "status": status,
        "detail": detail,
    })
    return updated


def data_ingestion(state: MitigationState) -> MitigationState:
    project = state.get("project_context", {})
    market = state.get("market_context", {})
    swot = state.get("swot_context", {})
    feasibility = state.get("feasibility_context", {})
    risk_data = state.get("risk_data", {})

    sources = ["Project Profile", "Risk Scores"]
    if market:
        sources.append("Market & Competitors")
    if swot:
        sources.append("SWOT Analysis")
    if feasibility:
        sources.append("Feasibility Assessment")

    ingested_summary = {
        "project_name": project.get("project_name", "Unnamed Project"),
        "sources_loaded": sources,
        "overall_risk_score": float(risk_data.get("overall_risk_score", 0) or 0),
    }

    steps = _upsert_step(
        state.get("workflow_steps", []),
        key="data_ingestion",
        title="Data Ingestion",
        subtitle="Collect project details and market data",
        status="completed",
        detail=f"Collected {', '.join(sources)}.",
    )

    return {
        **state,
        "ingested_summary": ingested_summary,
        "retry_count": int(state.get("retry_count", 0) or 0),
        "workflow_steps": steps,
    }


def risk_analysis(state: MitigationState) -> MitigationState:
    risk_data = state.get("risk_data", {})
    identified = []

    for category, field in RISK_FIELDS.items():
        score = float(risk_data.get(field, 0) or 0)
        if score < 35:
            level = "Low"
        elif score < 65:
            level = "Medium"
        else:
            level = "High"

        identified.append({
            "risk_category": category,
            "risk_score": round(score, 2),
            "risk_level": level,
            "priority": level in ("Medium", "High"),
        })

    priority_count = sum(1 for item in identified if item["priority"])
    steps = _upsert_step(
        state.get("workflow_steps", []),
        key="risk_analysis",
        title="Risk Analysis",
        subtitle="Evaluate business and technical risks",
        status="completed",
        detail=f"Evaluated 5 risk dimensions ({priority_count} Medium/High priority).",
    )

    return {
        **state,
        "identified_risks": identified,
        "workflow_steps": steps,
    }


def strategic_reasoning(state: MitigationState) -> MitigationState:
    retry_count = int(state.get("retry_count", 0) or 0)
    feedback = state.get("validation_errors") or None
    if feedback:
        retry_count += 1

    output = generate_strategic_recommendations_and_mitigations(
        project=state.get("project_context", {}),
        risk_data=state.get("risk_data", {}),
        identified_risks=state.get("identified_risks", []),
        market_context=state.get("market_context"),
        swot_context=state.get("swot_context"),
        feasibility_context=state.get("feasibility_context"),
        validation_feedback=feedback,
        provider=state.get("provider", "auto"),
    )

    recs = output["recommendations"]
    strats = output["strategies"]
    ai_provider = output.get("ai_provider", "Gemini")
    fallback_reason = output.get("fallback_reason", "")

    steps = _upsert_step(
        state.get("workflow_steps", []),
        key="strategic_reasoning",
        title="Strategic Reasoning",
        subtitle="Generate mitigation strategies",
        status="completed",
        detail=f"{ai_provider} generated {len(recs)} recommendations & {len(strats)} mitigation strategies.",
    )

    return {
        **state,
        "recommendations": recs,
        "strategies": strats,
        "executive_summary": output.get("executive_summary", ""),
        "ai_provider": ai_provider,
        "fallback_reason": fallback_reason,
        "retry_count": retry_count,
        "workflow_steps": steps,
    }


def validation(state: MitigationState) -> MitigationState:
    recommendations = state.get("recommendations", [])
    strategies = state.get("strategies", [])
    risks = state.get("identified_risks", [])
    errors = []

    if not isinstance(recommendations, list) or not recommendations:
        errors.append("No strategic recommendations were generated.")

    if not isinstance(strategies, list) or not strategies:
        errors.append("No mitigation strategies were generated.")
    else:
        covered = {
            str(item.get("risk_category", "")).strip().lower()
            for item in strategies
            if isinstance(item, dict)
        }

        for risk in risks:
            if risk.get("priority"):
                category = risk["risk_category"].lower()
                if category not in covered:
                    errors.append(
                        f"Missing mitigation strategy for priority risk: {risk['risk_category']}."
                    )

        for index, item in enumerate(strategies):
            if not isinstance(item, dict):
                errors.append(f"Strategy {index + 1} is invalid.")
                continue
            if not item.get("strategy"):
                errors.append(f"Strategy {index + 1} has no strategy title.")
            if not isinstance(item.get("action_steps", []), list) or not item.get("action_steps"):
                errors.append(f"Strategy {index + 1} has no action steps.")

    status = "completed" if not errors else "warning"
    detail = (
        "All priority risks and recommendations cross-checked."
        if not errors
        else f"Cross-check flagged {len(errors)} gap(s): {'; '.join(errors[:2])}"
    )

    steps = _upsert_step(
        state.get("workflow_steps", []),
        key="validation",
        title="Validation",
        subtitle="Cross-check recommendations with data",
        status=status,
        detail=detail,
    )

    return {
        **state,
        "validation_errors": errors,
        "workflow_steps": steps,
    }


def _route_after_validation(state: MitigationState) -> str:
    errors = state.get("validation_errors", [])
    retry_count = int(state.get("retry_count", 0) or 0)
    if errors and retry_count < 1:
        return "retry"
    return "report"


def report_generation(state: MitigationState) -> MitigationState:
    errors = state.get("validation_errors", [])
    strategies = state.get("strategies", [])
    recommendations = state.get("recommendations", [])
    risk_data = state.get("risk_data", {})
    project = state.get("project_context", {})
    feasibility = state.get("feasibility_context", {})

    # If a minor validation warning remains after retry (e.g., an omitted low-impact field),
    # complete the workflow while recording validation_notes unless core outputs are empty.
    core_missing = not strategies or not recommendations
    workflow_status = "failed" if core_missing else "completed"

    top_priorities = [
        r["title"] for r in recommendations if r.get("priority") in ("Critical", "High")
    ][:3]

    final_report = {
        "project_name": project.get("project_name", ""),
        "ai_provider": state.get("ai_provider", "Gemini"),
        "fallback_reason": state.get("fallback_reason", ""),
        "overall_risk_score": float(risk_data.get("overall_risk_score", 0) or 0),
        "risk_level": risk_data.get("risk_level", "Medium"),
        "success_probability": float(risk_data.get("success_probability_indicator", 0) or 0),
        "feasibility_score": feasibility.get("feasibility_score"),
        "executive_summary": state.get("executive_summary", ""),
        "top_priorities": top_priorities,
        "recommendation_count": len(recommendations),
        "strategy_count": len(strategies),
        "validation_passed": len(errors) == 0,
        "validation_notes": errors,
    }

    steps = _upsert_step(
        state.get("workflow_steps", []),
        key="report_generation",
        title="Report Generation",
        subtitle="Create final assessment report",
        status="completed" if workflow_status == "completed" else "failed",
        detail=f"Compiled final report with {len(recommendations)} recommendations & {len(strategies)} strategies.",
    )

    result = {
        "identified_risks": state.get("identified_risks", []),
        "recommendations": recommendations,
        "strategies": strategies,
        "ai_provider": state.get("ai_provider", "Gemini"),
        "workflow_status": workflow_status,
        "workflow_steps": steps,
        "final_report": final_report,
        "validation_errors": errors,
    }

    return {
        **state,
        "workflow_status": workflow_status,
        "workflow_steps": steps,
        "final_report": final_report,
        "result": result,
    }


# Build the 5-step LangGraph Agent Workflow
workflow = StateGraph(MitigationState)

workflow.add_node("data_ingestion", data_ingestion)
workflow.add_node("risk_analysis", risk_analysis)
workflow.add_node("strategic_reasoning", strategic_reasoning)
workflow.add_node("validation", validation)
workflow.add_node("report_generation", report_generation)

workflow.set_entry_point("data_ingestion")

workflow.add_edge("data_ingestion", "risk_analysis")
workflow.add_edge("risk_analysis", "strategic_reasoning")
workflow.add_edge("strategic_reasoning", "validation")
workflow.add_conditional_edges(
    "validation",
    _route_after_validation,
    {
        "retry": "strategic_reasoning",
        "report": "report_generation",
    },
)
workflow.add_edge("report_generation", END)

mitigation_app = workflow.compile()


def run_mitigation_graph(
    risk_data: dict,
    project_context: dict | None = None,
    market_context: dict | None = None,
    swot_context: dict | None = None,
    feasibility_context: dict | None = None,
    provider: str = "auto",
) -> dict:
    final_state = mitigation_app.invoke({
        "provider": provider,
        "risk_data": risk_data,
        "project_context": project_context or {},
        "market_context": market_context or {},
        "swot_context": swot_context or {},
        "feasibility_context": feasibility_context or {},
    })

    result = final_state.get("result", {})

    if result.get("workflow_status") != "completed":
        errors = "; ".join(result.get("validation_errors", []))
        raise ValueError(errors or "Mitigation workflow failed.")

    return result
