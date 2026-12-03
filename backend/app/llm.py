
import os
import json
import re
from pathlib import Path
import requests
from dotenv import load_dotenv
from google import genai

def _load_env():
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=True)
    else:
        load_dotenv(override=True)

def get_client():
    _load_env()
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

PROMPT = """You are a market research analyst. Analyse this project and respond with JSON only.

Project: {project_name} ({project_type})
Industry: {industry} | Business model: {business_model}
Target market: {target_market} | Budget: ${budget}
Description: {description}

Return exactly this JSON shape:
{{
  "market": {{
    "tam": "e.g. $2.4B",
    "sam": "e.g. $850M",
    "som": "e.g. $12M",
    "growth_rate": "e.g. 8.2% CAGR",
    "summary": "2-3 sentence market overview",
    "trends": [
      {{"year": 2022, "market_size_usd_bn": 1.8}}
    ],
    "opportunities": ["..."],
    "challenges": ["..."]
  }},
  "competitors": [
    {{
      "competitor_name": "...",
      "competitor_type": "direct or indirect",
      "market_position": "1-2 sentences",
      "competitive_risk": "Low, Medium or High"
    }}
  ]
}}

Give trends for 2022-2026 and 3-5 real, existing competitors.
All figures are estimates. Do not invent real-world facts."""

RISK_PROMPT = """You are an elite venture capitalist and startup failure risk assessment expert.
Analyse the failure probability, strategic risks, and SWOT for this project. Respond with JSON only.

Project: {project_name} ({project_type})
Industry: {industry} | Business model: {business_model}
Target market: {target_market} | Budget: ${budget}
Description: {description}
{market_context}

Return exactly this JSON structure:
{{
  "overall_risk_score": 72,
  "risk_level": "High Risk",
  "success_probability": 35,
  "feasibility_score": 42,
  "feasibility_status": "Moderate Feasibility with Significant Improvements Needed",
  "financial_sustainability": 38,
  "team_capability": 50,
  "competitive_advantage": 35,
  "resource_availability": 65,
  "key_risk_factors": [
    {{
      "factor": "Team Expertise",
      "description": "Limited technical and execution experience for target project scope"
    }},
    {{
      "factor": "Innovation Gap",
      "description": "Lack of high-defensibility IP or proprietary moat against incumbents"
    }},
    {{
      "factor": "Capital Runway",
      "description": "Budget may be insufficient for high customer acquisition cost in this market"
    }}
  ],
  "swot": {{
    "strengths": [
      "Unique value proposition tailored for modern user needs",
      "Agile execution structure and low initial operational overhead",
      "Early mover advantage in regional niche segment"
    ],
    "weaknesses": [
      "Limited marketing budget relative to category leaders",
      "Low initial brand awareness and customer trust",
      "Dependency on third-party service providers and key personnel"
    ],
    "opportunities": [
      "Rapidly rising market demand and digitization trends",
      "Potential strategic distribution partnerships",
      "Expansion into adjacent vertical offerings"
    ],
    "threats": [
      "Aggressive price competition from well-funded incumbents",
      "Rapidly changing technology landscape and consumer preferences",
      "Evolving regulatory compliance and platform dependency risks"
    ]
  }}
}}

Guidelines:
1. overall_risk_score: Integer from 0 to 100 (higher means higher risk of failure).
2. risk_level: One of "Low Risk" (0-30), "Moderate Risk" (31-50), "High Risk" (51-70), "Critical Risk" (71-100).
3. success_probability: Integer from 5 to 95 (percentage chance of commercial success).
4. feasibility_score: Integer from 0 to 100.
5. feasibility_status: A 1-sentence assessment summarizing overall feasibility.
6. Assessment metrics (financial_sustainability, team_capability, competitive_advantage, resource_availability): Each an integer from 0 to 100.
7. key_risk_factors: 3 to 5 realistic risk factors with short explanation.
8. swot: 3 to 5 clear, insightful bullet points for each category (strengths, weaknesses, opportunities, threats).
All figures and evaluations must be customized to the specific industry, business model, and project details."""

def _execute_gemini_call(prompt: str, format_config: dict | None = None) -> dict:
    client = get_client()
    primary_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    models_to_try = [primary_model]
    for fallback in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash"]:
        if fallback not in models_to_try:
            models_to_try.append(fallback)

    response_text = None
    last_error = None

    for model_name in models_to_try:
        # Try interactions.create first if available
        if hasattr(client, "interactions"):
            try:
                kwargs = {"model": model_name, "input": prompt}
                if format_config:
                    kwargs["response_format"] = format_config
                resp = client.interactions.create(**kwargs)
                if resp and getattr(resp, "output_text", None):
                    response_text = resp.output_text
                    break
            except Exception as e:
                last_error = e

        # Fallback to models.generate_content
        if hasattr(client, "models"):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                if resp and getattr(resp, "text", None):
                    response_text = resp.text
                    break
            except Exception as e:
                last_error = e

    if not response_text:
        raise last_error or RuntimeError("All Gemini model attempts failed to produce output.")

    return _parse_json_response(response_text)


def _parse_json_response(response_text: str) -> dict:
    cleaned = response_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1)

    return json.loads(cleaned)


def _execute_openai_call(prompt: str) -> dict:
    _load_env()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model_name,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You are a senior startup strategy and risk mitigation advisor. Respond with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60,
    )
    if not resp.ok:
        raise RuntimeError(f"OpenAI API error ({resp.status_code}): {resp.text[:300]}")

    payload = resp.json()
    content = payload["choices"][0]["message"]["content"]
    return _parse_json_response(content)


def _execute_llm_call(prompt: str, provider: str = "auto", format_config: dict | None = None) -> tuple[dict, str]:
    _load_env()
    provider_norm = (provider or "auto").strip().lower()

    if provider_norm == "openai":
        return _execute_openai_call(prompt), "OpenAI"

    if provider_norm == "gemini":
        return _execute_gemini_call(prompt, format_config=format_config), "Gemini"

    # Auto mode: try Gemini first, fallback to OpenAI if available
    errors = []
    if os.environ.get("GEMINI_API_KEY"):
        try:
            return _execute_gemini_call(prompt, format_config=format_config), "Gemini"
        except Exception as exc:
            errors.append(f"Gemini: {exc}")

    if os.environ.get("OPENAI_API_KEY"):
        try:
            return _execute_openai_call(prompt), "OpenAI"
        except Exception as exc:
            errors.append(f"OpenAI: {exc}")

    raise RuntimeError(" ; ".join(errors) if errors else "No LLM API key (GEMINI_API_KEY or OPENAI_API_KEY) configured.")

def analyse_market(project) -> dict:
    prompt = PROMPT.format(
        project_name=project.project_name,
        project_type=project.project_type,
        industry=project.industry,
        business_model=project.business_model,
        target_market=project.target_market,
        budget=project.budget,
        description=project.description
    )

    format_config = {
        "type": "text",
        "mime_type": "application/json",
        "schema": {
            "type": "object",
            "properties": {
                "market": {
                    "type": "object",
                    "properties": {
                        "tam": {"type": "string"},
                        "sam": {"type": "string"},
                        "som": {"type": "string"},
                        "growth_rate": {"type": "string"},
                        "summary": {"type": "string"},
                        "trends": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "year": {"type": "integer"},
                                    "market_size_usd_bn": {"type": "number"}
                                },
                                "required": ["year", "market_size_usd_bn"]
                            }
                        },
                        "opportunities": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "challenges": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    },
                    "required": [
                        "tam", "sam", "som", "growth_rate",
                        "summary", "trends", "opportunities", "challenges"
                    ]
                },
                "competitors": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "competitor_name": {"type": "string"},
                            "competitor_type": {"type": "string"},
                            "market_position": {"type": "string"},
                            "competitive_risk": {"type": "string"}
                        },
                        "required": [
                            "competitor_name", "competitor_type",
                            "market_position", "competitive_risk"
                        ]
                    }
                }
            },
            "required": ["market", "competitors"]
        }
    }

    return _execute_gemini_call(prompt, format_config)

SWOT_PROMPT = """You are a senior strategic business consultant.
Perform a thorough, realistic SWOT Analysis for this project based on real market conditions and competitive landscape. Respond with JSON only.

Project: {project_name} ({project_type})
Industry: {industry} | Business model: {business_model}
Target market: {target_market} | Budget: ${budget}
Description: {description}
{market_context}

Return exactly this JSON structure:
{{
  "strengths": [
    "e.g. Unique technological algorithm providing 2x faster results",
    "e.g. Agile team with low burn rate"
  ],
  "weaknesses": [
    "e.g. Limited initial marketing budget compared to established players",
    "e.g. Lack of proven brand trust in enterprise segment"
  ],
  "opportunities": [
    "e.g. Rapidly growing demand in underserved regional markets",
    "e.g. Strategic partnership possibilities with existing vendors"
  ],
  "threats": [
    "e.g. Entrenched incumbents with significant price-slashing capability",
    "e.g. Shifting regulatory compliances"
  ],
  "summary": "A concise 2-sentence executive summary of the SWOT findings."
}}

Give 3 to 5 realistic, concrete bullet points for each quadrant."""

FEASIBILITY_PROMPT = """You are an expert technical and operational project feasibility auditor.
Assess the feasibility of this project covering Resources, Timeline, Advantages, Proofs, and Overall Feasibility. Respond with JSON only.

Project: {project_name} ({project_type})
Industry: {industry} | Business model: {business_model}
Target market: {target_market} | Budget: ${budget}
Description: {description}
{market_context}

Return exactly this JSON structure:
{{
  "resources": "Detail key human capital, cloud infrastructure, domain expertise, and tools needed vs budget adequacy.",
  "timeline": "Estimated realistic timeline to MVP and market launch (e.g. 3-6 months prototype, 6-12 months launch).",
  "advantages": "Core defensible competitive advantages and value propositions that make this feasible.",
  "proofs": "Market validations, proof of concept signals, consumer adoption indicators or comparable success cases.",
  "feasibility_score": 74.5,
  "feasibility_status": "High Feasibility with Strong Market Potential"
}}

Guidelines:
1. feasibility_score: Number between 0 and 100.
2. feasibility_status: Brief status like 'High Feasibility', 'Moderate Feasibility with Significant Improvements Needed', etc.
3. Be realistic based on budget and complexity."""

RISK_INPUTS_ESTIMATE_PROMPT = """You are an expert venture analyst evaluating startup risk parameters on a 1 to 5 scale (1 = lowest/worst, 5 = highest/best/most favorable).
Evaluate these 7 parameters for the given project:

Project: {project_name} ({project_type})
Industry: {industry} | Business model: {business_model}
Target market: {target_market} | Budget: ${budget}
Description: {description}

Return JSON with 7 integers between 1 and 5:
{{
  "budget_adequacy": 3,
  "market_validation": 3,
  "technical_readiness": 3,
  "team_experience": 3,
  "resource_availability": 3,
  "competition_intensity": 4,
  "regulatory_complexity": 2
}}"""

def generate_swot(project) -> dict:
    market_context = ""
    if getattr(project, "market_analysis", None):
        m = project.market_analysis
        market_context = f"\nMarket Summary: {m.summary} | Growth Rate: {m.growth_rate}"
        if getattr(project, "competitors", None):
            comps = ", ".join([c.competitor_name for c in project.competitors[:4]])
            market_context += f"\nKnown Competitors: {comps}"

    prompt = SWOT_PROMPT.format(
        project_name=project.project_name,
        project_type=project.project_type,
        industry=project.industry,
        business_model=project.business_model,
        target_market=project.target_market,
        budget=project.budget,
        description=project.description,
        market_context=market_context
    )

    format_config = {
        "type": "text",
        "mime_type": "application/json",
        "schema": {
            "type": "object",
            "properties": {
                "strengths": {"type": "array", "items": {"type": "string"}},
                "weaknesses": {"type": "array", "items": {"type": "string"}},
                "opportunities": {"type": "array", "items": {"type": "string"}},
                "threats": {"type": "array", "items": {"type": "string"}},
                "summary": {"type": "string"}
            },
            "required": ["strengths", "weaknesses", "opportunities", "threats", "summary"]
        }
    }

    return _execute_gemini_call(prompt, format_config)

def generate_feasibility(project) -> dict:
    market_context = ""
    if getattr(project, "market_analysis", None):
        m = project.market_analysis
        market_context = f"\nMarket Summary: {m.summary} | Growth Rate: {m.growth_rate}"

    prompt = FEASIBILITY_PROMPT.format(
        project_name=project.project_name,
        project_type=project.project_type,
        industry=project.industry,
        business_model=project.business_model,
        target_market=project.target_market,
        budget=project.budget,
        description=project.description,
        market_context=market_context
    )

    format_config = {
        "type": "text",
        "mime_type": "application/json",
        "schema": {
            "type": "object",
            "properties": {
                "resources": {"type": "string"},
                "timeline": {"type": "string"},
                "advantages": {"type": "string"},
                "proofs": {"type": "string"},
                "feasibility_score": {"type": "number"},
                "feasibility_status": {"type": "string"}
            },
            "required": ["resources", "timeline", "advantages", "proofs", "feasibility_score", "feasibility_status"]
        }
    }

    return _execute_gemini_call(prompt, format_config)

def estimate_risk_inputs(project) -> dict:
    prompt = RISK_INPUTS_ESTIMATE_PROMPT.format(
        project_name=project.project_name,
        project_type=project.project_type,
        industry=project.industry,
        business_model=project.business_model,
        target_market=project.target_market,
        budget=project.budget,
        description=project.description
    )

    try:
        res = _execute_gemini_call(prompt)
        keys = ["budget_adequacy", "market_validation", "technical_readiness", "team_experience", "resource_availability", "competition_intensity", "regulatory_complexity"]
        return {k: max(1, min(5, int(res.get(k, 3)))) for k in keys}
    except Exception:
        return {
            "budget_adequacy": 3,
            "market_validation": 3,
            "technical_readiness": 3,
            "team_experience": 3,
            "resource_availability": 3,
            "competition_intensity": 3,
            "regulatory_complexity": 2
        }

def _normalize_priority(raw: str) -> str:
    val = str(raw or "").strip().lower()
    if "crit" in val:
        return "Critical"
    if "high" in val:
        return "High"
    if "low" in val:
        return "Low"
    return "Medium"


def _derive_impact_level(raw: str, risk_score: float) -> str:
    val = str(raw or "").strip().lower()
    if "crit" in val or risk_score >= 75:
        return "Critical Impact"
    if "high" in val or risk_score >= 55:
        return "High Impact"
    if "low" in val or risk_score < 35:
        return "Low Impact"
    return "Medium Impact"


def _normalize_risk_category(raw: str) -> str:
    val = str(raw or "").strip().lower()
    if "fin" in val or "budget" in val or "cost" in val:
        return "Financial"
    if "mark" in val or "comp" in val or "reg" in val:
        if "comp" in val or "reg" in val:
            return "Competition & Regulatory"
        return "Market"
    if "tech" in val or "arch" in val or "eng" in val:
        return "Technical"
    if "op" in val or "team" in val or "hire" in val or "resourc" in val:
        return "Operational"
    return raw.strip() or "Market"


def _build_rule_based_recommendations_and_mitigations(
    project: dict,
    risk_data: dict,
    identified_risks: list,
    market_context: dict | None = None,
    feasibility_context: dict | None = None,
    fallback_reason: str = "",
) -> dict:
    name = project.get("project_name") or "this project"
    industry = project.get("industry") or "target"
    model = project.get("business_model") or "business"
    target = project.get("target_market") or "target customers"
    budget = project.get("budget")
    budget_text = f"${budget:,.0f}" if isinstance(budget, (int, float)) else "current budget"

    risk_templates = {
        "Financial": {
            "risk_title": "Budget Constraints",
            "strategy": "Revenue Acceleration & Runway Control",
            "description": f"Extend {name}'s {budget_text} runway with milestone-gated spending and early {model} pre-sales.",
            "action_steps": [
                "Set monthly burn-rate guardrails and defer non-core infrastructure expenses",
                f"Introduce paid pilot or early-access pricing for {target}",
                "Prepare a 12-18 month capital extension plan (grants, angels, or strategic partners)",
            ],
            "expected_outcome": "Improved cash-flow visibility and reduced capital exhaustion risk",
            "rec_title": "Secure Additional Funding",
            "rec_desc": f"Extend runway through staged {budget_text} allocation, early pilot revenue, or strategic investment.",
        },
        "Market": {
            "risk_title": "Market Adoption & Competition",
            "strategy": "Differentiation Strategy",
            "description": f"Sharpen {name}'s positioning in {industry} by validating a narrow high-pain workflow for {target}.",
            "action_steps": [
                f"Conduct structured discovery interviews with 15-20 {target} buyers",
                "Launch a focused MVP solving one measurable bottleneck better than incumbents",
                "Track activation and retention cohorts weekly before scaling acquisition spend",
            ],
            "expected_outcome": "Stronger product-market fit and lower customer acquisition waste",
            "rec_title": "Develop MVP First",
            "rec_desc": f"Validate demand in {target} with a lean MVP before committing to full-scale buildout.",
        },
        "Technical": {
            "risk_title": "Technical Execution Complexity",
            "strategy": "Modular Architecture & Prototyping",
            "description": f"De-risk {name}'s core engineering milestones using proven managed services and iterative QA.",
            "action_steps": [
                "Build an end-to-end proof-of-concept for the riskiest technical dependency first",
                "Adopt managed cloud/AI APIs instead of custom infrastructure where feasible",
                "Add automated regression tests and observability before pilot onboarding",
            ],
            "expected_outcome": "Faster delivery predictability and fewer production bottlenecks",
            "rec_title": "De-Risk Core Architecture",
            "rec_desc": "Validate the highest-risk technical components with a time-boxed prototype and managed services.",
        },
        "Operational": {
            "risk_title": "Team & Execution Gap",
            "strategy": "Strategic Hiring & Partnerships",
            "description": f"Close skill and delivery gaps for {name} through targeted advisors, fractional talent, and automation.",
            "action_steps": [
                f"Bring in a domain advisor experienced in {industry} {model} go-to-market",
                "Automate repetitive onboarding, testing, and reporting workflows",
                "Define bi-weekly delivery KPIs with clear ownership across product and growth",
            ],
            "expected_outcome": "Higher execution velocity without bloating fixed headcount",
            "rec_title": "Build Strategic Partnership",
            "rec_desc": f"Partner with established {industry} players or advisors to accelerate distribution and credibility.",
        },
        "Competition & Regulatory": {
            "risk_title": "Competitive & Compliance Pressure",
            "strategy": "Compliance & Moat Building",
            "description": f"Protect {name} in {industry} through proactive compliance readiness and workflow lock-in.",
            "action_steps": [
                f"Map key {industry} regulatory and data-privacy requirements prior to launch",
                "Differentiate on vertical integrations and switching-cost workflows rather than price",
                "Monitor top competitors' pricing and feature shifts monthly",
            ],
            "expected_outcome": "Lower regulatory delay risk and stronger competitive defensibility",
            "rec_title": "Strengthen Competitive Moat",
            "rec_desc": f"Establish vertical specialization and early compliance readiness to stand out in {industry}.",
        },
    }

    sorted_risks = sorted(
        [r for r in identified_risks if isinstance(r, dict)],
        key=lambda x: float(x.get("risk_score", 0) or 0),
        reverse=True,
    )

    strategies = []
    recommendations = []

    for r in sorted_risks:
        category = _normalize_risk_category(r.get("risk_category", "Market"))
        score = round(float(r.get("risk_score", 0) or 0), 2)
        level = r.get("risk_level", "Medium")
        is_priority = r.get("priority", score >= 35)
        tpl = risk_templates.get(category, risk_templates["Market"])

        if is_priority or not strategies:
            impact = _derive_impact_level("", score)
            strategies.append({
                "risk_title": tpl["risk_title"],
                "risk_category": category,
                "risk_score": score,
                "risk_level": level,
                "impact_level": impact,
                "strategy": tpl["strategy"],
                "description": tpl["description"],
                "action_steps": tpl["action_steps"],
                "expected_outcome": tpl["expected_outcome"],
            })

        if len(recommendations) < 4:
            prio = "Critical" if score >= 70 else "High" if score >= 50 else "Medium"
            recommendations.append({
                "title": tpl["rec_title"],
                "priority": prio,
                "description": tpl["rec_desc"],
                "category": category,
                "rationale": f"Derived from {category} risk score ({score}%).",
            })

    overall = float(risk_data.get("overall_risk_score", 0) or 0)
    risk_level = risk_data.get("risk_level", "Medium")
    feas_text = ""
    if feasibility_context and feasibility_context.get("feasibility_score") is not None:
        feas_text = f" Feasibility sits at {feasibility_context['feasibility_score']}%."
    mkt_text = ""
    if market_context and market_context.get("growth_rate"):
        mkt_text = f" Target market growth is {market_context['growth_rate']}."

    return {
        "ai_provider": "Rule-Based Fallback",
        "fallback_reason": fallback_reason,
        "recommendations": recommendations,
        "strategies": strategies,
        "executive_summary": (
            f"{name} carries an overall {risk_level} risk score ({overall}%).{feas_text}{mkt_text} "
            f"Focusing on the top {len(strategies)} risk mitigations and staged MVP validation provides the clearest path to lowering failure exposure."
        ),
    }


def generate_strategic_recommendations_and_mitigations(
    project: dict,
    risk_data: dict,
    identified_risks: list,
    market_context: dict | None = None,
    swot_context: dict | None = None,
    feasibility_context: dict | None = None,
    validation_feedback: list[str] | None = None,
    provider: str = "auto",
) -> dict:
    project_context = {
        "project_name": project.get("project_name", ""),
        "project_type": project.get("project_type", ""),
        "industry": project.get("industry", ""),
        "business_model": project.get("business_model", ""),
        "budget": project.get("budget", ""),
        "target_market": project.get("target_market", ""),
        "description": project.get("description", ""),
    }

    feedback_block = ""
    if validation_feedback:
        feedback_block = (
            "\nPREVIOUS VALIDATION FEEDBACK TO FIX:\n"
            + json.dumps(validation_feedback, default=str)
        )

    prompt = f"""
You are a principal startup strategist, venture advisor, and risk mitigation architect.

Using the full project intelligence below, generate:
1. "recommendations": 4 to 6 high-impact strategic recommendations & improvement suggestions prioritized as Critical, High, or Medium.
2. "strategies": Targeted risk mitigation strategies addressing every Medium/High risk factor (covering Financial, Market, Technical, Operational, and Competition & Regulatory where relevant).
3. "executive_summary": A crisp 2-3 sentence strategic reasoning summary explaining how the recommendations lower failure risk and improve viability.

PROJECT DETAILS:
{json.dumps(project_context, default=str)}

RISK SCORES:
{json.dumps(risk_data, default=str)}

IDENTIFIED RISKS:
{json.dumps(identified_risks, default=str)}

MARKET CONTEXT:
{json.dumps(market_context or {}, default=str)}

SWOT CONTEXT:
{json.dumps(swot_context or {}, default=str)}

FEASIBILITY CONTEXT:
{json.dumps(feasibility_context or {}, default=str)}
{feedback_block}

Return ONLY valid JSON matching this exact shape:
{{
  "recommendations": [
    {{
      "title": "Secure Additional Funding",
      "priority": "Critical",
      "description": "Extend runway to 18 months through seed/Series A round or strategic partnership.",
      "category": "Financial",
      "rationale": "Addresses capital runway exposure relative to target market acquisition cost."
    }}
  ],
  "strategies": [
    {{
      "risk_title": "High Competition",
      "risk_category": "Market",
      "risk_score": 72,
      "risk_level": "High",
      "impact_level": "High Impact",
      "strategy": "Differentiation Strategy",
      "description": "Focus on unique AI capabilities and vertical specialization to stand out from competitors.",
      "action_steps": [
        "Define 2 defensible niche workflows",
        "Run structured customer discovery interviews",
        "Ship vertical-specific benchmark case studies"
      ],
      "expected_outcome": "Stronger market positioning and reduced price-based churn"
    }}
  ],
  "executive_summary": "Prioritizing capital efficiency, niche differentiation, and staged MVP validation directly mitigates the highest failure drivers."
}}

IMPORTANT RULES:
1. "recommendations" must have 4 to 6 distinct, actionable items with priority in ["Critical", "High", "Medium", "Low"], concise title (2-5 words), and clear 1-2 sentence description.
2. "strategies" must cover every Medium and High risk in IDENTIFIED RISKS (or preventive strategies if all are Low).
3. "risk_category" must be one of: "Financial", "Market", "Technical", "Operational", "Competition & Regulatory".
4. "risk_title" should be a sharp 2-4 word risk label (e.g., "High Competition", "Budget Constraints", "Team Skills Gap", "Architecture Scalability").
5. "impact_level" must be one of: "Critical Impact", "High Impact", "Medium Impact", "Low Impact".
6. "strategy" should be a concise 2-4 word strategy name (e.g., "Differentiation Strategy", "Revenue Acceleration", "Strategic Hiring").
7. Give 2 to 4 practical action_steps per strategy and a realistic expected_outcome.
8. Tailor every item specifically to the project's industry, budget, target market, and risks. Do not claim risks will disappear completely.
"""

    provider_norm = (provider or "auto").strip().lower()
    try:
        response, used_provider = _execute_llm_call(prompt, provider=provider_norm)
    except Exception as exc:
        if provider_norm == "auto":
            return _build_rule_based_recommendations_and_mitigations(
                project=project,
                risk_data=risk_data,
                identified_risks=identified_risks,
                market_context=market_context,
                feasibility_context=feasibility_context,
                fallback_reason=str(exc),
            )
        raise

    raw_recs = response.get("recommendations", []) if isinstance(response, dict) else []
    raw_strats = response.get("strategies", []) if isinstance(response, dict) else []
    exec_summary = str(response.get("executive_summary", "")).strip() if isinstance(response, dict) else ""

    risk_lookup = {
        item["risk_category"].lower(): item
        for item in identified_risks
        if isinstance(item, dict) and item.get("risk_category")
    }

    normalized_recs = []
    for rec in raw_recs:
        if not isinstance(rec, dict):
            continue
        title = str(rec.get("title", "")).strip()
        desc = str(rec.get("description", "")).strip()
        if not title or not desc:
            continue
        normalized_recs.append({
            "title": title,
            "priority": _normalize_priority(rec.get("priority", "High")),
            "description": desc,
            "category": str(rec.get("category", "Strategy")).strip() or "Strategy",
            "rationale": str(rec.get("rationale", "")).strip(),
        })

    normalized_strats = []
    for item in raw_strats:
        if not isinstance(item, dict):
            continue
        category = _normalize_risk_category(str(item.get("risk_category", "")))
        matched_risk = risk_lookup.get(category.lower(), {})
        score = float(item.get("risk_score", matched_risk.get("risk_score", 0)) or 0)
        level = str(item.get("risk_level", matched_risk.get("risk_level", "Medium"))).strip() or "Medium"
        steps = item.get("action_steps", [])
        if isinstance(steps, str):
            steps = [steps]
        if not isinstance(steps, list):
            steps = []

        strategy_title = str(item.get("strategy", "")).strip()
        description = str(item.get("description", "")).strip()
        if not strategy_title:
            continue

        normalized_strats.append({
            "risk_title": str(item.get("risk_title", "")).strip() or f"{category} Risk",
            "risk_category": category,
            "risk_score": round(score, 2),
            "risk_level": level,
            "impact_level": _derive_impact_level(item.get("impact_level", ""), score),
            "strategy": strategy_title,
            "description": description or str(item.get("expected_outcome", "")).strip(),
            "action_steps": [str(s).strip() for s in steps if str(s).strip()],
            "expected_outcome": str(item.get("expected_outcome", "")).strip(),
        })

    if not normalized_strats:
        raise ValueError(f"{used_provider} did not return valid mitigation strategies.")

    if not normalized_recs:
        # Synthesize concise strategic recommendations from top strategies if LLM omitted them
        priority_map = {"Critical Impact": "Critical", "High Impact": "High", "Medium Impact": "Medium", "Low Impact": "Low"}
        for s in normalized_strats[:4]:
            normalized_recs.append({
                "title": s["strategy"],
                "priority": priority_map.get(s["impact_level"], "High"),
                "description": s["description"] or s["expected_outcome"],
                "category": s["risk_category"],
                "rationale": f"Derived from {s['risk_title']} ({s['risk_score']}% risk).",
            })

    return {
        "ai_provider": used_provider,
        "recommendations": normalized_recs,
        "strategies": normalized_strats,
        "executive_summary": exec_summary,
    }


def generate_mitigation_strategies(
    project: dict,
    risk_data: dict,
    identified_risks: list,
) -> list:
    result = generate_strategic_recommendations_and_mitigations(
        project=project,
        risk_data=risk_data,
        identified_risks=identified_risks,
    )
    return result["strategies"]
