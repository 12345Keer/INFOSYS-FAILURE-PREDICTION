from datetime import datetime
from .mitigation_graph import run_mitigation_graph
from fastapi import FastAPI, Depends, HTTPException, Body
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session
from . import models, schemas
from .database import Base, engine, get_db
from .llm import analyse_market, generate_swot, generate_feasibility, estimate_risk_inputs
from .services.risk_engine import calculate_risk

Base.metadata.create_all(bind=engine)


def _ensure_milestone3_columns() -> None:
    """Safely add Milestone 3 columns to existing risk_mitigations tables."""
    inspector = inspect(engine)
    if "risk_mitigations" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("risk_mitigations")}
    dialect = engine.dialect.name
    json_type = "JSON" if dialect != "sqlite" else "TEXT"
    migrations = {
        "recommendations": f"ALTER TABLE risk_mitigations ADD COLUMN recommendations {json_type} NOT NULL DEFAULT '[]'",
        "workflow_steps": f"ALTER TABLE risk_mitigations ADD COLUMN workflow_steps {json_type} NOT NULL DEFAULT '[]'",
        "final_report": f"ALTER TABLE risk_mitigations ADD COLUMN final_report {json_type} NOT NULL DEFAULT '{{}}'",
        "ai_provider": "ALTER TABLE risk_mitigations ADD COLUMN ai_provider VARCHAR(50) NOT NULL DEFAULT 'Gemini'",
    }
    with engine.begin() as conn:
        for col, ddl in migrations.items():
            if col not in existing:
                conn.execute(text(ddl))


_ensure_milestone3_columns()

app = FastAPI(title="Failure Prediction AI")

TAG_M2 = "Risk, SWOT & Feasibility"


# --- Default Endpoints ---
@app.get("/", tags=["default"])
def root():
    return {"message": "Failure Prediction AI Backend is running"}


@app.get("/health", tags=["default"])
def health():
    return {"status": "ok"}


# --- Project Core Endpoints ---
@app.post("/api/projects", response_model=schemas.ProjectOut, status_code=201, tags=["Projects"])
@app.post("/projects", response_model=schemas.ProjectOut, status_code=201, include_in_schema=False)
def create_project(data: schemas.ProjectCreate, db: Session = Depends(get_db)):
    project = models.Project(**data.model_dump())
    db.add(project)
    db.commit()
    db.refresh(project)
    return project


@app.get("/api/projects", response_model=list[schemas.ProjectOut], tags=["Projects"])
@app.get("/projects", response_model=list[schemas.ProjectOut], include_in_schema=False)
def list_projects(db: Session = Depends(get_db)):
    return db.query(models.Project).order_by(
        models.Project.created_at.desc()
    ).all()


@app.get("/api/projects/{project_id}", response_model=schemas.ProjectOut, tags=["Projects"])
@app.get("/projects/{project_id}", response_model=schemas.ProjectOut, include_in_schema=False)
def get_project(project_id: int, db: Session = Depends(get_db)):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    return project


# --- Milestone 1: Market Intelligence ---
@app.post("/api/projects/{project_id}/analyze", response_model=schemas.ProjectOut, tags=["Projects"])
@app.post("/projects/{project_id}/analyze", response_model=schemas.ProjectOut, include_in_schema=False)
def analyze_project(project_id: int, db: Session = Depends(get_db)):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")

    try:
        result = analyse_market(project)
    except Exception as e:
        raise HTTPException(502, f"AI analysis failed: {e}")

    project.market_analysis = models.MarketAnalysis(**result["market"])
    project.competitors = [
        models.CompetitorAnalysis(**c)
        for c in result["competitors"]
    ]

    db.commit()
    db.refresh(project)
    return project


# ==============================================================================
# MILESTONE 2: Risk, SWOT & Feasibility Endpoints
# ==============================================================================

# 1. Risk Assessment Endpoints
@app.post(
    "/api/projects/{project_id}/risk-assessment",
    response_model=schemas.RiskAssessmentOut,
    summary="Create Risk Assessment",
    tags=[TAG_M2]
)
@app.post("/projects/{project_id}/risk-assessment", response_model=schemas.RiskAssessmentOut, include_in_schema=False)
def create_risk_assessment(
    project_id: int,
    risk_input: schemas.RiskInput | None = Body(default=None),
    db: Session = Depends(get_db)
):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")

    if risk_input is None:
        estimated_data = estimate_risk_inputs(project)
        risk_input = schemas.RiskInput(**estimated_data)

    calc = calculate_risk(risk_input)

    risk_obj = models.RiskAssessment(
        project_id=project.project_id,
        financial_risk=calc["financial_risk"],
        market_risk=calc["market_risk"],
        technical_risk=calc["technical_risk"],
        operational_risk=calc["operational_risk"],
        competition_regulatory_risk=calc["competition_regulatory_risk"],
        overall_risk_score=calc["overall_risk_score"],
        risk_level=calc["risk_level"],
        success_probability_indicator=calc["success_probability_indicator"],
        input_data=calc["input_data"],
    )

    project.risk_assessment = risk_obj
    db.commit()
    db.refresh(project)
    return project.risk_assessment


@app.get(
    "/api/projects/{project_id}/risk-assessment",
    response_model=schemas.RiskAssessmentOut,
    summary="Get Latest Risk Assessment",
    tags=[TAG_M2]
)
@app.get("/projects/{project_id}/risk-assessment", response_model=schemas.RiskAssessmentOut, include_in_schema=False)
def get_risk_assessment(project_id: int, db: Session = Depends(get_db)):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if not project.risk_assessment:
        raise HTTPException(404, "Risk assessment not yet created for this project")
    return project.risk_assessment


# 2. SWOT Endpoints
@app.post(
    "/api/projects/{project_id}/swot",
    response_model=schemas.SWOTOut,
    summary="Create Swot",
    tags=[TAG_M2]
)
@app.post("/projects/{project_id}/swot", response_model=schemas.SWOTOut, include_in_schema=False)
def create_swot(project_id: int, db: Session = Depends(get_db)):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")

    try:
        result = generate_swot(project)
    except Exception as e:
        raise HTTPException(502, f"AI SWOT generation failed: {e}")

    swot_obj = models.SWOTAnalysis(
        project_id=project.project_id,
        strengths=result["strengths"],
        weaknesses=result["weaknesses"],
        opportunities=result["opportunities"],
        threats=result["threats"],
        summary=result.get("summary"),
    )

    project.swot_analysis = swot_obj
    db.commit()
    db.refresh(project)
    return project.swot_analysis


@app.get(
    "/api/projects/{project_id}/swot",
    response_model=schemas.SWOTOut,
    summary="Get Latest Swot",
    tags=[TAG_M2]
)
@app.get("/projects/{project_id}/swot", response_model=schemas.SWOTOut, include_in_schema=False)
def get_swot(project_id: int, db: Session = Depends(get_db)):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if not project.swot_analysis:
        raise HTTPException(404, "SWOT analysis not yet created for this project")
    return project.swot_analysis


# 3. Feasibility Endpoints
@app.post(
    "/api/projects/{project_id}/feasibility",
    response_model=schemas.FeasibilityOut,
    summary="Create Feasibility",
    tags=[TAG_M2]
)
@app.post("/projects/{project_id}/feasibility", response_model=schemas.FeasibilityOut, include_in_schema=False)
def create_feasibility(project_id: int, db: Session = Depends(get_db)):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")

    try:
        result = generate_feasibility(project)
    except Exception as e:
        raise HTTPException(502, f"AI Feasibility assessment failed: {e}")

    feas_obj = models.FeasibilityAssessment(
        project_id=project.project_id,
        resources=result["resources"],
        timeline=result["timeline"],
        advantages=result["advantages"],
        proofs=result["proofs"],
        feasibility_score=result["feasibility_score"],
        feasibility_status=result["feasibility_status"],
    )

    project.feasibility_assessment = feas_obj
    db.commit()
    db.refresh(project)
    return project.feasibility_assessment


@app.get(
    "/api/projects/{project_id}/feasibility",
    response_model=schemas.FeasibilityOut,
    summary="Get Latest Feasibility",
    tags=[TAG_M2]
)
@app.get("/projects/{project_id}/feasibility", response_model=schemas.FeasibilityOut, include_in_schema=False)
def get_feasibility(project_id: int, db: Session = Depends(get_db)):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if not project.feasibility_assessment:
        raise HTTPException(404, "Feasibility assessment not yet created for this project")
    return project.feasibility_assessment

# ==========================================
# MILESTONE 3 - RECOMMENDATIONS & MITIGATION
# ==========================================

def _serialize_mitigation(saved: models.RiskMitigation) -> dict:
    return {
        "id": saved.id,
        "project_id": saved.project_id,
        "identified_risks": saved.identified_risks or [],
        "recommendations": saved.recommendations or [],
        "strategies": saved.strategies or [],
        "workflow_steps": saved.workflow_steps or [],
        "final_report": saved.final_report or {},
        "ai_provider": saved.ai_provider or "Gemini",
        "workflow_status": saved.workflow_status,
        "generated_at": (
            saved.generated_at.isoformat()
            if saved.generated_at else None
        ),
    }


@app.post(
    "/api/projects/{project_id}/mitigation",
    response_model=schemas.MitigationOut,
    tags=["Recommendations & Mitigation"]
)
@app.post(
    "/api/projects/{project_id}/recommendations",
    response_model=schemas.MitigationOut,
    include_in_schema=False
)
def generate_project_mitigation(
    project_id: int,
    request_body: schemas.MitigationRequest | None = Body(default=None),
    db: Session = Depends(get_db)
):
    project = db.query(models.Project).filter(
        models.Project.project_id == project_id
    ).first()

    if not project:
        raise HTTPException(
            status_code=404,
            detail="Project not found."
        )

    risk = project.risk_assessment

    if not risk:
        raise HTTPException(
            status_code=400,
            detail="Generate risk assessment before mitigation."
        )

    risk_data = {
        "financial_risk": float(risk.financial_risk),
        "market_risk": float(risk.market_risk),
        "technical_risk": float(risk.technical_risk),
        "operational_risk": float(risk.operational_risk),
        "competition_regulatory_risk": float(risk.competition_regulatory_risk),
        "overall_risk_score": float(risk.overall_risk_score),
        "risk_level": risk.risk_level,
        "success_probability_indicator": float(risk.success_probability_indicator),
        "input_data": risk.input_data or {}
    }

    project_context = {
        "project_name": project.project_name,
        "project_type": project.project_type,
        "industry": project.industry,
        "business_model": project.business_model,
        "budget": (
            float(project.budget)
            if project.budget is not None else None
        ),
        "target_market": project.target_market,
        "description": project.description
    }

    market_context = None
    if project.market_analysis:
        m = project.market_analysis
        market_context = {
            "tam": m.tam,
            "sam": m.sam,
            "som": m.som,
            "growth_rate": m.growth_rate,
            "summary": m.summary,
            "opportunities": m.opportunities,
            "challenges": m.challenges,
            "competitors": [
                {
                    "name": c.competitor_name,
                    "type": c.competitor_type,
                    "risk": c.competitive_risk,
                }
                for c in (project.competitors or [])[:5]
            ],
        }

    swot_context = None
    if project.swot_analysis:
        s = project.swot_analysis
        swot_context = {
            "strengths": s.strengths,
            "weaknesses": s.weaknesses,
            "opportunities": s.opportunities,
            "threats": s.threats,
            "summary": s.summary,
        }

    feasibility_context = None
    if project.feasibility_assessment:
        f = project.feasibility_assessment
        feasibility_context = {
            "feasibility_score": float(f.feasibility_score),
            "feasibility_status": f.feasibility_status,
            "timeline": f.timeline,
            "resources": f.resources,
        }

    provider = request_body.provider if request_body else "auto"

    try:
        result = run_mitigation_graph(
            risk_data=risk_data,
            project_context=project_context,
            market_context=market_context,
            swot_context=swot_context,
            feasibility_context=feasibility_context,
            provider=provider,
        )

        saved = db.query(models.RiskMitigation).filter(
            models.RiskMitigation.project_id == project_id
        ).first()

        if saved:
            saved.identified_risks = result["identified_risks"]
            saved.recommendations = result["recommendations"]
            saved.strategies = result["strategies"]
            saved.workflow_steps = result["workflow_steps"]
            saved.final_report = result["final_report"]
            saved.ai_provider = result.get("ai_provider", "Gemini")
            saved.workflow_status = result["workflow_status"]
            saved.generated_at = datetime.utcnow()

        else:
            saved = models.RiskMitigation(
                project_id=project_id,
                identified_risks=result["identified_risks"],
                recommendations=result["recommendations"],
                strategies=result["strategies"],
                workflow_steps=result["workflow_steps"],
                final_report=result["final_report"],
                ai_provider=result.get("ai_provider", "Gemini"),
                workflow_status=result["workflow_status"],
                generated_at=datetime.utcnow()
            )

            db.add(saved)

        db.commit()
        db.refresh(saved)

        return _serialize_mitigation(saved)

    except Exception as e:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Mitigation generation failed: {str(e)}"
        )


@app.get(
    "/api/projects/{project_id}/mitigation",
    response_model=schemas.MitigationOut,
    tags=["Recommendations & Mitigation"]
)
@app.get(
    "/api/projects/{project_id}/recommendations",
    response_model=schemas.MitigationOut,
    include_in_schema=False
)
def get_project_mitigation(
    project_id: int,
    db: Session = Depends(get_db)
):
    project = db.query(models.Project).filter(
        models.Project.project_id == project_id
    ).first()

    if not project:
        raise HTTPException(
            status_code=404,
            detail="Project not found."
        )

    saved = db.query(models.RiskMitigation).filter(
        models.RiskMitigation.project_id == project_id
    ).first()

    if not saved:
        raise HTTPException(
            status_code=404,
            detail="No mitigation strategies generated yet."
        )

    return _serialize_mitigation(saved)

