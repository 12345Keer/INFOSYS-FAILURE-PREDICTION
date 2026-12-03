import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


class TestMilestone3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        db_path = Path(cls.tmp_dir.name) / "test_m3.db"
        os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"

        from app import main as app_main
        from app import database as app_db
        from app import schemas
        cls.app_main = app_main
        cls.app_db = app_db
        cls.schemas = schemas

    @classmethod
    def tearDownClass(cls):
        cls.app_main.engine.dispose()
        cls.tmp_dir.cleanup()

    def test_langgraph_5_step_workflow_with_validation_retry(self):
        from app.mitigation_graph import run_mitigation_graph

        # First call intentionally omits Market strategy (a priority risk) to trigger retry edge!
        first_llm_payload = {
            "recommendations": [
                {
                    "title": "Secure Additional Funding",
                    "priority": "Critical",
                    "description": "Extend runway to 18 months via seed round.",
                    "category": "Financial",
                    "rationale": "Budget adequacy is low.",
                }
            ],
            "strategies": [
                {
                    "risk_title": "Budget Constraints",
                    "risk_category": "Financial",
                    "risk_score": 80,
                    "risk_level": "High",
                    "impact_level": "Critical Impact",
                    "strategy": "Revenue Acceleration",
                    "description": "Launch freemium tier with rapid conversion funnel.",
                    "action_steps": ["Set monthly burn cap", "Launch paid pilot"],
                    "expected_outcome": "Improved cash runway",
                }
            ],
            "executive_summary": "Initial pass.",
        }

        second_llm_payload = {
            "recommendations": [
                {
                    "title": "Secure Additional Funding",
                    "priority": "Critical",
                    "description": "Extend runway to 18 months via seed round.",
                    "category": "Financial",
                    "rationale": "Budget adequacy is low.",
                },
                {
                    "title": "Build Strategic Partnership",
                    "priority": "High",
                    "description": "Partner with established distribution player.",
                    "category": "Market",
                    "rationale": "High market competition.",
                },
            ],
            "strategies": [
                {
                    "risk_title": "Budget Constraints",
                    "risk_category": "Financial",
                    "risk_score": 80,
                    "risk_level": "High",
                    "impact_level": "Critical Impact",
                    "strategy": "Revenue Acceleration",
                    "description": "Launch freemium tier with rapid conversion funnel.",
                    "action_steps": ["Set monthly burn cap", "Launch paid pilot"],
                    "expected_outcome": "Improved cash runway",
                },
                {
                    "risk_title": "High Competition",
                    "risk_category": "Market",
                    "risk_score": 70,
                    "risk_level": "High",
                    "impact_level": "High Impact",
                    "strategy": "Differentiation Strategy",
                    "description": "Focus on vertical AI capabilities.",
                    "action_steps": ["Ship niche workflow", "Publish benchmarks"],
                    "expected_outcome": "Higher retention vs incumbents",
                },
            ],
            "executive_summary": "Validated multi-step strategic reasoning summary.",
        }

        calls = {"count": 0}

        def fake_llm_call(prompt, provider="auto", format_config=None):
            calls["count"] += 1
            if calls["count"] == 1:
                return first_llm_payload, "Gemini"
            return second_llm_payload, "OpenAI"

        with patch("app.llm._execute_llm_call", side_effect=fake_llm_call):
            result = run_mitigation_graph(
                risk_data={
                    "financial_risk": 80.0,
                    "market_risk": 70.0,
                    "technical_risk": 20.0,
                    "operational_risk": 30.0,
                    "competition_regulatory_risk": 25.0,
                    "overall_risk_score": 51.0,
                    "risk_level": "Medium",
                    "success_probability_indicator": 49.0,
                },
                project_context={"project_name": "FoodFlow AI", "industry": "Technology"},
                market_context={"tam": "$2.4B"},
                swot_context={"weaknesses": ["Low brand awareness"]},
                feasibility_context={"feasibility_score": 68.0},
                provider="auto",
            )

        self.assertEqual(calls["count"], 2, "Expected LangGraph validation retry edge to fire once")
        self.assertEqual(result["workflow_status"], "completed")
        self.assertEqual(result["ai_provider"], "OpenAI")
        self.assertEqual(len(result["recommendations"]), 2)
        self.assertEqual(len(result["strategies"]), 2)
        step_keys = [s["key"] for s in result["workflow_steps"]]
        self.assertEqual(
            step_keys,
            ["data_ingestion", "risk_analysis", "strategic_reasoning", "validation", "report_generation"],
        )
        self.assertTrue(result["final_report"]["validation_passed"])

    def test_milestone3_routes_persistence_and_schemas(self):
        from fastapi import HTTPException

        route_paths = {route.path for route in self.app_main.app.routes}
        self.assertIn("/api/projects/{project_id}/mitigation", route_paths)
        self.assertIn("/api/projects/{project_id}/recommendations", route_paths)

        db = self.app_db.SessionLocal()
        try:
            # 1. Create project
            created = self.app_main.create_project(
                self.schemas.ProjectCreate(
                    project_name="MediTrack AI",
                    project_type="startup",
                    industry="Healthcare",
                    business_model="SaaS",
                    budget=150000.0,
                    target_market="Mid-size clinics",
                    description="AI patient triage and scheduling automation platform for outpatient clinics.",
                ),
                db=db,
            )
            pid = created.project_id

            # 2. Calling mitigation before risk assessment raises 400
            with self.assertRaises(HTTPException) as ctx:
                self.app_main.generate_project_mitigation(pid, request_body=None, db=db)
            self.assertEqual(ctx.exception.status_code, 400)

            # 3. Create risk assessment
            self.app_main.create_risk_assessment(
                pid,
                risk_input=self.schemas.RiskInput(
                    budget_adequacy=2,
                    market_validation=2,
                    technical_readiness=4,
                    team_experience=3,
                    resource_availability=3,
                    competition_intensity=4,
                    regulatory_complexity=4,
                ),
                db=db,
            )

            # 4. Run Milestone 3 mitigation & recommendations handler
            mock_llm_output = {
                "recommendations": [
                    {
                        "title": "Secure Additional Funding",
                        "priority": "Critical",
                        "description": "Raise seed bridge to cover clinical compliance cycles.",
                        "category": "Financial",
                        "rationale": "High financial risk score.",
                    },
                    {
                        "title": "Develop MVP First",
                        "priority": "Medium",
                        "description": "Pilot triage workflow with 3 partner clinics before full launch.",
                        "category": "Market",
                        "rationale": "Validates product-market fit.",
                    },
                ],
                "strategies": [
                    {
                        "risk_title": "Budget Constraints",
                        "risk_category": "Financial",
                        "risk_score": 80,
                        "risk_level": "High",
                        "impact_level": "Critical Impact",
                        "strategy": "Revenue Acceleration",
                        "description": "Pre-sell annual pilot licenses to early clinic partners.",
                        "action_steps": ["Offer pilot discount", "Automate onboarding"],
                        "expected_outcome": "Extended operational runway",
                    },
                    {
                        "risk_title": "High Competition",
                        "risk_category": "Market",
                        "risk_score": 80,
                        "risk_level": "High",
                        "impact_level": "High Impact",
                        "strategy": "Differentiation Strategy",
                        "description": "Focus on specialty clinic EHR integrations.",
                        "action_steps": ["Build HL7/FHIR connector", "Publish triage accuracy stats"],
                        "expected_outcome": "Stronger clinic adoption",
                    },
                    {
                        "risk_title": "Team Skills Gap",
                        "risk_category": "Operational",
                        "risk_score": 60,
                        "risk_level": "Medium",
                        "impact_level": "Medium Impact",
                        "strategy": "Strategic Hiring",
                        "description": "Bring in fractional healthcare compliance advisor.",
                        "action_steps": ["Engage HIPAA consultant", "Train engineering lead"],
                        "expected_outcome": "Faster execution",
                    },
                    {
                        "risk_title": "Regulatory Hurdles",
                        "risk_category": "Competition & Regulatory",
                        "risk_score": 75,
                        "risk_level": "High",
                        "impact_level": "High Impact",
                        "strategy": "Compliance by Design",
                        "description": "Embed HIPAA audit logging from sprint 1.",
                        "action_steps": ["Run SOC2 readiness check", "Encrypt PHI at rest"],
                        "expected_outcome": "Reduced regulatory delay",
                    },
                ],
                "executive_summary": "Targeted pilot validation and early compliance reduce startup failure risk.",
            }

            with patch("app.llm._execute_llm_call", return_value=(mock_llm_output, "Gemini")):
                m_post = self.app_main.generate_project_mitigation(
                    pid,
                    request_body=self.schemas.MitigationRequest(provider="gemini"),
                    db=db,
                )

            out_model = self.schemas.MitigationOut.model_validate(m_post)
            self.assertEqual(out_model.ai_provider, "Gemini")
            self.assertEqual(len(out_model.recommendations), 2)
            self.assertEqual(len(out_model.strategies), 4)
            self.assertEqual(len(out_model.workflow_steps), 5)
            self.assertEqual(out_model.final_report["project_name"], "MediTrack AI")

            # 5. GET handler returns persisted Milestone 3 payload
            m_get = self.app_main.get_project_mitigation(pid, db=db)
            self.assertEqual(m_get["recommendations"][0]["title"], "Secure Additional Funding")
            self.assertEqual(len(m_get["workflow_steps"]), 5)

            # 6. ProjectOut validates with risk_mitigation populated
            proj = self.app_main.get_project(pid, db=db)
            proj_out = self.schemas.ProjectOut.model_validate(proj)
            self.assertIsNotNone(proj_out.risk_mitigation)
            self.assertEqual(proj_out.risk_mitigation.ai_provider, "Gemini")
        finally:
            db.close()

    def test_legacy_risk_mitigations_column_migration(self):
        from sqlalchemy import create_engine, inspect, text

        legacy_db = Path(self.tmp_dir.name) / "legacy_m3.db"
        legacy_engine = create_engine(f"sqlite:///{legacy_db.as_posix()}")
        try:
            with legacy_engine.begin() as conn:
                conn.execute(text(
                    "CREATE TABLE risk_mitigations ("
                    "id INTEGER PRIMARY KEY, "
                    "project_id INTEGER NOT NULL UNIQUE, "
                    "identified_risks TEXT NOT NULL DEFAULT '[]', "
                    "strategies TEXT NOT NULL DEFAULT '[]', "
                    "workflow_status VARCHAR(30) DEFAULT 'completed', "
                    "generated_at DATETIME)"
                ))

            with patch.object(self.app_main, "engine", legacy_engine):
                self.app_main._ensure_milestone3_columns()

            cols = {c["name"] for c in inspect(legacy_engine).get_columns("risk_mitigations")}
            for expected_col in ("recommendations", "workflow_steps", "final_report", "ai_provider"):
                self.assertIn(expected_col, cols)
        finally:
            legacy_engine.dispose()

    def test_auto_mode_falls_back_cleanly_on_403_permission_denied(self):
        from app.mitigation_graph import run_mitigation_graph

        with patch(
            "app.llm._execute_llm_call",
            side_effect=RuntimeError("Gemini: 403 PERMISSION_DENIED. Free tier not available"),
        ):
            result = run_mitigation_graph(
                risk_data={
                    "financial_risk": 80.0,
                    "market_risk": 60.0,
                    "technical_risk": 40.0,
                    "operational_risk": 50.0,
                    "competition_regulatory_risk": 30.0,
                    "overall_risk_score": 56.0,
                    "risk_level": "Medium",
                    "success_probability_indicator": 44.0,
                },
                project_context={
                    "project_name": "FoodFlow",
                    "industry": "Food & Beverage",
                    "business_model": "Marketplace",
                    "budget": 50000.0,
                    "target_market": "Metro cities",
                },
                provider="auto",
            )

        self.assertEqual(result["ai_provider"], "Rule-Based Fallback")
        self.assertEqual(result["workflow_status"], "completed")
        self.assertGreaterEqual(len(result["recommendations"]), 3)
        self.assertGreaterEqual(len(result["strategies"]), 4)
        self.assertIn("403 PERMISSION_DENIED", result["final_report"]["fallback_reason"])


if __name__ == "__main__":
    unittest.main()
