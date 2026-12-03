# frontend/app.py
import html
import requests
import pandas as pd
import streamlit as st

API = "http://localhost:8000"
st.set_page_config(page_title="Failure Prediction AI", layout="wide")

DEFAULT_LANGGRAPH_STEPS = [
    {
        "key": "data_ingestion",
        "title": "Data Ingestion",
        "subtitle": "Collect project details and market data",
        "status": "pending",
        "detail": "",
    },
    {
        "key": "risk_analysis",
        "title": "Risk Analysis",
        "subtitle": "Evaluate business and technical risks",
        "status": "pending",
        "detail": "",
    },
    {
        "key": "strategic_reasoning",
        "title": "Strategic Reasoning",
        "subtitle": "Generate mitigation strategies",
        "status": "pending",
        "detail": "",
    },
    {
        "key": "validation",
        "title": "Validation",
        "subtitle": "Cross-check recommendations with data",
        "status": "pending",
        "detail": "",
    },
    {
        "key": "report_generation",
        "title": "Report Generation",
        "subtitle": "Create final assessment report",
        "status": "pending",
        "detail": "",
    },
]

STEP_STYLES = {
    "data_ingestion": {"icon": "📥", "bg": "#fee2e2", "fg": "#dc2626"},
    "risk_analysis": {"icon": "📊", "bg": "#fef3c7", "fg": "#d97706"},
    "strategic_reasoning": {"icon": "💡", "bg": "#dbeafe", "fg": "#2563eb"},
    "validation": {"icon": "✅", "bg": "#dcfce7", "fg": "#16a34a"},
    "report_generation": {"icon": "📄", "bg": "#ede9fe", "fg": "#7c3aed"},
}

# Custom CSS for Milestone 1, 2 & 3 dashboard styling
st.markdown("""
<style>
    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .risk-score-display {
        font-size: 56px;
        font-weight: 800;
        line-height: 1.1;
        text-align: center;
        margin: 10px 0;
    }
    .risk-badge {
        font-size: 13px;
        font-weight: 700;
        text-align: center;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 16px;
    }
    .swot-card {
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        min-height: 190px;
    }
    .swot-strengths {
        background: rgba(46, 125, 50, 0.12);
        border-left: 4px solid #4caf50;
    }
    .swot-weaknesses {
        background: rgba(211, 47, 47, 0.12);
        border-left: 4px solid #f44336;
    }
    .swot-opportunities {
        background: rgba(25, 118, 210, 0.12);
        border-left: 4px solid #2196f3;
    }
    .swot-threats {
        background: rgba(230, 81, 0, 0.12);
        border-left: 4px solid #ff9800;
    }
    .swot-title {
        font-size: 16px;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .feasibility-box {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 8px;
        padding: 14px;
        margin-bottom: 10px;
        border-left: 3px solid #26a69a;
    }

    /* Milestone 3 clean card styling */
    .m3-milestone-pill {
        display: inline-block;
        background: #fef2f2;
        color: #dc2626;
        border: 1px solid #fecaca;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.8px;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 6px;
    }
    .m3-header-title {
        font-size: 28px;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .m3-header-sub {
        font-size: 14px;
        color: #64748b;
        margin: 4px 0 16px 0;
    }
    .m3-col-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
    }
    .m3-col-title {
        font-size: 16px;
        font-weight: 700;
        margin: 0;
    }
    .m3-gemini-pill {
        background: #6366f1;
        color: #ffffff;
        font-size: 11px;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .m3-card {
        background: #ffffff;
        color: #0f172a;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .m3-card-top {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 6px;
    }
    .m3-card-title {
        font-size: 14px;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
    }
    .m3-card-desc {
        font-size: 12.5px;
        color: #475569;
        line-height: 1.45;
        margin: 0;
    }
    .m3-pill {
        font-size: 11px;
        font-weight: 700;
        padding: 2px 9px;
        border-radius: 999px;
        white-space: nowrap;
    }
    .pill-critical { background: #fee2e2; color: #dc2626; }
    .pill-high { background: #ffedd5; color: #ea580c; }
    .pill-medium { background: #d1fae5; color: #059669; }
    .pill-low { background: #e0f2fe; color: #0284c7; }

    .m3-risk-label {
        font-size: 12px;
        font-weight: 700;
        color: #dc2626;
    }
    .m3-impact-badge {
        font-size: 11px;
        font-weight: 700;
        padding: 2px 9px;
        border-radius: 999px;
        background: #ecfdf5;
        color: #059669;
        white-space: nowrap;
    }
    .m3-impact-critical { background: #fef2f2; color: #dc2626; }
    .m3-impact-high { background: #ecfdf5; color: #059669; }
    .m3-impact-medium { background: #eff6ff; color: #2563eb; }
    .m3-impact-low { background: #f1f5f9; color: #475569; }

    .m3-step-card {
        display: flex;
        align-items: center;
        gap: 12px;
        background: #ffffff;
        color: #0f172a;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .m3-step-icon {
        width: 36px;
        height: 36px;
        min-width: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
    }
    .m3-step-connector {
        width: 2px;
        height: 14px;
        background: #cbd5e1;
        margin-left: 31px;
    }
    .m3-report-box {
        background: #ffffff;
        color: #0f172a;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #6366f1;
        border-radius: 12px;
        padding: 16px 18px;
        margin-top: 8px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Failure Prediction AI")
st.caption("AI-Powered Startup Risk Scoring, Market Intelligence, Strategic Reasoning & LangGraph Workflows")

tab_input, tab_risk, tab_recommendations = st.tabs([
    "📝 Project Input",
    "🎯 Risk Assessment",
    "💡 Recommendations",
])


def esc(val) -> str:
    return html.escape(str(val or ""))


def render_html(markup: str) -> None:
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def fetch_projects() -> list[dict]:
    res = requests.get(f"{API}/api/projects", timeout=10)
    if res.status_code == 200:
        return res.json()
    return []


def show_market_analysis(p: dict):
    m = p.get("market_analysis")
    if not m:
        st.info("No market analysis recorded yet.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TAM", m.get("tam", "N/A"))
    c2.metric("SAM", m.get("sam", "N/A"))
    c3.metric("SOM", m.get("som", "N/A"))
    c4.metric("Growth Rate", m.get("growth_rate", "N/A"))
    st.write(m.get("summary", ""))

    left, right = st.columns(2)
    with left:
        st.subheader("Market Trends")
        trends = m.get("trends", [])
        if trends:
            df = pd.DataFrame(trends).set_index("year")
            st.line_chart(df)
        st.markdown("**Opportunities**")
        for o in m.get("opportunities", []):
            st.write(f"- {o}")
        st.markdown("**Challenges**")
        for c in m.get("challenges", []):
            st.write(f"- {c}")
    with right:
        st.subheader("Competitor Landscape")
        comps = p.get("competitors", [])
        if comps:
            st.dataframe(pd.DataFrame(comps), hide_index=True, use_container_width=True)


def show_strategic_dashboard(p: dict, key_prefix: str = ""):
    pid = p["project_id"]

    sub_t1, sub_t2, sub_t3 = st.tabs([
        "⚡ 1. Risk Score Engine",
        "▦ 2. SWOT Analysis",
        "📋 3. Feasibility Assessment"
    ])

    # TAB 1: Risk Score Engine
    with sub_t1:
        st.subheader("Risk Score Engine")
        st.caption("Mathematical rule-based prediction using 5 weighted risk factors")

        r = p.get("risk_assessment")
        col_view, col_tune = st.columns([1.2, 1])

        with col_view:
            if not r:
                st.warning("No risk score generated yet for this project.")
                if st.button("⚡ Calculate Risk Score", key=f"{key_prefix}btn_calc_risk_{pid}"):
                    with st.spinner("Calculating risk score using risk engine..."):
                        res = requests.post(f"{API}/api/projects/{pid}/risk-assessment", timeout=30)
                        if res.ok:
                            st.success("Risk Score calculated!")
                            st.rerun()
                        else:
                            st.error(res.text)
            else:
                score = r.get("overall_risk_score", 0.0)
                level = r.get("risk_level", "Medium")
                prob = r.get("success_probability_indicator", 100 - score)

                if score < 35:
                    color = "#4caf50"
                elif score < 65:
                    color = "#ff9800"
                else:
                    color = "#f44336"

                render_html(f"""
                <div class="metric-card">
                    <div style="text-align: center; opacity: 0.75; font-size: 13px;">OVERALL RISK SCORE</div>
                    <div class="risk-score-display" style="color: {color};">{score}</div>
                    <div class="risk-badge" style="color: {color};">{esc(level)} RISK</div>
                    <hr style="border-color: rgba(148,163,184,0.2); margin: 12px 0;">
                    <div style="display: flex; justify-content: space-between; font-size: 14px;">
                        <span>Success Probability Indicator:</span>
                        <strong style="color: #4caf50;">{prob}%</strong>
                    </div>
                </div>
                """)
                st.progress(min(1.0, max(0.0, float(prob) / 100)))

                st.markdown("##### 📊 Sub-Risk Factors Breakdown (Weights)")
                sub_risks = [
                    ("Market Risk (25%)", r.get("market_risk", 0.0)),
                    ("Financial Risk (20%)", r.get("financial_risk", 0.0)),
                    ("Technical Risk (20%)", r.get("technical_risk", 0.0)),
                    ("Operational Risk (20%)", r.get("operational_risk", 0.0)),
                    ("Competition & Regulatory (15%)", r.get("competition_regulatory_risk", 0.0)),
                ]
                for name, val in sub_risks:
                    st.write(f"**{name}**: `{val}%`")
                    st.progress(min(1.0, max(0.0, float(val) / 100)))

        with col_tune:
            st.markdown("##### 🎛️ Interactive Parameter Tuner (1-5 Scale)")
            st.caption("Adjust project parameters to recalculate risk scores in real time:")

            input_data = r.get("input_data", {}) if r else {}
            with st.form(f"{key_prefix}tune_risk_form_{pid}"):
                b_adeq = st.slider("Budget Adequacy", 1, 5, int(input_data.get("budget_adequacy", 3)), help="1 (Poor) to 5 (Sufficient)")
                m_val = st.slider("Market Validation", 1, 5, int(input_data.get("market_validation", 3)), help="1 (None) to 5 (Strongly Validated)")
                t_read = st.slider("Technical Readiness", 1, 5, int(input_data.get("technical_readiness", 3)), help="1 (Idea Only) to 5 (Production Ready)")
                t_exp = st.slider("Team Experience", 1, 5, int(input_data.get("team_experience", 3)), help="1 (Novice) to 5 (Seasoned Experts)")
                r_avail = st.slider("Resource Availability", 1, 5, int(input_data.get("resource_availability", 3)), help="1 (Scarce) to 5 (Abundant)")
                c_int = st.slider("Competition Intensity", 1, 5, int(input_data.get("competition_intensity", 3)), help="1 (Low) to 5 (Fierce)")
                reg_comp = st.slider("Regulatory Complexity", 1, 5, int(input_data.get("regulatory_complexity", 2)), help="1 (Simple) to 5 (Heavy)")

                recalc_submit = st.form_submit_button("🔄 Recalculate Risk Engine")

            if recalc_submit:
                custom_input = {
                    "budget_adequacy": b_adeq,
                    "market_validation": m_val,
                    "technical_readiness": t_read,
                    "team_experience": t_exp,
                    "resource_availability": r_avail,
                    "competition_intensity": c_int,
                    "regulatory_complexity": reg_comp
                }
                res = requests.post(f"{API}/api/projects/{pid}/risk-assessment", json=custom_input, timeout=30)
                if res.ok:
                    st.success("Risk Score recalculated with new ratings!")
                    st.rerun()
                else:
                    st.error(res.text)

    # TAB 2: SWOT Analysis
    with sub_t2:
        st.subheader("SWOT Analysis")
        st.caption("AI strategic evaluation based on project idea and competitive landscape")

        swot = p.get("swot_analysis")
        if not swot:
            st.warning("No SWOT analysis generated yet for this project.")
            if st.button("▦ Generate SWOT with AI", key=f"{key_prefix}btn_gen_swot_{pid}"):
                with st.spinner("Generating SWOT analysis with AI..."):
                    res = requests.post(f"{API}/api/projects/{pid}/swot", timeout=120)
                    if res.ok:
                        st.success("SWOT Analysis generated!")
                        st.rerun()
                    else:
                        st.error(res.text)
        else:
            if swot.get("summary"):
                st.info(f"**Executive Summary:** {swot['summary']}")

            strengths = swot.get("strengths", [])
            weaknesses = swot.get("weaknesses", [])
            opportunities = swot.get("opportunities", [])
            threats = swot.get("threats", [])

            s_col, w_col = st.columns(2)
            with s_col:
                items_html = "".join([f"<li style='margin-bottom: 4px;'>{esc(s)}</li>" for s in strengths])
                render_html(f"""
                <div class="swot-card swot-strengths">
                    <div class="swot-title" style="color: #81c784;">🟢 Strengths</div>
                    <ul style="font-size: 13px; padding-left: 18px; margin: 0;">{items_html}</ul>
                </div>
                """)

            with w_col:
                items_html = "".join([f"<li style='margin-bottom: 4px;'>{esc(w)}</li>" for w in weaknesses])
                render_html(f"""
                <div class="swot-card swot-weaknesses">
                    <div class="swot-title" style="color: #e57373;">🔴 Weaknesses</div>
                    <ul style="font-size: 13px; padding-left: 18px; margin: 0;">{items_html}</ul>
                </div>
                """)

            o_col, t_col = st.columns(2)
            with o_col:
                items_html = "".join([f"<li style='margin-bottom: 4px;'>{esc(o)}</li>" for o in opportunities])
                render_html(f"""
                <div class="swot-card swot-opportunities">
                    <div class="swot-title" style="color: #64b5f6;">📈 Opportunities</div>
                    <ul style="font-size: 13px; padding-left: 18px; margin: 0;">{items_html}</ul>
                </div>
                """)

            with t_col:
                items_html = "".join([f"<li style='margin-bottom: 4px;'>{esc(t)}</li>" for t in threats])
                render_html(f"""
                <div class="swot-card swot-threats">
                    <div class="swot-title" style="color: #ffb74d;">⚠️ Threats</div>
                    <ul style="font-size: 13px; padding-left: 18px; margin: 0;">{items_html}</ul>
                </div>
                """)

    # TAB 3: Feasibility Assessment
    with sub_t3:
        st.subheader("Feasibility Assessment")
        st.caption("Resources, Timeline, Advantages, and Proof of Concept")

        feas = p.get("feasibility_assessment")
        if not feas:
            st.warning("No feasibility assessment generated yet for this project.")
            if st.button("📋 Run Feasibility Assessment", key=f"{key_prefix}btn_gen_feas_{pid}"):
                with st.spinner("Assessing project feasibility with AI..."):
                    res = requests.post(f"{API}/api/projects/{pid}/feasibility", timeout=120)
                    if res.ok:
                        st.success("Feasibility Assessment completed!")
                        st.rerun()
                    else:
                        st.error(res.text)
        else:
            f_score = feas.get("feasibility_score", 0.0)
            f_status = feas.get("feasibility_status", "Reviewed")

            render_html(f"""
            <div class="metric-card" style="text-align: center;">
                <div style="font-size: 13px; opacity: 0.75;">FEASIBILITY SCORE</div>
                <div style="font-size: 50px; font-weight: 800; color: #26a69a; margin: 6px 0;">{f_score}%</div>
                <div style="font-size: 14px; font-style: italic; opacity: 0.85;">{esc(f_status)}</div>
            </div>
            """)

            st.markdown("##### 📌 Detailed Feasibility Breakdown")
            render_html(f"""
            <div class="feasibility-box">
                <strong>🛠️ Resources & Requirements:</strong>
                <p style="margin: 4px 0 0 0; font-size: 13.5px; opacity: 0.9;">{esc(feas.get('resources', ''))}</p>
            </div>
            <div class="feasibility-box">
                <strong>⏳ Realistic Timeline:</strong>
                <p style="margin: 4px 0 0 0; font-size: 13.5px; opacity: 0.9;">{esc(feas.get('timeline', ''))}</p>
            </div>
            <div class="feasibility-box">
                <strong>🚀 Core Advantages:</strong>
                <p style="margin: 4px 0 0 0; font-size: 13.5px; opacity: 0.9;">{esc(feas.get('advantages', ''))}</p>
            </div>
            <div class="feasibility-box">
                <strong>🔍 Proofs & Market Validation:</strong>
                <p style="margin: 4px 0 0 0; font-size: 13.5px; opacity: 0.9;">{esc(feas.get('proofs', ''))}</p>
            </div>
            """)


def show_recommendations_workspace(p: dict, key_prefix: str = ""):
    pid = p["project_id"]
    mitigation = p.get("risk_mitigation")

    render_html("""
    <h2 class="m3-header-title">Recommendations &amp; Strategic Reasoning</h2>
    <p class="m3-header-sub">AI-powered mitigation strategies and agent workflows</p>
    """)

    ctrl_col1, ctrl_col2 = st.columns([1.4, 2.2])
    with ctrl_col1:
        provider_choice = st.selectbox(
            "AI Reasoning Engine",
            options=["auto", "gemini", "openai"],
            format_func=lambda x: {
                "auto": "Auto (Gemini -> OpenAI Fallback)",
                "gemini": "Google Gemini",
                "openai": "OpenAI",
            }[x],
            key=f"{key_prefix}provider_{pid}",
        )
    with ctrl_col2:
        st.write("")
        st.write("")
        has_risk = p.get("risk_assessment") is not None
        if not has_risk:
            if st.button(
                "⚡ Calculate Risk & Run LangGraph Agent",
                key=f"{key_prefix}btn_risk_and_mit_{pid}",
                type="primary",
                use_container_width=True,
            ):
                with st.spinner("Running Risk Engine + 5-Step LangGraph Workflow..."):
                    r_res = requests.post(f"{API}/api/projects/{pid}/risk-assessment", timeout=45)
                    if not r_res.ok:
                        st.error(f"Risk assessment failed: {r_res.text}")
                    else:
                        m_res = requests.post(
                            f"{API}/api/projects/{pid}/mitigation",
                            json={"provider": provider_choice},
                            timeout=120,
                        )
                        if m_res.ok:
                            st.success("Recommendations & Mitigation generated!")
                            st.rerun()
                        else:
                            st.error(m_res.text)
        else:
            btn_label = "🔄 Regenerate Strategic Recommendations" if mitigation else "🤖 Run LangGraph Recommendations & Mitigation"
            if st.button(
                btn_label,
                key=f"{key_prefix}btn_gen_mit_{pid}",
                type="primary",
                use_container_width=True,
            ):
                with st.spinner("Executing 5-Step LangGraph Strategic Reasoning Agent..."):
                    res = requests.post(
                        f"{API}/api/projects/{pid}/mitigation",
                        json={"provider": provider_choice},
                        timeout=120,
                    )
                    if res.ok:
                        st.success("LangGraph workflow completed!")
                        st.rerun()
                    else:
                        st.error(res.text)

    if not mitigation:
        st.info("Run the LangGraph Agent above to generate AI strategic recommendations, categorized risk mitigations, and the final assessment report.")

    recommendations = (mitigation or {}).get("recommendations", [])
    strategies = (mitigation or {}).get("strategies", [])
    workflow_steps = (mitigation or {}).get("workflow_steps") or DEFAULT_LANGGRAPH_STEPS
    final_report = (mitigation or {}).get("final_report", {})
    ai_provider = (mitigation or {}).get("ai_provider", "Gemini")

    col_rec, col_mit, col_agent = st.columns([1.05, 1.35, 1.0])

    # ----------------------------------------------------
    # COLUMN 1: AI Recommendations
    # ----------------------------------------------------
    with col_rec:
        render_html(f"""
        <div class="m3-col-header">
            <span class="m3-col-title">AI Recommendations</span>
            <span class="m3-gemini-pill">{esc(ai_provider)} Powered</span>
        </div>
        """)

        if not recommendations:
            st.caption("Strategic recommendations will appear here after running the workflow.")
        else:
            for rec in recommendations:
                prio = rec.get("priority", "Medium")
                pill_cls = {
                    "Critical": "pill-critical",
                    "High": "pill-high",
                    "Medium": "pill-medium",
                    "Low": "pill-low",
                }.get(prio, "pill-medium")
                category_tag = rec.get("category", "")
                rationale = rec.get("rationale", "")
                extra = f"<div style='margin-top:6px;font-size:11px;color:#64748b;'><strong>{esc(category_tag)}</strong>" + (f" &bull; {esc(rationale)}" if rationale else "") + "</div>" if (category_tag or rationale) else ""
                render_html(f"""
                <div class="m3-card">
                    <div class="m3-card-top">
                        <span class="m3-card-title">{esc(rec.get('title', 'Recommendation'))}</span>
                        <span class="m3-pill {pill_cls}">{esc(prio)}</span>
                    </div>
                    <p class="m3-card-desc">{esc(rec.get('description', ''))}</p>
                    {extra}
                </div>
                """)

    # ----------------------------------------------------
    # COLUMN 2: Risk Mitigation
    # ----------------------------------------------------
    with col_mit:
        render_html("""
        <div class="m3-col-header">
            <span class="m3-col-title">Risk Mitigation</span>
            <span style="font-size: 16px;">🛡️</span>
        </div>
        """)

        filter_options = ["All Risks", "Financial", "Market", "Technical", "Operational", "Competition & Regulatory"]
        selected_filter = st.radio(
            "Filter Risks",
            options=filter_options,
            horizontal=True,
            label_visibility="collapsed",
            key=f"{key_prefix}mit_filter_{pid}",
        )

        if selected_filter == "All Risks":
            filtered_strategies = strategies
        else:
            filtered_strategies = [
                s for s in strategies
                if s.get("risk_category", "").lower() == selected_filter.lower()
            ]

        if not strategies:
            st.caption("Targeted risk mitigation strategies will appear here after running the workflow.")
        elif not filtered_strategies:
            st.info(f"No specific {selected_filter} risk mitigation cards for this project.")
        else:
            for idx, item in enumerate(filtered_strategies):
                impact = item.get("impact_level", "High Impact")
                impact_cls = "m3-impact-high"
                if "crit" in impact.lower():
                    impact_cls = "m3-impact-critical"
                elif "med" in impact.lower():
                    impact_cls = "m3-impact-medium"
                elif "low" in impact.lower():
                    impact_cls = "m3-impact-low"

                risk_title = item.get("risk_title") or f"{item.get('risk_category', 'Risk')} Risk"
                score = item.get("risk_score", 0)
                render_html(f"""
                <div class="m3-card">
                    <div class="m3-card-top">
                        <span class="m3-risk-label">&#9888;&#65039; {esc(risk_title)} ({score}%)</span>
                        <span class="m3-impact-badge {impact_cls}">{esc(impact)}</span>
                    </div>
                    <div class="m3-card-title" style="margin-bottom: 4px;">{esc(item.get('strategy', ''))}</div>
                    <p class="m3-card-desc">{esc(item.get('description', ''))}</p>
                </div>
                """)

                steps = item.get("action_steps", [])
                outcome = item.get("expected_outcome", "")
                if steps or outcome:
                    with st.expander(f"Action Plan: {item.get('strategy', 'Details')}", expanded=False):
                        if steps:
                            st.markdown("**Action Steps:**")
                            for step in steps:
                                st.write(f"- {step}")
                        if outcome:
                            st.markdown(f"**Expected Outcome:** {outcome}")

    # ----------------------------------------------------
    # COLUMN 3: LangGraph Agent
    # ----------------------------------------------------
    with col_agent:
        st.subheader("🔀 LangGraph Agent")

        for index, step in enumerate(workflow_steps, start=1):
            key = step.get("key", "")
            icon = STEP_STYLES.get(key, {}).get("icon", "⚙️")
            title = step.get("title", f"Stage {index}")
            subtitle = step.get("subtitle", "")
            status = step.get("status", "pending")
            detail = step.get("detail", "")

            with st.container(border=True):
                if status in ("completed", "warning", "failed"):
                    c_title, c_status = st.columns([3, 1.3])
                    with c_title:
                        st.markdown(f"**{index}. {icon} {title}**")
                    with c_status:
                        if status == "completed":
                            st.success("Done")
                        elif status == "warning":
                            st.warning("Checked")
                        else:
                            st.error("Failed")
                else:
                    st.markdown(f"**{index}. {icon} {title}**")

                if subtitle:
                    st.caption(subtitle)
                if detail:
                    st.write(detail)

    # Final Assessment Report Summary
    if final_report:
        st.markdown("---")
        exec_summary = final_report.get("executive_summary", "")
        top_prios = final_report.get("top_priorities", [])
        val_passed = final_report.get("validation_passed", True)
        val_notes = final_report.get("validation_notes", [])

        render_html(f"""
        <div class="m3-report-box">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <strong style="font-size:15px;">📄 Final Assessment Report &bull; {esc(final_report.get('project_name', p.get('project_name', '')))}</strong>
                <span class="m3-pill {'pill-medium' if val_passed else 'pill-high'}">{'Validated' if val_passed else 'Validated with Notes'}</span>
            </div>
            <p style="font-size:13.5px;color:#334155;margin-bottom:8px;">{esc(exec_summary)}</p>
            <div style="font-size:12.5px;color:#475569;">
                <strong>Risk Score:</strong> {final_report.get('overall_risk_score', 'N/A')} ({esc(final_report.get('risk_level', ''))}) &nbsp;|&nbsp;
                <strong>Success Probability:</strong> {final_report.get('success_probability', 'N/A')}% &nbsp;|&nbsp;
                <strong>Top Priorities:</strong> {esc(', '.join(top_prios) if top_prios else 'N/A')}
            </div>
        </div>
        """)

        if val_notes:
            with st.expander("Validation Notes"):
                for note in val_notes:
                    st.write(f"- {note}")


# ==============================================================================
# TAB 1: Project Input Form
# ==============================================================================
with tab_input:
    with st.form("project_form"):
        name = st.text_input("Startup / Project Name", placeholder="e.g. FoodFlow Delivery")
        c1, c2 = st.columns(2)
        ptype = c1.selectbox("Project Type", ["startup", "college_project", "hackathon", "business_plan"])
        industry = c2.selectbox("Industry", ["Technology", "Healthcare", "Education", "Finance", "E-commerce", "Food & Beverage", "Logistics", "Other"])
        model = c1.selectbox("Business Model", ["SaaS", "Marketplace", "B2C", "B2B", "Direct-to-Consumer", "Non-profit", "Other"])
        budget = c2.number_input("Budget (USD)", min_value=1.0, value=100000.0, step=1000.0)
        market = st.text_input("Target Market", placeholder="e.g. Metro cities in India")
        desc = st.text_area("Project Description", placeholder="Describe your product idea, target users, and unique selling proposition (min 20 characters)")
        submitted = st.form_submit_button("🚀 Submit & Run Full AI Analysis")

    if submitted:
        payload = dict(
            project_name=name,
            project_type=ptype,
            industry=industry,
            business_model=model,
            budget=budget,
            target_market=market,
            description=desc
        )
        try:
            r = requests.post(f"{API}/api/projects", json=payload, timeout=30)
            if r.status_code != 201:
                err_msg = r.text
                try:
                    err_msg = r.json().get("detail", r.text)
                except Exception:
                    pass
                st.error(f"Failed to create project: {err_msg}")
            else:
                p_data = r.json()
                pid = p_data["project_id"]
                st.success(f"Project #{pid} ('{name}') saved successfully!")

                with st.spinner("1/5: Analysing market trends & competitors with AI..."):
                    requests.post(f"{API}/api/projects/{pid}/analyze", timeout=120)

                with st.spinner("2/5: Computing Risk Score Engine..."):
                    requests.post(f"{API}/api/projects/{pid}/risk-assessment", timeout=30)

                with st.spinner("3/5: Generating AI SWOT Analysis..."):
                    requests.post(f"{API}/api/projects/{pid}/swot", timeout=120)

                with st.spinner("4/5: Performing Feasibility Assessment..."):
                    requests.post(f"{API}/api/projects/{pid}/feasibility", timeout=120)

                with st.spinner("5/5: Running LangGraph Strategic Reasoning & Mitigation Agent..."):
                    requests.post(f"{API}/api/projects/{pid}/mitigation", json={"provider": "auto"}, timeout=120)

                full_resp = requests.get(f"{API}/api/projects/{pid}", timeout=10)
                if full_resp.ok:
                    p_data = full_resp.json()

                st.success("🎉 Full Project Analysis & Milestone 3 Recommendations Completed!")

                st.markdown("---")
                st.subheader("📈 Market Intelligence & Competitor Landscape")
                show_market_analysis(p_data)

                st.markdown("---")
                st.subheader("🎯 Risk Assessment, SWOT & Feasibility Evaluation")
                show_strategic_dashboard(p_data, key_prefix="input_")

                st.markdown("---")
                show_recommendations_workspace(p_data, key_prefix="input_")

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to backend API at http://localhost:8000. Please ensure the backend server is running.")
        except Exception as e:
            st.error(f"Error: {e}")


# ==============================================================================
# TAB 2: Risk Assessment Tab (Market, Risk Score, SWOT, Feasibility)
# ==============================================================================
with tab_risk:
    try:
        all_projects = fetch_projects()
        if not all_projects:
            st.info("No projects recorded yet. Submit a project in 'Project Input' first.")
        else:
            project_names = {f"#{p['project_id']} - {p['project_name']} ({p['project_type']})": p for p in all_projects}
            selected_label = st.selectbox("Select Project to View Risk Assessment", list(project_names.keys()), key="risk_tab_select")
            selected_proj = project_names[selected_label]

            st.markdown(f"**Industry:** {selected_proj['industry']} | **Model:** {selected_proj['business_model']} | **Budget:** ${selected_proj['budget']:,.2f} | **Target:** {selected_proj['target_market']}")
            st.markdown(f"*{selected_proj['description']}*")
            st.markdown("---")

            t_mkt, t_strat = st.tabs(["📈 Market & Competitors", "🎯 Risk, SWOT & Feasibility"])
            with t_mkt:
                show_market_analysis(selected_proj)
            with t_strat:
                show_strategic_dashboard(selected_proj, key_prefix="risk_tab_")
    except Exception:
        st.warning(f"Could not connect to backend at {API}. Ensure FastAPI is running.")


# ==============================================================================
# TAB 3: Recommendations & Strategic Reasoning (Milestone 3)
# ==============================================================================
with tab_recommendations:
    try:
        all_projects = fetch_projects()
        if not all_projects:
            st.info("No projects recorded yet. Submit a project in 'Project Input' first.")
        else:
            project_names = {f"#{p['project_id']} - {p['project_name']} ({p['project_type']})": p for p in all_projects}
            selected_label = st.selectbox("Select Project for Recommendations & Mitigation", list(project_names.keys()), key="rec_tab_select")
            selected_proj = project_names[selected_label]

            show_recommendations_workspace(selected_proj, key_prefix="rec_tab_")
    except Exception:
        st.warning(f"Could not connect to backend at {API}. Ensure FastAPI is running.")
