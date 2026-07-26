import streamlit as st
from openai import OpenAI
import base64
import json
import os
import math
import fitz  # PyMuPDF
import pandas as pd
from datetime import datetime
from fpdf import FPDF
from fpdf.enums import XPos, YPos

st.set_page_config(page_title="ArcFlash AI", page_icon="⚡", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stMarkdown, p, span, div { font-family: 'Inter', sans-serif; }

.block-container { padding-top: 2.5rem; max-width: 1100px; }

/* Header band */
.af-header {
    background: linear-gradient(135deg, #0F2438 0%, #0A1929 100%);
    border: 1px solid #1E3A52;
    border-left: 4px solid #FF6B35;
    border-radius: 10px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.8rem;
}
.af-header h1 { font-size: 1.9rem; font-weight: 800; margin: 0; color: #E6EDF3; letter-spacing: -0.02em; }
.af-header .accent { color: #FF6B35; }
.af-header p { margin: 0.35rem 0 0 0; color: #8DA2B5; font-size: 1rem; font-weight: 400; }

/* Section labels */
.af-step {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; font-weight: 500;
    color: #FF6B35; letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 1.2rem 0 0.2rem 0;
}
h2, h3 { color: #E6EDF3 !important; font-weight: 700 !important; letter-spacing: -0.01em; }

/* Buttons */
.stButton > button {
    border-radius: 8px; font-weight: 600; border: 1px solid #1E3A52;
}
.stButton > button[kind="primary"] {
    background: #FF6B35; border: none; color: #0A1929;
}
.stButton > button[kind="primary"]:hover { background: #ff7d4d; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #0F2438; border: 1px solid #1E3A52;
    border-radius: 10px; padding: 1rem 1.2rem;
}

/* Dividers */
hr { border-color: #1E3A52 !important; }

.stDataFrame { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="af-header">
  <h1>Arc<span class="accent">Flash</span> AI ⚡</h1>
  <p>Upload a single-line diagram. Get a reviewed power-system study in minutes, not weeks.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Helpers ----------

def pdf_to_png_bytes(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    page = doc.load_page(0)
    pix = page.get_pixmap(dpi=200)
    return pix.tobytes("png")

EXTRACTION_PROMPT = """You are an electrical engineer extracting the network from a single-line diagram (SLD).

Return ONLY valid JSON. No markdown, no code fences, no prose. Fill this exact schema:

{
  "buses": [{"id": "", "voltage_kv": 0, "confidence": 0.0}],
  "sources": [{"id": "", "fault_mva": 0, "voltage_kv": 0, "confidence": 0.0}],
  "transformers": [{"id": "", "kva": 0, "hv_kv": 0, "lv_kv": 0, "z_percent": 0, "vector_group": "", "from_bus": "", "to_bus": "", "confidence": 0.0}],
  "cables": [{"id": "", "cores": "", "size_sqmm": 0, "material": "", "length_m": 0, "from_bus": "", "to_bus": "", "confidence": 0.0}],
  "breakers": [{"id": "", "type": "", "rating_a": 0, "at_bus": "", "confidence": 0.0}],
  "loads": [{"id": "", "kw": 0, "type": "", "at_bus": "", "confidence": 0.0}]
}

Rules:
- confidence is your certainty for that element, 0.0 to 1.0.
- Use bus names exactly as labeled (e.g. "BUS-1", "BUS-2") for from_bus/to_bus/at_bus.
- For CABLES: trace the wire in the drawing. from_bus is the bus or breaker it starts at; to_bus is the LOAD or equipment it feeds (e.g. a cable from BUS-2 through CB-1 to LOAD-1 has from_bus "BUS-2" and to_bus "LOAD-1"). Never leave to_bus empty if the cable clearly connects to a load.
- If a value is not shown, use 0 for numbers or "" for strings and set confidence low.
- Return ONLY the JSON object."""


def extract_network(png_bytes):
    client = OpenAI(api_key=st.secrets.get("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY")))
    b64 = base64.standard_b64encode(png_bytes).decode("utf-8")
    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=4000,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": EXTRACTION_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
    )
    return response.choices[0].message.content


def clean_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


def short_circuit_study(network):
    c = 1.0
    results = []
    sources = network.get("sources", [])
    buses = network.get("buses", [])
    transformers = network.get("transformers", [])
    if not sources or not buses:
        return results
    src = sources[0]
    s_fault_mva = float(src.get("fault_mva", 0) or 0)
    src_kv = float(src.get("voltage_kv", 0) or 0)
    z_source_hv = c * (src_kv ** 2) / s_fault_mva if (s_fault_mva > 0 and src_kv > 0) else 0.0
    bus_kv = {b["id"]: float(b.get("voltage_kv", 0) or 0) for b in buses}
    for bus in buses:
        bid = bus["id"]
        v_ll = bus_kv.get(bid, 0.0)
        if v_ll <= 0:
            continue
        feeding_tx = next((tx for tx in transformers if tx.get("to_bus") == bid), None)
        if feeding_tx is not None:
            v_lv = float(feeding_tx.get("lv_kv", v_ll) or v_ll)
            v_hv = float(feeding_tx.get("hv_kv", src_kv) or src_kv)
            kva = float(feeding_tx.get("kva", 0) or 0)
            z_pct = float(feeding_tx.get("z_percent", 0) or 0)
            s_mva = kva / 1000.0
            z_source_lv = z_source_hv * (v_lv / v_hv) ** 2 if v_hv > 0 else 0.0
            z_tx = (z_pct / 100.0) * (v_lv ** 2) / s_mva if s_mva > 0 else 0.0
            z_total = z_source_lv + z_tx
            v_calc = v_lv
        else:
            z_total = z_source_hv
            v_calc = v_ll
        ik_ka = c * v_calc / (math.sqrt(3) * z_total) if z_total > 0 else 0.0
        results.append({"bus": bid, "voltage_kv": round(v_calc, 3),
                        "z_total_ohm": round(z_total, 4), "fault_kA": round(ik_ka, 2)})
    return results


def arc_flash_study(sc_results, clearing_time_s, working_distance_mm, lv_threshold_kv=1.0):
    def ppe_category(cal):
        if cal <= 1.2: return "Cat 0 (min PPE)"
        elif cal <= 8: return "Cat 2"
        elif cal <= 25: return "Cat 3"
        elif cal <= 40: return "Cat 4"
        else: return "DANGER (>40)"
    results = []
    for r in sc_results:
        v = r["voltage_kv"]
        if v > lv_threshold_kv:
            continue
        ibf = r["fault_kA"]
        t, d = clearing_time_s, working_distance_mm
        if v > 0 and ibf > 0 and d > 0:
            e_j = 2.142e6 * v * ibf * (t / (d ** 2))
            e_cal = e_j / 4.184
            afb = math.sqrt(2.142e6 * v * ibf * t / (1.2 * 4.184))
        else:
            e_cal, afb = 0.0, 0.0
        results.append({"bus": r["bus"], "fault_kA": ibf,
                        "incident_energy_cal": round(e_cal, 2),
                        "arc_flash_boundary_mm": round(afb, 0),
                        "ppe_category": ppe_category(e_cal)})
    return results


def generate_report(network, sc_results, af_results, study_inputs):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    NX = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT}

    def watermark():
        pdf.set_text_color(230, 230, 230)
        pdf.set_font("Helvetica", "B", 50)
        with pdf.rotation(45, x=105, y=150):
            pdf.text(35, 160, "DRAFT")
        pdf.set_text_color(0, 0, 0)

    def band(txt):
        pdf.set_fill_color(15, 36, 56)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 9, f"  {txt}", fill=True, **NX)
        pdf.set_text_color(0, 0, 0)

    pdf.add_page(); watermark()
    pdf.set_font("Helvetica", "B", 22)
    pdf.cell(0, 15, "Power System Study Report", align="C", **NX)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, "Short-Circuit & Arc-Flash Analysis", align="C", **NX)
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%d %b %Y, %H:%M')}", align="C", **NX)
    pdf.cell(0, 8, "Standards: IEC 60909 (short circuit), IEEE 1584 (arc flash)", align="C", **NX)
    pdf.ln(15)
    band("STATUS: DRAFT - Requires review by a licensed Professional Engineer")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, "Produced by ArcFlash AI. Network data was extracted by AI from a "
        "single-line diagram and verified by the user. Results are preliminary and must be "
        "reviewed and stamped by a licensed engineer before use.")

    pdf.add_page(); watermark()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "1. Assumptions & Methodology", **NX)
    pdf.set_font("Helvetica", "", 10); pdf.ln(2)
    pdf.multi_cell(0, 6,
        "Short-Circuit (IEC 60909, impedance method):\n"
        "  Z_source = c * V^2 / S_fault\n"
        "  Z_transformer = (Z% / 100) * V_lv^2 / S_rated\n"
        "  Ik = c * V_LL / (sqrt(3) * Z_total),  voltage factor c = 1.0\n\n"
        "Arc-Flash (simplified IEEE 1584, low-voltage buses only):\n"
        f"  Clearing time: {study_inputs['clearing']} s\n"
        f"  Working distance: {study_inputs['distance']} mm\n"
        "  PPE per NFPA 70E incident-energy thresholds.\n"
        "  Arc-flash reported only for LV buses (<=1 kV) where the simplified model\n"
        "  is valid. Medium-voltage requires full IEEE 1584-2018 modeling.")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "2. Network Model", **NX)
    pdf.set_font("Helvetica", "", 10)
    for s in network.get("sources", []):
        pdf.cell(0, 6, f"  Source {s.get('id')}: {s.get('fault_mva')} MVA at {s.get('voltage_kv')} kV", **NX)
    for tx in network.get("transformers", []):
        pdf.cell(0, 6, f"  Transformer {tx.get('id')}: {tx.get('kva')} kVA, "
                 f"{tx.get('hv_kv')}/{tx.get('lv_kv')} kV, Z={tx.get('z_percent')}%", **NX)

    pdf.add_page(); watermark()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "3. Short-Circuit Results", **NX); pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10); pdf.set_fill_color(220, 220, 220)
    pdf.cell(60, 8, "Bus", border=1, fill=True)
    pdf.cell(50, 8, "Voltage (kV)", border=1, fill=True)
    pdf.cell(60, 8, "Fault Current (kA)", border=1, fill=True, **NX)
    pdf.set_font("Helvetica", "", 10)
    for r in sc_results:
        pdf.cell(60, 8, str(r["bus"]), border=1)
        pdf.cell(50, 8, f"{r['voltage_kv']:.3f}", border=1)
        pdf.cell(60, 8, f"{r['fault_kA']:.2f}", border=1, **NX)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "4. Arc-Flash Results (LV buses)", **NX); pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10); pdf.set_fill_color(220, 220, 220)
    pdf.cell(35, 8, "Bus", border=1, fill=True)
    pdf.cell(50, 8, "Energy (cal/cm2)", border=1, fill=True)
    pdf.cell(45, 8, "Boundary (mm)", border=1, fill=True)
    pdf.cell(40, 8, "PPE Category", border=1, fill=True, **NX)
    pdf.set_font("Helvetica", "", 10)
    if af_results:
        for r in af_results:
            pdf.cell(35, 8, str(r["bus"]), border=1)
            pdf.cell(50, 8, f"{r['incident_energy_cal']:.2f}", border=1)
            pdf.cell(45, 8, f"{r['arc_flash_boundary_mm']:.0f}", border=1)
            pdf.cell(40, 8, str(r["ppe_category"]), border=1, **NX)
    else:
        pdf.cell(0, 8, "No LV buses in scope.", **NX)

    return bytes(pdf.output())


# ---------- UI: Step 1 Upload ----------
st.markdown('<div class="af-step">Step 1 · Upload</div>', unsafe_allow_html=True)
col1, col2 = st.columns([3, 1])
with col1:
    uploaded = st.file_uploader("Single-line diagram (PNG, JPG or PDF)", type=["png", "jpg", "jpeg", "pdf"])
with col2:
    st.write("")
    st.write("")
    use_sample = st.button("📄 Try sample")

png_bytes = None
if use_sample:
    if os.path.exists("sample_sld_1.png"):
        with open("sample_sld_1.png", "rb") as f:
            png_bytes = f.read()
        st.session_state["png_bytes"] = png_bytes
    else:
        st.error("sample_sld_1.png not found in this folder.")

if uploaded is not None:
    raw = uploaded.read()
    png_bytes = pdf_to_png_bytes(raw) if uploaded.name.lower().endswith(".pdf") else raw
    st.session_state["png_bytes"] = png_bytes

png_bytes = st.session_state.get("png_bytes", png_bytes)

if png_bytes:
    left, right = st.columns([1, 1])
    with left:
        st.image(png_bytes, caption="Uploaded diagram", use_container_width=True)
    with right:
        st.markdown('<div class="af-step">Step 2 · Extract</div>', unsafe_allow_html=True)
        st.write("The AI reads the drawing and builds the electrical network.")
        if st.button("🔍 Extract network", type="primary"):
            with st.spinner("Reading your drawing…"):
                try:
                    raw_text = extract_network(png_bytes)
                    st.session_state["network"] = json.loads(clean_json(raw_text))
                    st.success("Extraction complete. Review below.")
                except json.JSONDecodeError:
                    st.error("Could not parse the response:")
                    st.code(raw_text)
                except Exception as e:
                    st.error(f"Error: {e}")

if "network" in st.session_state:
    data = st.session_state["network"]
    st.divider()
    st.markdown('<div class="af-step">Step 3 · Review & correct</div>', unsafe_allow_html=True)
    st.subheader("Verify the extracted network")
    st.info("The AI extracted this from your drawing. Check every value before running — you're the engineer of record.")
    edited = {}
    for category in ["sources", "buses", "transformers", "cables", "breakers", "loads"]:
        rows = data.get(category, [])
        if rows:
            st.markdown(f"**{category.capitalize()}**")
            df = pd.DataFrame(rows)
            if "confidence" in df.columns:
                low = df[df["confidence"] < 0.7]
                if not low.empty:
                    st.warning(f"⚠️ {len(low)} {category} row(s) below 70% confidence — check carefully.")
            edited[category] = st.data_editor(df, num_rows="dynamic", key=f"edit_{category}", use_container_width=True)
    if st.button("💾 Save corrections"):
        for cat, df in edited.items():
            st.session_state["network"][cat] = df.to_dict("records")
        st.success("Corrections saved.")

    st.divider()
    st.markdown('<div class="af-step">Step 4 · Short-circuit study</div>', unsafe_allow_html=True)
    st.subheader("⚡ Short-Circuit (IEC 60909)")
    st.caption("Three-phase symmetrical fault current at each bus. Impedance method, voltage factor c = 1.0.")
    if st.button("Run short-circuit analysis", type="primary"):
        results = short_circuit_study(st.session_state["network"])
        if not results:
            st.error("Need at least one source and one bus with valid voltages.")
        else:
            st.session_state["sc_results"] = results
            rdf = pd.DataFrame(results)
            rdf.columns = ["Bus", "Voltage (kV)", "Total Z (Ω)", "Fault Current (kA)"]
            st.dataframe(rdf.style.format({"Voltage (kV)": "{:.3f}", "Total Z (Ω)": "{:.4f}",
                         "Fault Current (kA)": "{:.2f}"}), use_container_width=True)
            worst = max(results, key=lambda r: r["fault_kA"])
            st.metric("Highest fault current", f"{worst['fault_kA']:.2f} kA", f"at {worst['bus']}")

    if "sc_results" in st.session_state:
        st.divider()
        st.markdown('<div class="af-step">Step 5 · Arc-flash study</div>', unsafe_allow_html=True)
        st.subheader("🔥 Arc-Flash (simplified IEEE 1584, LV buses)")
        st.caption("Reported for low-voltage buses only, where the simplified model is valid.")
        c1, c2 = st.columns(2)
        with c1:
            clearing = st.number_input("Protective device clearing time (s)", value=0.20, min_value=0.01, max_value=5.0, step=0.05)
        with c2:
            distance = st.number_input("Working distance (mm)", value=610, min_value=100, max_value=2000, step=10)
        if st.button("Run arc-flash analysis", type="primary"):
            af = arc_flash_study(st.session_state["sc_results"], clearing, distance)
            st.session_state["af_results"] = af
            st.session_state["study_inputs"] = {"clearing": clearing, "distance": distance}
            if af:
                adf = pd.DataFrame(af)
                adf.columns = ["Bus", "Fault (kA)", "Incident Energy (cal/cm²)", "AF Boundary (mm)", "PPE Category"]
                def color_ppe(val):
                    # muted tones that sit calmly on the navy theme
                    if "DANGER" in str(val): return "background-color: #3d1f1f; color: #ff9b8a"
                    if "Cat 4" in str(val) or "Cat 3" in str(val): return "background-color: #3a2a1a; color: #ffb877"
                    if "Cat 2" in str(val): return "background-color: #1a2a3d; color: #7fb0e0"
                    return "background-color: #1a3226; color: #7fd0a0"
                st.dataframe(adf.style.format({"Fault (kA)": "{:.2f}", "Incident Energy (cal/cm²)": "{:.2f}",
                             "AF Boundary (mm)": "{:.0f}"}).map(color_ppe, subset=["PPE Category"]),
                             use_container_width=True)
                worst = max(af, key=lambda r: r["incident_energy_cal"])
                st.metric("Highest incident energy", f"{worst['incident_energy_cal']:.2f} cal/cm²",
                          f"{worst['ppe_category']} at {worst['bus']}")
            else:
                st.info("No LV buses (<=1 kV) in this network.")
            st.caption("⚠️ Simplified model. Draft — requires review by a licensed engineer.")

    if "sc_results" in st.session_state:
        st.divider()
        st.markdown('<div class="af-step">Step 6 · Report</div>', unsafe_allow_html=True)
        st.subheader("📄 Client-ready report")
        if st.button("Generate PDF report", type="primary"):
            pdf_bytes = generate_report(
                st.session_state["network"],
                st.session_state["sc_results"],
                st.session_state.get("af_results", []),
                st.session_state.get("study_inputs", {"clearing": 0.2, "distance": 610}),
            )
            st.download_button("⬇️ Download report (PDF)", data=pdf_bytes,
                               file_name="PowerSystemStudy_DRAFT.pdf", mime="application/pdf")
            st.success("Report ready — download above.")
