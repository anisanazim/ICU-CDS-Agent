"""
data_generator.py
-----------------
Generates all synthetic ICU clinical data for the CDS-Agent project.
Produces realistic, structured documents across 5 file types:
  - PDF  : clinical guidelines (Sepsis, ARDS, AKI)
  - DOCX : nursing notes, progress notes
  - XLSX : time-series vitals and lab trends
  - TXT  : admission notes, consult notes, radiology reports
  - PNG  : synthetic chest X-ray images with DICOM-style overlays

Run: python src/ingestion/data_generator.py
"""

import os
import random
import math
from datetime import datetime, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Directory paths (relative to project root)
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[2]  # project root
PDF_DIR  = BASE / "data_source" / "pdf"
DOC_DIR  = BASE / "data_source" / "doc"
CSV_DIR  = BASE / "data_source" / "csv"
TXT_DIR  = BASE / "data_source" / "txt"
OTHER_DIR = BASE / "data_source" / "other"

for d in [PDF_DIR, DOC_DIR, CSV_DIR, TXT_DIR, OTHER_DIR]:
    d.mkdir(parents=True, exist_ok=True)

random.seed(42)  # reproducible

# ---------------------------------------------------------------------------
# Patient registry - 5 synthetic ICU patients
# ---------------------------------------------------------------------------
PATIENTS = [
    {
        "id": "P001", "name": "James Harrington", "age": 67, "sex": "M",
        "mrn": "MRN-4821", "admission": "2024-01-10",
        "diagnosis": "Septic Shock (intra-abdominal source)",
        "comorbidities": ["T2DM", "CKD Stage 3", "HTN"],
        "icu_day": 5,
    },
    {
        "id": "P002", "name": "Maria Santos", "age": 54, "sex": "F",
        "mrn": "MRN-5193", "admission": "2024-01-14",
        "diagnosis": "Severe ARDS (COVID-19 associated)",
        "comorbidities": ["Obesity BMI 38", "Hypertension"],
        "icu_day": 8,
    },
    {
        "id": "P003", "name": "Robert Chen", "age": 72, "sex": "M",
        "mrn": "MRN-6047", "admission": "2024-01-16",
        "diagnosis": "Acute Kidney Injury (AKI Stage 3)",
        "comorbidities": ["CKD Stage 2", "Heart Failure EF 35%", "AF"],
        "icu_day": 3,
    },
    {
        "id": "P004", "name": "Dorothy Williams", "age": 61, "sex": "F",
        "mrn": "MRN-7234", "admission": "2024-01-18",
        "diagnosis": "Cardiogenic Shock post-STEMI",
        "comorbidities": ["CAD", "T2DM", "Dyslipidemia"],
        "icu_day": 2,
    },
    {
        "id": "P005", "name": "Ahmed Al-Rashid", "age": 49, "sex": "M",
        "mrn": "MRN-8901", "admission": "2024-01-20",
        "diagnosis": "Severe Pneumonia with Respiratory Failure",
        "comorbidities": ["COPD GOLD III", "Tobacco use disorder"],
        "icu_day": 6,
    },
]


# ===========================================================================
# 1.  PDF GENERATOR - Clinical Guidelines
# ===========================================================================

def generate_pdfs():
    """Creates 3 multi-section clinical guideline PDFs."""
    from fpdf import FPDF

    guidelines = [
        {
            "filename": "surviving_sepsis_campaign_guidelines.pdf",
            "title": "Surviving Sepsis Campaign: International Guidelines",
            "subtitle": "Management of Sepsis and Septic Shock - 2023 Update",
            "sections": [
                ("Definition & Diagnostic Criteria",
                 """Sepsis is defined as life-threatening organ dysfunction caused by a dysregulated host
response to infection (Singer et al., JAMA 2016). Organ dysfunction is identified by an
acute change in total SOFA score >= 2 points.

Septic shock is a subset of sepsis with circulatory, cellular, and metabolic abnormalities
that substantially increase mortality. Clinical identification requires:
  - Vasopressor requirement to maintain MAP >= 65 mmHg
  - Serum lactate > 2 mmol/L in the absence of hypovolemia

qSOFA (quick SOFA) bedside criteria (2 of 3 positive suggests high risk):
  - Altered mentation (GCS < 15)
  - Respiratory rate >= 22 breaths/min
  - Systolic BP <= 100 mmHg"""),

                ("Initial Resuscitation (Hour-1 Bundle)",
                 """The Hour-1 Bundle should be initiated immediately upon sepsis recognition:

  1. MEASURE lactate. Re-measure lactate if initial lactate > 2 mmol/L.
  2. OBTAIN blood cultures before administering antibiotics.
  3. ADMINISTER broad-spectrum antibiotics within 1 hour of recognition.
  4. BEGIN rapidly administered crystalloid 30 mL/kg for hypotension or lactate >= 4 mmol/L.
  5. APPLY vasopressors if patient remains hypotensive during or after fluid resuscitation
     to maintain MAP >= 65 mmHg.

Evidence recommendation: STRONG - high quality evidence (Grade 1A).

Fluid resuscitation: Use balanced crystalloids (Lactated Ringer's preferred over normal
saline based on SMART and SALT-ED trials). Avoid Hetastarch (HES) due to increased
risk of renal injury and death (Grade 1B contra-indication)."""),

                ("Vasopressor & Hemodynamic Management",
                 """Norepinephrine is the FIRST-LINE vasopressor for septic shock.
Target MAP >= 65 mmHg (individualize for patients with chronic hypertension).

Second-line vasopressors:
  - Vasopressin 0.03 units/min added to norepinephrine (Grade 2B) to raise MAP
    or decrease norepinephrine dose
  - Epinephrine added when additional agent needed to maintain MAP (Grade 2B)
  - Dopamine: alternative to norepinephrine ONLY in selected patients with low
    risk of tachyarrhythmias (Grade 2C)

Corticosteroids: IV hydrocortisone 200 mg/day recommended if hemodynamic
stability not achieved despite adequate fluid resuscitation and vasopressors (Grade 2C).

Dynamic fluid responsiveness testing (PLR, PPV, SVV) preferred over CVP
for guiding fluid therapy (Grade 2B)."""),

                ("Antibiotic Therapy",
                 """Empiric antibiotic therapy should be initiated within 1 HOUR of sepsis recognition.
Delay in antibiotic administration is associated with increased mortality (each hour of
delay increases mortality by 7%).

Principles of empiric coverage:
  - Cover all likely pathogens based on clinical syndrome and local epidemiology
  - Use broad-spectrum agent(s) initially, then de-escalate based on cultures (Grade 1B)
  - Combination therapy recommended for septic shock (Grade 2B)
  - Duration: 7-10 days adequate for most serious infections
  - Daily assessment for de-escalation: procalcitonin-guided discontinuation (Grade 2B)

Source control: Identify and control the infection source within 6-12 hours.
Surgical or procedural intervention should not be delayed for hemodynamic optimization
if source control is the only means of achieving resuscitation.

Lactate clearance target: >= 10% decrease per 2 hours indicates adequate resuscitation
response. Persistent lactate elevation (> 2 mmol/L at 2h) warrants reassessment."""),

                ("Organ Support & Monitoring",
                 """MECHANICAL VENTILATION (if required):
  - Tidal volume: 6 mL/kg predicted body weight (lung-protective) - Grade 1A
  - Plateau pressure: <= 30 cmH2O - Grade 1B
  - PEEP: higher PEEP strategy for moderate-severe ARDS - Grade 2C
  - SpO2 target: 92-96% (avoid hyperoxia)
  - Prone positioning for severe ARDS (PaO2/FiO2 < 150) for >= 16 hours - Grade 1B

GLUCOSE MANAGEMENT:
  - Target blood glucose 140-180 mg/dL using insulin protocol - Grade 1A
  - Avoid hypoglycemia (< 70 mg/dL)

RENAL REPLACEMENT THERAPY (RRT):
  - Initiate RRT when AKI leads to life-threatening complications:
    refractory metabolic acidosis, hyperkalemia, fluid overload, uremia
  - Continuous RRT preferred in hemodynamically unstable patients - Grade 2B

DVT PROPHYLAXIS: Pharmacological prophylaxis (LMWH preferred) unless contraindicated.
STRESS ULCER PROPHYLAXIS: PPI or H2 blocker in patients with risk factors (Grade 2B)."""),
            ],
        },
        {
            "filename": "ards_berlin_definition_management.pdf",
            "title": "Acute Respiratory Distress Syndrome (ARDS)",
            "subtitle": "Berlin Definition, Risk Stratification & Management Protocol",
            "sections": [
                ("Berlin Definition & Severity Classification",
                 """The Berlin Definition (JAMA 2012) stratifies ARDS into three mutually exclusive
categories based on degree of hypoxemia:

  MILD ARDS:   PaO2/FiO2 ratio 200-300 mmHg with PEEP/CPAP >= 5 cmH2O
  MODERATE ARDS: PaO2/FiO2 ratio 100-200 mmHg with PEEP >= 5 cmH2O
  SEVERE ARDS:  PaO2/FiO2 ratio < 100 mmHg with PEEP >= 5 cmH2O

All categories require:
  1. Timing: within 1 week of known insult or new/worsening respiratory symptoms
  2. Chest imaging: bilateral opacities not fully explained by effusions,
     lobar/lung collapse, or nodules
  3. Origin of edema: respiratory failure not fully explained by cardiac failure
     or fluid overload (echo recommended to exclude hydrostatic edema)

Hospital mortality: Mild ~27%, Moderate ~32%, Severe ~45% (Berlin validation cohort)"""),

                ("Lung-Protective Ventilation",
                 """CORE PRINCIPLE: Prevent ventilator-induced lung injury (VILI) through:
  - Volutrauma prevention (limit tidal volume)
  - Barotrauma prevention (limit plateau pressure)
  - Atelectrauma prevention (appropriate PEEP)

RECOMMENDED SETTINGS:
  Tidal Volume (Vt): 4-6 mL/kg PREDICTED body weight
    PBW male = 50 + 0.91 x (height_cm - 152.4)
    PBW female = 45.5 + 0.91 x (height_cm - 152.4)
  Respiratory Rate: adjust to maintain pH 7.25-7.45 (max 35/min)
  Plateau Pressure: maintain <= 30 cmH2O
  Driving Pressure (Pplat - PEEP): target < 15 cmH2O
  FiO2 / PEEP: titrate using ARDSnet FiO2/PEEP table

PERMISSIVE HYPERCAPNIA: Accept PaCO2 up to 50-70 mmHg and pH as low as 7.15-7.20
if needed to maintain safe plateau pressures.

THE ARDSNET TRIAL (NEJM 2000): Demonstrated 22% relative reduction in mortality
with low Vt (6 mL/kg) vs conventional (12 mL/kg). NNT = 13."""),

                ("Prone Positioning & Adjunctive Therapies",
                 """PRONE POSITIONING:
  Indicated for: PaO2/FiO2 < 150 mmHg (severe-moderate ARDS)
  Duration: >= 16 consecutive hours per session
  PROSEVA trial (NEJM 2013): 16% absolute reduction in 28-day mortality
  Mechanism: improves V/Q matching, reduces overdistension of dorsal lung units

  Contraindications: spine instability, open chest/abdomen, elevated ICP,
  recent cardiac surgery, unstable fractures

NEUROMUSCULAR BLOCKADE (NMB):
  Consider early cisatracurium infusion for first 48h in severe ARDS
  ACURASYS trial: 37.4% relative reduction in 90-day mortality (Grade 2B)
  Note: ROSE trial did not confirm benefit - use clinical judgment

INHALED NITRIC OXIDE (iNO):
  Rescue therapy for refractory hypoxemia
  Improves oxygenation in ~60% of patients but no mortality benefit
  Wean carefully - abrupt discontinuation causes rebound hypoxemia

VENOVENOUS ECMO:
  Consider for severe ARDS (PaO2/FiO2 < 80) failing conventional therapy
  EOLIA trial: non-significant 11% absolute mortality reduction
  Refer to ECMO center if available"""),
            ],
        },
        {
            "filename": "aki_kdigo_protocol.pdf",
            "title": "Acute Kidney Injury (AKI): KDIGO Clinical Practice Guideline",
            "subtitle": "Diagnosis, Staging, Prevention & Management - ICU Implementation",
            "sections": [
                ("KDIGO Diagnostic Criteria & Staging",
                 """AKI is defined by ANY of the following (KDIGO 2012):
  - Increase in serum creatinine by >= 0.3 mg/dL within 48 hours
  - Increase in serum creatinine to >= 1.5x baseline within 7 days
  - Urine output < 0.5 mL/kg/h for >= 6 consecutive hours

STAGING:

  STAGE 1:
    Creatinine: 1.5-1.9x baseline OR increase >= 0.3 mg/dL
    Urine output: < 0.5 mL/kg/h for 6-12 hours

  STAGE 2:
    Creatinine: 2.0-2.9x baseline
    Urine output: < 0.5 mL/kg/h for >= 12 hours

  STAGE 3 (Severe AKI - highest mortality risk):
    Creatinine: >= 3.0x baseline OR >= 4.0 mg/dL OR initiation of RRT
      OR decrease in eGFR < 35 mL/min/1.73m2 in patients < 18 years
    Urine output: < 0.3 mL/kg/h for >= 24 hours OR anuria >= 12 hours

Key biomarkers: NGAL, KIM-1, cystatin C (early detection before creatinine rise)"""),

                ("Prevention & Risk Reduction",
                 """HIGH-RISK POPULATIONS (mandatory close monitoring):
  - Sepsis / septic shock (most common ICU cause of AKI)
  - Major surgery (cardiac, vascular, abdominal)
  - Contrast-induced nephropathy risk (eGFR < 60, diabetes, dehydration)
  - Nephrotoxic medications: NSAIDs, aminoglycosides, vancomycin, IV contrast

PREVENTION STRATEGIES:
  1. HEMODYNAMIC OPTIMIZATION: maintain MAP >= 65 mmHg (higher targets in
     CKD/hypertension). Avoid hypotension - each episode doubles AKI risk.
  2. VOLUME STATUS: avoid both hypovolemia AND fluid overload.
     Cumulative fluid balance > 10% body weight associated with worse outcomes.
  3. NEPHROTOXIN AVOIDANCE: eliminate or minimize nephrotoxic agents.
     For contrast: pre-hydration with isotonic saline (1 mL/kg/h x 12h) - Grade 1A
  4. GLYCEMIC CONTROL: maintain glucose 140-180 mg/dL - Grade 2C
  5. AVOID DIURETICS for prevention of AKI (Grade 1B contra-indication)
  6. MEDICATION DOSE ADJUSTMENT: all renally-cleared drugs must be dose-adjusted

Do NOT use dopamine for renal protection (Grade 1A) - evidence disproved"""),

                ("Renal Replacement Therapy (RRT) Indications",
                 """EMERGENT RRT INDICATIONS (initiate immediately):
  - Refractory hyperkalemia: K+ > 6.5 mEq/L not responsive to medical management
  - Refractory metabolic acidosis: pH < 7.15 from uremia or AKI
  - Refractory fluid overload: pulmonary edema not responsive to diuretics
  - Uremic complications: pericarditis, encephalopathy, bleeding

MODALITY SELECTION:
  Continuous RRT (CRRT) preferred for:
    - Hemodynamically unstable patients (MAP < 65 or vasopressors)
    - Elevated ICP (cerebral edema)
    - Severe fluid overload requiring precise balance
  Intermittent Hemodialysis (IHD) acceptable for:
    - Hemodynamically stable patients
    - Hyperkalemia requiring rapid correction
    - Drug removal (some intoxications)

TIMING: No benefit to early vs standard initiation in absence of emergent indications
(AKIKI and IDEAL-ICU trials). Wait for clinical indication to develop.

RRT DOSE: Effluent volume >= 20-25 mL/kg/h (Grade 1A). Higher doses do not improve
outcomes (ATN and RENAL trials).

ANTICOAGULATION for CRRT circuit: Regional citrate anticoagulation preferred over
systemic heparin to reduce bleeding risk (Grade 2B)."""),
            ],
        },
    ]

    for g in guidelines:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Title page
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_y(40)
        pdf.multi_cell(0, 10, g["title"], align="C")
        pdf.ln(6)
        pdf.set_font("Helvetica", "", 13)
        pdf.multi_cell(0, 8, g["subtitle"], align="C")
        pdf.ln(4)
        pdf.set_font("Helvetica", "I", 10)
        pdf.multi_cell(0, 6, "For clinical decision support use only. Always verify with current institutional protocols.", align="C")
        pdf.ln(10)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d')}  |  Version: 2024.1  |  Evidence-based clinical reference", align="C")

        for title, content in g["sections"]:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 10, title, ln=True)
            pdf.set_draw_color(60, 60, 60)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(4)
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 5.5, content)

        out_path = PDF_DIR / g["filename"]
        pdf.output(str(out_path))
        print(f"  [PDF] {out_path.name}")


# ===========================================================================
# 2.  DOCX GENERATOR - Nursing & Progress Notes
# ===========================================================================

def generate_docx():
    """Creates realistic ICU nursing notes and progress notes as .docx files."""
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    def add_heading(doc, text, level=1):
        p = doc.add_heading(text, level=level)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        return p

    def add_field(doc, label, value):
        p = doc.add_paragraph()
        run_label = p.add_run(f"{label}: ")
        run_label.bold = True
        run_label.font.size = Pt(10)
        run_value = p.add_run(value)
        run_value.font.size = Pt(10)
        p.paragraph_format.space_after = Pt(2)

    nursing_templates = [
        # P001 - Septic Shock
        {
            "patient": PATIENTS[0],
            "note_type": "Nursing Assessment Note",
            "shift": "Day Shift 07:00-19:00",
            "nurse": "RN Jennifer Walsh, BSN, CCRN",
            "content": {
                "Assessment": "Patient remains in septic shock, day 3 of ICU stay. Alert and oriented x2 (person, place). GCS 14. Pupils equal, round, reactive to light bilaterally. Cooperative with care.",
                "Hemodynamics": "Norepinephrine infusing at 0.18 mcg/kg/min. MAP maintaining 68-72 mmHg throughout shift. HR 102-116 bpm (sinus tachycardia). CVP 10 mmHg. Warm and flushed peripherally - distributive physiology ongoing.",
                "Respiratory": "On 4L NC, SpO2 95-97%. RR 22-26/min. Lungs clear to auscultation bilateral bases. No increased work of breathing noted.",
                "Renal": "Foley catheter in place. UO 28-35 mL/hr (0.4 mL/kg/hr - below target of 0.5 mL/kg/hr). Urine dark amber. Creatinine 1.8 (up from 1.4 yesterday). Notified MD - monitoring closely.",
                "GI/Nutrition": "Nasogastric tube in place. EN (Osmolite 1.5) running at 50 mL/hr. Abdomen soft, moderately distended. Bowel sounds hypoactive. No emesis.",
                "Lines/Access": "Right IJ triple-lumen CVC in place, dressing clean/dry/intact. Peripheral IV x2 (left AC, right hand). All sites without redness or swelling.",
                "Skin": "Stage 1 pressure injury noted on coccyx. Reposition q2h. Mepilex border applied. Wound care team notified.",
                "Labs (0600)": "WBC 18.4 K/uL, Lactic acid 2.8 mmol/L (down from 3.6), Procalcitonin 28.4 ng/mL, Cr 1.8 mg/dL, K+ 3.8 mEq/L. Blood cultures x2 drawn - 48h no growth.",
                "Interventions": "Norepinephrine titrated per MAP protocol. Insulin drip adjusted per glucose protocol (current glucose 162 mg/dL). Sequential compression devices bilateral lower extremities. Foley catheter care performed.",
                "Plan": "Continue hemodynamic support. Reassess vasopressor requirement in 4 hours. Monitor UO - notify MD if < 20 mL/hr x 2hrs. Repeat lactate at 18:00. Family meeting scheduled 14:00.",
            },
        },
        # P002 - ARDS
        {
            "patient": PATIENTS[1],
            "note_type": "Nursing Assessment Note",
            "shift": "Night Shift 19:00-07:00",
            "nurse": "RN Carlos Mendez, BSN, CCRN",
            "content": {
                "Assessment": "Intubated, sedated, prone positioned - day 2 of prone cycling. RASS -3. No spontaneous eye opening. Patient on propofol and fentanyl infusions. Cisatracurium (NMB) infusing - TOF 0/4 throughout shift.",
                "Respiratory/Ventilator": "Mode: A/C-VC. Vt 360 mL (6 mL/kg PBW 60 kg). RR set 20, total 20. FiO2 0.70. PEEP 14. Pplat 26 cmH2O. Driving pressure 12 cmH2O. SpO2 91-94%. Suctioning q4h - moderate thick yellowish secretions. CXR obtained - bilateral infiltrates, no new pneumothorax.",
                "Hemodynamics": "HR 88-96 bpm. BP 118-134/72-84 mmHg. No vasopressors. CVP 12. Well-positioned in prone - no pressure point issues.",
                "Prone Positioning": "Prone since 19:30 yesterday. Total prone time: 11 hours. Scheduled to return to supine at 11:30. Eyes: bilaterally taped, artificial tears q4h. Facial skin intact. All line access confirmed functional.",
                "Renal": "UO 42-65 mL/hr. Adequate. Cr stable at 0.9 mg/dL.",
                "Skin": "Full skin assessment in prone limited. Anterior skin assessment will occur with supination. Foam padding at bilateral iliac crests, knees, forehead, chest.",
                "Labs (00:00)": "ABG: pH 7.32, PaCO2 52, PaO2 74, HCO3 26, FiO2 0.70 → P/F ratio 106 (severe ARDS). CRP 184. WBC 14.2. Hgb 9.4 - transfusion threshold Hgb < 7.",
                "Plan": "Supinate at 11:30. Reassess P/F ratio 1h post-supination. Wean FiO2 if SpO2 > 94% consistently. Continue NMB. Family updated via phone (language interpreter used - Portuguese).",
            },
        },
        # P003 - AKI Progress Note (physician)
        {
            "patient": PATIENTS[2],
            "note_type": "ICU Progress Note",
            "shift": "Attending Physician Daily Note",
            "nurse": "Dr. Sarah Okonkwo, MD - Pulmonary/Critical Care",
            "content": {
                "Subjective": "ICU day 3. Patient with AKI Stage 3 on background of CKD2 and CHF. Oliguric since admission. Denies chest pain. Reports 'feeling weak'.",
                "Objective - Vitals": "T 37.2°C, HR 88 AF, BP 108/64 (on low-dose norepinephrine 0.06 mcg/kg/min), RR 18, SpO2 95% on 2L NC. Weight 84 kg (admission 79 kg - +5 kg fluid balance).",
                "Renal": "Urine output last 24h: 320 mL (0.16 mL/kg/hr - Stage 3 by UO criteria). Creatinine trend: admission 1.4 → Day 1 2.1 → Day 2 3.4 → Today 4.2 mg/dL (3.0x baseline). K+ 5.8 mEq/L - concerning. BUN 78 mg/dL.",
                "Fluid Status": "+5.2 kg from dry weight. JVD present. Mild bilateral crackles bases. CXR: bilateral interstitial edema. Echo yesterday: EF 32%, no new wall motion abnormality, TR velocity elevated (estimated RVSP 42 mmHg).",
                "Assessment & Plan": """AKI Stage 3 - oliguric, etiology cardiorenal syndrome Type 1.
1. CRRT: Initiating continuous renal replacement therapy (CVVHDF) today - indications: oliguria, K+ 5.8, fluid overload, uremia (BUN 78). Nephrology consulted and in agreement. Goal: net negative 500 mL/day. Regional citrate anticoagulation.
2. Fluid: Restrict to 1.5 L/day including medications. Daily weights. Strict I&O.
3. Hyperkalemia: Repeat K+ in 2h. Kayexalate given. Avoid potassium-containing solutions.
4. Cardiac: Continue carvedilol home dose. Atorvastatin continued. Aspirin 81 mg.
5. Medications: Renal dose adjustment all agents. Discontinue metformin. Hold ACEi until renal recovery.
6. Goals of care: Discussed with family - prognosis uncertain. Advance directives completed (full code).""",
            },
        },
    ]

    for note in nursing_templates:
        pt = note["patient"]
        doc = Document()

        # Document title
        title = doc.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title.add_run(f"ICU CLINICAL NOTE - {note['note_type'].upper()}")
        run.bold = True
        run.font.size = Pt(14)

        # Header info
        doc.add_paragraph()
        add_field(doc, "Patient Name", pt["name"])
        add_field(doc, "MRN", pt["mrn"])
        add_field(doc, "Patient ID", pt["id"])
        add_field(doc, "Age / Sex", f"{pt['age']} years / {pt['sex']}")
        add_field(doc, "Primary Diagnosis", pt["diagnosis"])
        add_field(doc, "Comorbidities", ", ".join(pt["comorbidities"]))
        add_field(doc, "ICU Admission Date", pt["admission"])
        add_field(doc, "ICU Day", str(pt["icu_day"]))
        add_field(doc, "Note Date/Time", datetime.now().strftime("%Y-%m-%d %H:%M"))
        add_field(doc, "Shift", note["shift"])
        add_field(doc, "Author", note["nurse"])
        add_field(doc, "Note Type", note["note_type"])

        doc.add_paragraph()

        for section, text in note["content"].items():
            add_heading(doc, section, level=2)
            p = doc.add_paragraph(text)
            p.style.font.size = Pt(10)
            p.paragraph_format.space_after = Pt(6)

        doc.add_paragraph()
        sig = doc.add_paragraph()
        sig.add_run("Electronically signed by: ").bold = True
        sig.add_run(note["nurse"])
        sig.add_run(f"  |  {datetime.now().strftime('%Y-%m-%d %H:%M')} EST")

        fname = f"{pt['id']}_icu_{note['note_type'].lower().replace(' ', '_')}.docx"
        out_path = DOC_DIR / fname
        try:
          doc.save(str(out_path))
          print(f"  [DOC] {out_path.name}")
        except PermissionError:
          # Common on Windows when the target .docx is open in Word.
          fallback_name = (
            f"{pt['id']}_icu_{note['note_type'].lower().replace(' ', '_')}"
            f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
          )
          fallback_path = DOC_DIR / fallback_name
          try:
            doc.save(str(fallback_path))
            print(
              "  [DOC][LOCKED] "
              f"{out_path.name} in use; saved as {fallback_path.name}"
            )
          except Exception as fallback_err:
            print(
              "  [DOC][SKIP] "
              f"Could not write {out_path.name}: {fallback_err}"
            )


# ===========================================================================
# 3.  XLSX GENERATOR - Time-series Vitals & Lab Trends
# ===========================================================================

def generate_xlsx():
    """Creates Excel workbooks with ICU time-series vitals and lab trend data."""
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    def style_header(cell, color="1F4E79"):
        cell.font = Font(bold=True, color="FFFFFF", size=10)
        cell.fill = PatternFill("solid", fgColor=color)
        cell.alignment = Alignment(horizontal="center", vertical="center")

    def style_row(cell, even=True):
        cell.alignment = Alignment(horizontal="center")
        if not even:
            cell.fill = PatternFill("solid", fgColor="EBF3FB")

    for pt in PATIENTS:
        wb = openpyxl.Workbook()

        # ---- Sheet 1: Time-series Vitals ----
        ws_vitals = wb.active
        ws_vitals.title = "Vitals_TimeSeries"

        vitals_headers = [
            "Timestamp", "ICU_Hour", "HR_bpm", "SBP_mmHg", "DBP_mmHg",
            "MAP_mmHg", "SpO2_%", "RR_bpm", "Temp_C", "GCS",
            "RASS_Score", "Pain_NRS", "Vasopressor_mcg_kg_min"
        ]
        ws_vitals.append(vitals_headers)
        for col_idx, h in enumerate(vitals_headers, 1):
            style_header(ws_vitals.cell(1, col_idx))

        # Generate 72h of hourly vitals with clinically realistic trends
        base_dt = datetime.strptime(pt["admission"], "%Y-%m-%d")
        # Patient-specific baseline parameters
        base_params = {
            "P001": {"hr": 112, "sbp": 88, "spo2": 95, "rr": 24, "vaso": 0.18, "temp": 38.6},
            "P002": {"hr": 92, "sbp": 118, "spo2": 91, "rr": 28, "vaso": 0.0, "temp": 38.2},
            "P003": {"hr": 88, "sbp": 108, "spo2": 95, "rr": 18, "vaso": 0.06, "temp": 37.4},
            "P004": {"hr": 108, "sbp": 82, "spo2": 96, "rr": 22, "vaso": 0.22, "temp": 37.1},
            "P005": {"hr": 98, "sbp": 106, "spo2": 88, "rr": 26, "vaso": 0.0, "temp": 38.9},
        }
        bp = base_params[pt["id"]]

        for hour in range(73):
            # Gradual trend: slight improvement after hour 24 (treatment response)
            trend = 1.0 if hour < 24 else max(0.7, 1.0 - (hour - 24) * 0.006)
            noise = lambda s: random.gauss(0, s)

            ts = base_dt + timedelta(hours=hour)
            hr = int(max(55, min(160, bp["hr"] * trend + noise(6))))
            sbp = int(max(70, min(180, bp["sbp"] / trend + noise(8))))
            dbp = int(max(40, min(110, sbp * 0.62 + noise(5))))
            map_v = round((sbp + 2 * dbp) / 3, 1)
            spo2 = min(100, max(80, bp["spo2"] + (1 - trend) * -3 + noise(1.5)))
            rr = int(max(10, min(40, bp["rr"] * trend + noise(2))))
            temp = round(bp["temp"] - (hour / 72) * 1.2 + noise(0.2), 1)
            gcs = 15 if pt["id"] not in ("P002",) else 3
            rass = 0 if pt["id"] not in ("P002",) else -3
            vaso = round(max(0, bp["vaso"] * trend + noise(0.01)), 3)

            row = [
                ts.strftime("%Y-%m-%d %H:%M"), hour, hr, sbp, dbp,
                map_v, round(spo2, 1), rr, temp, gcs, rass, 2, vaso
            ]
            ws_vitals.append(row)
            for col_idx, val in enumerate(row, 1):
                style_row(ws_vitals.cell(ws_vitals.max_row, col_idx), even=(hour % 2 == 0))

        # Auto-width
        for col in ws_vitals.columns:
            ws_vitals.column_dimensions[get_column_letter(col[0].column)].width = 16

        # ---- Sheet 2: Lab Trends ----
        ws_labs = wb.create_sheet("Lab_Trends")
        lab_headers = [
            "Date", "ICU_Day", "WBC_K/uL", "Hgb_g/dL", "Platelets_K/uL",
            "Creatinine_mg/dL", "BUN_mg/dL", "Sodium_mEq/L", "Potassium_mEq/L",
            "Lactate_mmol/L", "Troponin_ng/mL", "Procalcitonin_ng/mL",
            "CRP_mg/L", "ALT_U/L", "Total_Bili_mg/dL", "pH", "PaCO2_mmHg",
            "PaO2_mmHg", "HCO3_mEq/L", "SOFA_Score"
        ]
        ws_labs.append(lab_headers)
        for col_idx, h in enumerate(lab_headers, 1):
            style_header(ws_labs.cell(1, col_idx), color="375623")

        lab_params = {
            "P001": {"wbc": 18.4, "cr": 1.8, "lac": 3.6, "pct": 28.4, "sofa": 9},
            "P002": {"wbc": 14.2, "cr": 0.9, "lac": 1.4, "pct": 8.2, "sofa": 11},
            "P003": {"wbc": 10.8, "cr": 4.2, "lac": 1.2, "pct": 3.1, "sofa": 8},
            "P004": {"wbc": 12.1, "cr": 1.1, "lac": 2.8, "pct": 2.4, "sofa": 10},
            "P005": {"wbc": 16.8, "cr": 1.3, "lac": 1.8, "pct": 18.6, "sofa": 7},
        }
        lp = lab_params[pt["id"]]

        for day in range(1, 9):  # 8 days of labs
            date = base_dt + timedelta(days=day - 1)
            impr = max(0.6, 1.0 - (day - 1) * 0.05)  # gradual improvement
            row = [
                date.strftime("%Y-%m-%d"), day,
                round(lp["wbc"] * impr + random.gauss(0, 0.8), 1),  # WBC
                round(random.uniform(8.2, 11.4), 1),                  # Hgb
                int(random.uniform(120, 310)),                         # Plt
                round(lp["cr"] * (1 + (1 - impr) * 0.5) + random.gauss(0, 0.15), 2),  # Cr trend
                int(lp["cr"] * 18 * (1 + (1 - impr) * 0.4)),         # BUN
                int(random.uniform(134, 144)),                         # Na
                round(random.uniform(3.4, 5.2), 1),                   # K
                round(lp["lac"] * impr + random.gauss(0, 0.2), 2),    # Lactate - trending down
                round(random.uniform(0.02, 0.06) if pt["id"] != "P004" else random.uniform(8.2, 24.6), 3),  # Troponin
                round(lp["pct"] * impr + random.gauss(0, 1.2), 2),    # PCT
                round(random.uniform(60, 200) * impr, 1),              # CRP
                int(random.uniform(22, 68)),                           # ALT
                round(random.uniform(0.6, 2.4), 1),                   # Bili
                round(7.28 + day * 0.008 + random.gauss(0, 0.02), 2), # pH improving
                int(random.uniform(38, 56)),                           # PaCO2
                int(random.uniform(68, 110)),                          # PaO2
                int(random.uniform(20, 28)),                           # HCO3
                max(2, int(lp["sofa"] * impr)),                        # SOFA declining
            ]
            ws_labs.append(row)
            for col_idx, val in enumerate(row, 1):
                style_row(ws_labs.cell(ws_labs.max_row, col_idx), even=(day % 2 == 0))

        for col in ws_labs.columns:
            ws_labs.column_dimensions[get_column_letter(col[0].column)].width = 18

        # ---- Sheet 3: Medication Timeline ----
        ws_meds = wb.create_sheet("Medication_Timeline")
        med_headers = ["Medication", "Category", "Dose", "Route", "Frequency",
                       "Start_Date", "End_Date", "Indication", "Notes"]
        ws_meds.append(med_headers)
        for col_idx, h in enumerate(med_headers, 1):
            style_header(ws_meds.cell(1, col_idx), color="6B2C91")

        med_data = {
            "P001": [
                ["Norepinephrine", "Vasopressor", "0.05-0.3 mcg/kg/min", "IV infusion", "Continuous", pt["admission"], "", "Septic shock - MAP target >= 65", "Titrate per MAP q15min"],
                ["Piperacillin-Tazobactam", "Antibiotic", "3.375g", "IV", "q6h", pt["admission"], "", "Empiric gram-neg/anaerobe coverage", "Adjust per culture results"],
                ["Vancomycin", "Antibiotic", "25 mg/kg loading, then AUC/MIC guided", "IV", "q8-12h", pt["admission"], "", "MRSA coverage", "AUC target 400-600"],
                ["Insulin Regular", "Glycemic control", "Titrated per protocol", "IV infusion", "Continuous", pt["admission"], "", "Glucose 140-180 mg/dL", "Check glucose q1-2h"],
                ["Pantoprazole", "GI prophylaxis", "40 mg", "IV", "q24h", pt["admission"], "", "Stress ulcer prophylaxis", ""],
                ["Heparin", "DVT prophylaxis", "5000 units", "SQ", "q8h", pt["admission"], "", "VTE prevention", "Hold if platelets < 50K"],
            ],
            "P002": [
                ["Propofol", "Sedation", "5-50 mcg/kg/min", "IV infusion", "Continuous", pt["admission"], "", "Sedation for mechanical ventilation", "RASS target -2 to -3"],
                ["Fentanyl", "Analgesia", "25-100 mcg/hr", "IV infusion", "Continuous", pt["admission"], "", "Analgesia - ventilated patient", "CPOT score guided"],
                ["Cisatracurium", "NMB", "0.1-0.2 mg/kg/hr", "IV infusion", "Continuous", pt["admission"], "", "Severe ARDS - improve ventilator synchrony", "TOF monitoring q4h target 0-1/4"],
                ["Methylprednisolone", "Corticosteroid", "1 mg/kg/day", "IV", "Divided q6h", pt["admission"], "", "ARDS lung inflammation", "Taper protocol day 5+"],
                ["Enoxaparin", "DVT prophylaxis", "40 mg", "SQ", "q24h", pt["admission"], "", "VTE prevention", "Renal dose - CrCl checked"],
            ],
        }

        rows = med_data.get(pt["id"], [
            ["Norepinephrine", "Vasopressor", "0.06 mcg/kg/min", "IV infusion", "Continuous", pt["admission"], "", "Hemodynamic support", ""],
            ["Broad-spectrum antibiotics", "Antibiotic", "Per ID recommendation", "IV", "Per protocol", pt["admission"], "", "Infection treatment", "De-escalate per cultures"],
            ["Heparin", "DVT prophylaxis", "5000 units", "SQ", "q8h", pt["admission"], "", "VTE prevention", ""],
        ])

        for row in rows:
            ws_meds.append(row)
            for col_idx in range(1, len(row) + 1):
                style_row(ws_meds.cell(ws_meds.max_row, col_idx))

        for col in ws_meds.columns:
            ws_meds.column_dimensions[get_column_letter(col[0].column)].width = 22

        out_path = OTHER_DIR / f"{pt['id']}_icu_data.xlsx"
        wb.save(str(out_path))
        print(f"  [XLSX] {out_path.name}")


# ===========================================================================
# 4.  TXT GENERATOR - Admission Notes, Consult Notes, Radiology Reports
# ===========================================================================

def generate_txt():
    """Creates admission notes, consult notes, and radiology reports as .txt files."""

    notes = [
        # P001 Admission Note
        {
            "patient": PATIENTS[0],
            "type": "admission_note",
            "content": f"""
EMERGENCY DEPARTMENT PHYSICIAN NOTE - ICU ADMISSION
====================================================
Patient: {PATIENTS[0]['name']}  |  MRN: {PATIENTS[0]['mrn']}  |  DOB: 1956-09-14
Date/Time: {PATIENTS[0]['admission']} 02:34 EST
Attending: Dr. Michael Torres, MD - Emergency Medicine
Admitting Service: Medical ICU (MICU)

CHIEF COMPLAINT:
Altered mental status, fever, hypotension x 4 hours

HISTORY OF PRESENT ILLNESS:
Mr. Harrington is a 67-year-old male with a history of type 2 diabetes mellitus,
CKD stage 3 (baseline Cr 1.1), and hypertension who presents via EMS from home after
his wife found him confused and febrile.

Per wife, patient was in his usual state of health 24 hours ago. He reported right lower
quadrant abdominal pain for 3 days prior to presentation, initially attributed to constipation.
This morning he became acutely confused, diaphoretic, and was found to have a rectal
temperature of 39.6°C at home.

EMS report: HR 128, BP 72/44, SpO2 94% on room air. Received 1L NS bolus en route.

On arrival to ED (01:52): HR 136, BP 68/42, MAP 51 mmHg, RR 28, SpO2 93%, T 39.2°C.
Alert but disoriented (GCS 13 - E4V3M6). Mottled extremities. Capillary refill 4 seconds.

Immediately started on 2L LR bolus. Blood cultures x2 obtained. Lactate pending.
Empiric antibiotics started: pip-tazo + vancomycin.
Norepinephrine started at 0.08 mcg/kg/min - MAP improved to 63.

CT abdomen/pelvis (read below): perforated appendix with periappendiceal abscess.
General surgery consulted - patient too unstable for OR. IR consulted for drainage.

PHYSICAL EXAMINATION:
Vitals: T 38.8°C, HR 118, BP 84/52, MAP 63 (on norepi), RR 24, SpO2 95% 4L NC
General: Ill-appearing, diaphoretic, moaning
HEENT: Dry mucous membranes, anicteric
Neck: No JVD. No meningismus.
CV: Tachycardic, regular rhythm, no murmurs
Pulm: Tachypneic, decreased breath sounds bilateral bases. No wheeze.
Abdomen: Distended, diffusely tender, worst RLQ. Voluntary guarding. No peritoneal signs.
Extremities: Cool, mottled to knees. 2+ pitting edema bilateral.
Neuro: Disoriented to time and event. Follows simple commands.

LABORATORY DATA (ED):
  CBC: WBC 22.4 K/uL (82% neutrophils, 8% bands), Hgb 11.2, Plt 142
  BMP: Na 136, K 3.6, Cl 102, CO2 18, BUN 28, Cr 1.6, Glucose 248
  LFTs: ALT 42, AST 38, Bili 1.2, Alk Phos 88
  Coags: PT 15.2, INR 1.4, aPTT 38
  Lactate: 4.2 mmol/L (HIGH - tissue hypoperfusion)
  Procalcitonin: 42.8 ng/mL (HIGH - severe bacterial infection)
  Blood cultures x2: PENDING

ASSESSMENT & PLAN:
1. SEPTIC SHOCK (SOFA score 8) - source: perforated appendix with periappendiceal abscess
   - Criteria met: vasopressor-dependent, MAP target >= 65, lactate > 2 mmol/L
   - Continue norepinephrine, titrate to MAP >= 65 mmHg
   - Complete Hour-1 bundle (antibiotics given, cultures obtained, fluids ongoing)
   - Lactate remeasure in 2 hours - target 10% clearance
   - ICU admission for hemodynamic monitoring

2. INTRA-ABDOMINAL INFECTION (source control)
   - IR drainage of periappendiceal abscess planned for morning
   - General surgery following - OR if drainage fails or clinical deterioration
   - Antibiotics: piperacillin-tazobactam + vancomycin (will de-escalate per cultures)

3. AKI (acute on CKD) - Cr 1.6 on baseline 1.1
   - Prerenal component likely - resuscitate, avoid nephrotoxins
   - Monitor urine output - goal 0.5 mL/kg/hr

4. T2DM - hyperglycemia (glucose 248)
   - Insulin protocol - target 140-180

5. DISPOSITION: MICU - critical care team accepting

Electronically signed: Dr. Michael Torres, MD - {PATIENTS[0]['admission']} 03:12 EST
""",
        },
        # P001 Radiology Report
        {
            "patient": PATIENTS[0],
            "type": "radiology_report",
            "content": f"""
RADIOLOGY REPORT - PORTABLE CHEST X-RAY
=========================================
Patient: {PATIENTS[0]['name']}  |  MRN: {PATIENTS[0]['mrn']}
Exam Date: {PATIENTS[0]['admission']} ICU Day 2
Modality: CXR Portable AP
Indication: ICU monitoring, septic shock
Ordering Provider: Dr. Sarah Okonkwo, MD

COMPARISON: None available

FINDINGS:
  Endotracheal tube: Not present (patient on nasal cannula)
  Right internal jugular central venous catheter: Tip projects over the
    superior vena cava/right atrial junction - satisfactory position.
  Nasogastric tube: Tip below diaphragm, in expected gastric position - appropriate.
  
  Lungs: Bibasilar opacities, right greater than left, consistent with
    dependent atelectasis versus aspiration/early pneumonia. No focal
    lobar consolidation. No pneumothorax. Lung volumes mildly decreased.
    
  Pleural spaces: Small bilateral pleural effusions.
  
  Cardiac silhouette: Upper limits of normal in size. No acute cardiomegaly.
  
  Mediastinum: Not widened. Aortic knob visible.
  
  Bones: No acute osseous abnormality.

IMPRESSION:
  1. Bibasilar opacities - aspiration vs early pneumonia cannot be excluded.
     Clinical correlation recommended. Repeat imaging in 24h.
  2. Small bilateral pleural effusions - likely reactive in context of sepsis.
  3. CVC and NG tube in satisfactory positions.
  4. No pneumothorax.

Radiologist: Dr. Amanda Chen, MD - Diagnostic Radiology
Signed: {PATIENTS[0]['admission']} 08:45 EST
STAT read completed.
""",
        },
        # P002 Radiology - ARDS
        {
            "patient": PATIENTS[1],
            "type": "radiology_report",
            "content": f"""
RADIOLOGY REPORT - PORTABLE CHEST X-RAY
=========================================
Patient: {PATIENTS[1]['name']}  |  MRN: {PATIENTS[1]['mrn']}
Exam Date: {PATIENTS[1]['admission']} ICU Day 3
Modality: CXR Portable AP - PRONE POSITION
Indication: ARDS monitoring, mechanical ventilation
Ordering Provider: ICU Team

FINDINGS:
  Patient imaged in prone position.
  
  Endotracheal tube: Tip approximately 4 cm above carina - satisfactory position
    in prone. Recommend verification at supination.
  Right femoral venous catheter: Tip projects over IVC - acceptable.
  Orogastric tube: Tip not visualized below diaphragm - recommend advance 5 cm.
  
  Lungs: BILATERAL DIFFUSE GROUND-GLASS OPACITIES throughout both lung fields.
    No sparing of any lung zone. Opacities dense at apices (posterior in prone).
    Air bronchograms visible bilateral lower zones.
    No pneumothorax. No new focal consolidation to suggest superimposed pneumonia.
    
  Pleural spaces: Bilateral effusions - small, layering posteriorly in prone.
  
  Cardiac: Heart size difficult to assess in prone. No obvious cardiomegaly.

IMPRESSION:
  1. BILATERAL DIFFUSE ALVEOLAR OPACITIES - consistent with known severe ARDS.
     No significant change from prior (Day 1) - stabilization noted.
  2. ETT in appropriate position. OGT requires repositioning.
  3. No pneumothorax.
  
  P/F RATIO at time of image: 106 (PaO2 74 / FiO2 0.70) - SEVERE ARDS.

Radiologist: Dr. James Park, MD - Chest Radiology
Signed: {PATIENTS[1]['admission']} 06:22 EST
""",
        },
        # P005 Consult Note
        {
            "patient": PATIENTS[4],
            "type": "consult_note",
            "content": f"""
INFECTIOUS DISEASE CONSULT NOTE
=================================
Patient: {PATIENTS[4]['name']}  |  MRN: {PATIENTS[4]['mrn']}
Date: {PATIENTS[4]['admission']} ICU Day 2
Consulting Service: Infectious Disease
Consultant: Dr. Priya Nair, MD, FIDSA

REASON FOR CONSULTATION:
Management of severe community-acquired pneumonia with respiratory failure
and guidance on antibiotic selection.

HISTORY:
Mr. Al-Rashid is a 49-year-old male with COPD GOLD III and active tobacco use
who presented with 5 days of productive cough (rust-colored sputum), fever to 39.8°C,
and progressive dyspnea. Now intubated for respiratory failure.

CXR: Right lower lobe consolidation with air bronchograms.
CT chest: Dense RLL consolidation, no cavitation, no empyema.

MICROBIOLOGY:
  Blood cultures x2: No growth (72 hours - likely final negative)
  Respiratory culture (BAL): Gram stain - 4+ PMNs, 3+ gram-positive diplococci
    Culture: PENDING (report expected in 24h)
  Sputum culture (pre-intubation): PENDING
  Urine antigens: Streptococcus pneumoniae POSITIVE, Legionella NEGATIVE
  Procalcitonin: 18.6 ng/mL (HIGH - bacterial etiology strongly supported)
  Influenza A/B PCR: NEGATIVE

ASSESSMENT:
Severe community-acquired pneumonia (CAP), most likely Streptococcus pneumoniae
based on urine antigen positivity and gram stain morphology. No atypical coverage
needed given negative Legionella antigen and no clinical features of atypicals.

RECOMMENDATIONS:
1. ANTIBIOTIC DE-ESCALATION: Discontinue azithromycin.
   Narrow to Ceftriaxone 2g IV q24h - pending final sensitivities.
   If penicillin-resistant Strep pneumo on culture: switch to levofloxacin or
   high-dose amoxicillin per MIC.
   
2. DURATION: 5-7 days total (including pre-ICU oral therapy) - per IDSA/ATS CAP guidelines.
   Procalcitonin-guided discontinuation acceptable.

3. CORTICOSTEROIDS: Dexamethasone 6 mg IV q24h x 5 days for severe CAP
   (CAPE COD trial, NEJM 2023 - reduced 28-day mortality 6.2% absolute reduction).
   
4. FOLLOW-UP: Repeat BAL culture in 48h. Outpatient follow-up recommended
   post-discharge for repeat CXR at 6-8 weeks to confirm resolution.

Thank you for this interesting consult.
Dr. Priya Nair, MD, FIDSA
Signed: {PATIENTS[4]['admission']} 14:30 EST
""",
        },
    ]

    for note in notes:
        pt = note["patient"]
        fname = f"{pt['id']}_{note['type']}.txt"
        out_path = TXT_DIR / fname
        out_path.write_text(note["content"].strip())
        print(f"  [TXT] {out_path.name}")


# ===========================================================================
# 5.  PNG GENERATOR - Synthetic Chest X-ray Images
# ===========================================================================

def generate_png():
    """
    Creates synthetic chest X-ray PNG images with DICOM-style overlays.
    Uses PIL to render a realistic grayscale lung field with clinical annotations.
    These are passed through GPT-4o-mini vision for text extraction at query time.
    """
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    import math

    def draw_xray(patient, finding, severity="moderate"):
        """
        Renders a simplified grayscale chest X-ray schematic with:
        - Lung field simulation (gradient ellipses)
        - Pathology representation (opacity overlays)
        - DICOM-style header text
        """
        W, H = 800, 680
        img = Image.new("L", (W, H), color=20)  # dark background
        draw = ImageDraw.Draw(img)

        # Ribcage / chest wall outline
        draw.ellipse([60, 80, 740, 620], outline=140, width=3)

        # Spine (central white stripe)
        for y in range(100, 600, 8):
            draw.rectangle([390, y, 410, y + 5], fill=160 + random.randint(-10, 10))

        # LEFT LUNG FIELD
        left_lung_brightness = 180 if severity != "severe" else 140
        for layer in range(8):
            margin = layer * 8
            alpha = left_lung_brightness - layer * 6
            draw.ellipse([90 + margin, 110 + margin // 2, 370 - margin, 580 - margin],
                         fill=max(30, alpha))

        # RIGHT LUNG FIELD
        right_brightness = 170 if finding != "bilateral_opacities" else 110
        for layer in range(8):
            margin = layer * 8
            alpha = right_brightness - layer * 6
            draw.ellipse([430 + margin, 110 + margin // 2, 710 - margin, 580 - margin],
                         fill=max(30, alpha))

        # Diaphragm arcs
        draw.arc([80, 480, 380, 640], start=0, end=180, fill=150, width=3)
        draw.arc([420, 480, 720, 640], start=0, end=180, fill=145, width=3)

        # Heart silhouette
        draw.ellipse([310, 280, 480, 520], fill=80, outline=100, width=2)

        # PATHOLOGY OVERLAYS
        if finding == "bilateral_opacities":
            # Simulate ground glass - semi-transparent haze over both fields
            for _ in range(300):
                x = random.randint(95, 365) if random.random() < 0.5 else random.randint(435, 705)
                y = random.randint(150, 560)
                r = random.randint(8, 25)
                brightness = random.randint(60, 130)
                draw.ellipse([x - r, y - r, x + r, y + r], fill=brightness)

        elif finding == "rll_consolidation":
            # Dense right lower lobe consolidation
            for _ in range(200):
                x = random.randint(450, 700)
                y = random.randint(380, 570)
                r = random.randint(5, 18)
                draw.ellipse([x - r, y - r, x + r, y + r], fill=random.randint(80, 145))
            # Air bronchograms
            for i in range(5):
                x_start = 520 + i * 20
                draw.line([(x_start, 410), (x_start + 10, 550)], fill=160, width=2)

        elif finding == "bibasilar_atelectasis":
            # Bibasilar haziness
            draw.rectangle([90, 480, 370, 580], fill=100)
            draw.rectangle([430, 480, 710, 580], fill=95)

        # Gaussian blur for realism
        img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
        draw = ImageDraw.Draw(img)

        # DICOM-style overlay text
        overlay_lines = [
            f"PT: {patient['name'].upper()}",
            f"MRN: {patient['mrn']}",
            f"DOB: {1957 - patient['age']}-03-22",
            f"DATE: {patient['admission']}",
            f"STUDY: CHEST PA/AP",
            f"INSTITUTION: UNIVERSITY HOSPITAL ICU",
            f"ACCESSION: ACC-{random.randint(100000, 999999)}",
            "",
            f"CLINICAL: {patient['diagnosis'][:40]}",
            "",
            f"FINDING: {finding.replace('_', ' ').upper()}",
            f"SEVERITY: {severity.upper()}",
        ]

        y_pos = 10
        for line in overlay_lines:
            draw.text((10, y_pos), line, fill=220)
            y_pos += 18

        # Technical markers
        draw.text((W - 30, H // 2 - 10), "R", fill=255)
        draw.text((30, H // 2 - 10), "L", fill=255)
        draw.text((10, H - 30), "AP PORTABLE", fill=180)

        return img

    xray_configs = [
        (PATIENTS[0], "bibasilar_atelectasis", "mild",
         "P001_cxr_icu_day2_bibasilar_atelectasis.png"),
        (PATIENTS[1], "bilateral_opacities", "severe",
         "P002_cxr_icu_day3_bilateral_opacities_ards.png"),
        (PATIENTS[4], "rll_consolidation", "moderate",
         "P005_cxr_icu_day1_rll_pneumonia.png"),
    ]

    for pt, finding, severity, fname in xray_configs:
        img = draw_xray(pt, finding, severity)
        out_path = OTHER_DIR / fname
        img.save(str(out_path), "PNG")
        print(f"  [PNG] {out_path.name}")


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("ICU CDS-Agent - Synthetic Data Generator")
    print("=" * 60)

    print("\n[1/5] Generating Clinical Guideline PDFs...")
    generate_pdfs()

    print("\n[2/5] Generating ICU Clinical Notes (DOCX)...")
    generate_docx()

    print("\n[3/5] Generating Patient Data Workbooks (XLSX)...")
    generate_xlsx()

    print("\n[4/5] Generating Admission & Consult Notes (TXT)...")
    generate_txt()

    print("\n[5/5] Generating Synthetic Chest X-ray Images (PNG)...")
    generate_png()

    print("\n" + "=" * 60)
    print("Data generation complete.")
    print(f"  PDF  → {PDF_DIR}")
    print(f"  DOCX → {DOC_DIR}")
    print(f"  XLSX → {OTHER_DIR}")
    print(f"  TXT  → {TXT_DIR}")
    print(f"  PNG  → {OTHER_DIR}")
    print("=" * 60)
