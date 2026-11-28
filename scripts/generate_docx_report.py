"""
Generate a professional, publication-quality Microsoft Word (.docx) report
for the Major Project: Imbalance-Aware Explainable AI Financial Fraud Detection.
Following KITS Warangal academic project format.
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn

def set_cell_background(cell, fill_hex):
    """Set background color of a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set cell padding in twips (1/20 pt)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tc_pr.append(tc_mar)

def add_heading_styled(doc, text, level):
    """Add a professional heading with consistent styling."""
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.bold = True
    
    if level == 1:
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(8)
        run.font.size = Pt(16)
        run.font.color.rgb = RGBColor(16, 44, 87) # Deep Navy
    elif level == 2:
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        run.font.size = Pt(13.5)
        run.font.color.rgb = RGBColor(24, 76, 120)
    elif level == 3:
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        run.font.size = Pt(12)
        run.font.color.rgb = RGBColor(33, 37, 41)
    return p

def add_body_p(doc, text="", bold_prefix=None, space_after=6, line_spacing=1.15):
    """Add a formatted body paragraph."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Times New Roman"
        r_pre.font.size = Pt(12)
        r_pre.bold = True
        
    if text:
        r_text = p.add_run(text)
        r_text.font.name = "Times New Roman"
        r_text.font.size = Pt(12)
    return p

def add_flowchart_box(doc, lines, caption=""):
    """Render a clean, Word-native process flowchart box."""
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    cell.width = Inches(6.2)
    set_cell_background(cell, "F8FAFC")
    set_cell_margins(cell, top=140, bottom=140, left=180, right=180)
    
    # Border
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="single" w:sz="8" w:space="0" w:color="3B82F6"/><w:bottom w:val="single" w:sz="8" w:space="0" w:color="3B82F6"/><w:left w:val="single" w:sz="16" w:space="0" w:color="1D4ED8"/><w:right w:val="single" w:sz="8" w:space="0" w:color="3B82F6"/></w:tcBorders>')
    tc_pr.append(borders)
    
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    for i, line in enumerate(lines):
        if i > 0:
            p = cell.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
        run = p.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(9.5)
        if "====" in line or "----" in line or "+" in line:
            run.font.color.rgb = RGBColor(100, 116, 139)
        elif "?" in line or "{" in line:
            run.bold = True
            run.font.color.rgb = RGBColor(180, 83, 9)
        elif "Score = 0" in line or "Cleared" in line:
            run.font.color.rgb = RGBColor(22, 101, 52)
        elif "Flagged Fraud" in line or "TRANSFER" in line or "CASH_OUT" in line:
            run.bold = True
            run.font.color.rgb = RGBColor(185, 28, 28)
        else:
            run.font.color.rgb = RGBColor(30, 41, 59)
            
    if caption:
        cap_p = doc.add_paragraph()
        cap_p.paragraph_format.space_before = Pt(4)
        cap_p.paragraph_format.space_after = Pt(12)
        cap_p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = cap_p.add_run(caption)
        cap_run.font.name = "Times New Roman"
        cap_run.font.size = Pt(10.5)
        cap_run.italic = True
        cap_run.bold = True

def format_word_table(table, header_bg="1E3A8A", alt_bg="F1F5F9"):
    """Style tables with professional padding, shading, and borders."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_idx, row in enumerate(table.rows):
        # Prevent row split across pages
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        
        is_header = (r_idx == 0)
        if is_header:
            tr_pr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
            
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=100, bottom=100, left=120, right=120)
            
            if is_header:
                set_cell_background(cell, header_bg)
            elif r_idx % 2 == 1:
                set_cell_background(cell, "FFFFFF")
            else:
                set_cell_background(cell, alt_bg)
                
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.line_spacing = 1.05
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    if is_header:
                        run.font.size = Pt(10)
                        run.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
                    else:
                        run.font.size = Pt(9.5)

def build_project_document(output_path):
    doc = Document()
    
    # Standard 1-inch margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        
    print("Generating Cover Page...")
    # ========================== COVER PAGE ==========================
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(36)
    p_title.paragraph_format.space_after = Pt(18)
    p_title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run("IMBALANCE-AWARE EXPLAINABLE AI FRAUD DETECTION IN FINANCIAL TRANSACTIONS USING TREE-BASED ENSEMBLE LEARNING AND SHAP")
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(17)
    r_title.bold = True
    r_title.font.color.rgb = RGBColor(15, 23, 42)
    
    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(12)
    p_sub.paragraph_format.space_after = Pt(6)
    p_sub.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run("A Major Project Report Submitted in partial fulfillment of the requirements for the award of the degree of")
    r_sub.font.name = "Times New Roman"
    r_sub.font.size = Pt(12)
    r_sub.italic = True
    
    p_deg = doc.add_paragraph()
    p_deg.paragraph_format.space_before = Pt(6)
    p_deg.paragraph_format.space_after = Pt(18)
    p_deg.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_deg = p_deg.add_run("BACHELOR OF TECHNOLOGY\nin\nCOMPUTER SCIENCE AND ENGINEERING (AI & ML)")
    r_deg.font.name = "Times New Roman"
    r_deg.font.size = Pt(14)
    r_deg.bold = True
    
    p_by = doc.add_paragraph()
    p_by.paragraph_format.space_before = Pt(12)
    p_by.paragraph_format.space_after = Pt(4)
    p_by.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_by = p_by.add_run("By\nKANDALA AKHILA [B22AI045]\nKOLA SINDHU [B22AI040]\nBYRU VISHWAJITHA [B22AI054]\nDANDEM ANIRUDH SAI [B22AI052]")
    r_by.font.name = "Times New Roman"
    r_by.font.size = Pt(12)
    r_by.bold = True
    
    p_guide = doc.add_paragraph()
    p_guide.paragraph_format.space_before = Pt(24)
    p_guide.paragraph_format.space_after = Pt(4)
    p_guide.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_guide = p_guide.add_run("Under the Guidance of\nDr. K. VINAY KUMAR\nAssistant Professor")
    r_guide.font.name = "Times New Roman"
    r_guide.font.size = Pt(12.5)
    r_guide.bold = True
    
    p_inst = doc.add_paragraph()
    p_inst.paragraph_format.space_before = Pt(36)
    p_inst.paragraph_format.space_after = Pt(0)
    p_inst.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_inst = p_inst.add_run("Department of Computer Science and Engineering (AI & ML)\nKAKATIYA INSTITUTE OF TECHNOLOGY AND SCIENCE, WARANGAL\n(An Autonomous Institute under Kakatiya University, Warangal)\n2025–2026")
    r_inst.font.name = "Times New Roman"
    r_inst.font.size = Pt(12)
    r_inst.bold = True
    
    doc.add_page_break()
    
    print("Generating Certificate & Declarations...")
    # ========================== CERTIFICATE ==========================
    p_cert_title = doc.add_paragraph()
    p_cert_title.paragraph_format.space_before = Pt(24)
    p_cert_title.paragraph_format.space_after = Pt(18)
    p_cert_title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cert_title = p_cert_title.add_run("CERTIFICATE")
    r_cert_title.font.name = "Times New Roman"
    r_cert_title.font.size = Pt(16)
    r_cert_title.bold = True
    
    add_body_p(doc, "This is to certify that KANDALA AKHILA [B22AI045], KOLA SINDHU [B22AI040], BYRU VISHWAJITHA [B22AI054], and DANDEM ANIRUDH SAI [B22AI052] of IV B.Tech Computer Science and Engineering (AI & ML) have satisfactorily completed the major project dissertation work entitled \"IMBALANCE-AWARE EXPLAINABLE AI FRAUD DETECTION IN FINANCIAL TRANSACTIONS USING TREE-BASED ENSEMBLE LEARNING AND SHAP\" in partial fulfillment of the requirements for the award of the degree of Bachelor of Technology during the academic year 2025–2026.", line_spacing=1.35)
    
    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(100)
    p_sig.paragraph_format.space_after = Pt(0)
    
    table_sig = doc.add_table(rows=1, cols=2)
    table_sig.alignment = WD_TABLE_ALIGNMENT.CENTER
    c1 = table_sig.cell(0, 0)
    c2 = table_sig.cell(0, 1)
    c1.width = Inches(3.2)
    c2.width = Inches(3.2)
    
    p_sig1 = c1.paragraphs[0]
    p_sig1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r1 = p_sig1.add_run("Project Guide\nDr. K. Vinay Kumar\nAssistant Professor\nDept. of CSE (AI & ML)\nKITS, Warangal")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(11.5)
    r1.bold = True
    
    p_sig2 = c2.paragraphs[0]
    p_sig2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r2 = p_sig2.add_run("Head of the Department\nDr. Jothi Prabha Appadurai\nAssociate Professor & Head\nDept. of CSE (AI & ML)\nKITS, Warangal")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(11.5)
    r2.bold = True
    
    doc.add_page_break()
    
    # ========================== DECLARATION ==========================
    p_dec_title = doc.add_paragraph()
    p_dec_title.paragraph_format.space_before = Pt(24)
    p_dec_title.paragraph_format.space_after = Pt(18)
    p_dec_title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_dec_title = p_dec_title.add_run("DECLARATION")
    r_dec_title.font.name = "Times New Roman"
    r_dec_title.font.size = Pt(16)
    r_dec_title.bold = True
    
    add_body_p(doc, "We declare that the work presented in this major project report entitled \"IMBALANCE-AWARE EXPLAINABLE AI FRAUD DETECTION IN FINANCIAL TRANSACTIONS USING TREE-BASED ENSEMBLE LEARNING AND SHAP\" is original and has been carried out in the Department of Computer Science and Engineering (AI & ML), Kakatiya Institute of Technology and Science, Warangal, Telangana. To the best of our knowledge, this work has not been submitted elsewhere for the award of any other degree or diploma.", line_spacing=1.35)
    
    p_dec_names = doc.add_paragraph()
    p_dec_names.paragraph_format.space_before = Pt(80)
    p_dec_names.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_dnames = p_dec_names.add_run("KANDALA AKHILA [B22AI045]\nKOLA SINDHU [B22AI040]\nBYRU VISHWAJITHA [B22AI054]\nDANDEM ANIRUDH SAI [B22AI052]")
    r_dnames.font.name = "Times New Roman"
    r_dnames.font.size = Pt(11.5)
    r_dnames.bold = True
    
    doc.add_page_break()
    
    # ========================== ACKNOWLEDGEMENT ==========================
    p_ack_title = doc.add_paragraph()
    p_ack_title.paragraph_format.space_before = Pt(24)
    p_ack_title.paragraph_format.space_after = Pt(18)
    p_ack_title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_ack_title = p_ack_title.add_run("ACKNOWLEDGEMENT")
    r_ack_title.font.name = "Times New Roman"
    r_ack_title.font.size = Pt(16)
    r_ack_title.bold = True
    
    add_body_p(doc, "We express our sincere gratitude to our project guide Dr. K. Vinay Kumar, Assistant Professor, for his valuable guidance, scholarly inputs, and consistent encouragement throughout the project work.")
    add_body_p(doc, "We express our sincere and heartfelt thanks to Major Research Group - AI&ML coordinators Dr. B. Hanumanthu, Assistant Professor, and Sri. K. Chandhar, Assistant Professor, for their exemplary guidance and monitoring.")
    add_body_p(doc, "We extend our sincere thanks to Department Major Project Evaluation Committee coordinators, Dr. K. Vinay Kumar, Assistant Professor, and Smt. E. Rajitha, Assistant Professor, for their monitoring and constructive evaluation.")
    add_body_p(doc, "We are grateful to our respected Head of the Department, Dr. Jothi Prabha Appadurai, for permitting us to utilize all computing facilities available in the department.")
    add_body_p(doc, "We express our sincere thanks to Prof. K. Ashoka Reddy, Principal, KITS Warangal, for his constant administrative support and encouragement.")
    add_body_p(doc, "We are indebted to the Management of Kakatiya Institute of Technology and Science, Warangal, for providing the necessary infrastructure and good academic environment to complete this endeavor.")
    add_body_p(doc, "Finally, we thank the faculty and non-teaching staff of the Computer Science and Engineering (AI & ML) Department for their cooperation.")
    
    doc.add_page_break()
    
    # ========================== ABSTRACT ==========================
    p_abs_title = doc.add_paragraph()
    p_abs_title.paragraph_format.space_before = Pt(24)
    p_abs_title.paragraph_format.space_after = Pt(18)
    p_abs_title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_abs_title = p_abs_title.add_run("ABSTRACT")
    r_abs_title.font.name = "Times New Roman"
    r_abs_title.font.size = Pt(16)
    r_abs_title.bold = True
    
    add_body_p(doc, "Financial transaction networks process hundreds of millions of daily operations under extreme class asymmetry, where illicit events constitute less than two in every thousand records (0.129% fraud prevalence). Machine learning algorithms deployed in this domain frequently succumb to the accuracy paradox—registering nominal accuracy exceeding 99.8% by predicting legitimate states indiscriminately, while failing to intercept critical financial crimes. Furthermore, conventional ensembling via uniform soft-voting over heterogeneous model paradigms dilutes top-tier tree estimators, while standard random cross-validation introduces severe temporal data leakage.", line_spacing=1.35)
    add_body_p(doc, "In this major project, an industrial-grade, explainable, and imbalance-resilient fraud detection system is designed, implemented, and rigorously benchmarked on the complete PaySim benchmark (6,362,620 transactions; 8,213 frauds). The proposed framework introduces three foundational architectural innovations:", line_spacing=1.35)
    add_body_p(doc, "1. Deterministic Transaction-Type Gating: Eliminates computational overhead and false alarms by separating zero-risk transaction classes (PAYMENT, CASH_IN, DEBIT) from exploit paths (TRANSFER, CASH_OUT). This bypasses 56.4% of total transaction volume with zero false alarms.")
    add_body_p(doc, "2. Domain Accounting Balance Invariants: Formulates accounting discrepancy features that capture non-conservative balance depletion (error_orig, error_dest, and complete fund draining).")
    add_body_p(doc, "3. Calibrated Asymmetric Tree Ensemble: Combines Random Forest with square-root class weight stabilization and Extreme Gradient Boosting (XGBoost) using weighted logit aggregation.")
    add_body_p(doc, "Evaluated on an out-of-time test partition of 1,248,736 transactions (containing 4,250 real fraud events), the proposed ensemble intercepts 100.0% of fraud (0 false negatives) with only 66 false alarms across 1.24 million legitimate transactions (FPR = 0.005%), securing PR-AUC = 1.0000, MCC = 0.992, and over $6.68 Billion in net financial fraud prevention. To provide regulatory auditability, the pipeline incorporates dual-perspective TreeSHAP explainability and is packaged into an interactive Streamlit application with automated banking balance reconciliation.")

    doc.add_page_break()
    
    print("Generating Chapters 1-6...")
    # ========================== CHAPTER 1 ==========================
    add_heading_styled(doc, "CHAPTER 1: INTRODUCTION", level=1)
    
    add_heading_styled(doc, "1.1 INTRODUCTION", level=2)
    add_body_p(doc, "Electronic payment networks, mobile money platforms, and digital banking infrastructures process trillions of dollars in real-time liquidity daily. However, the convenience and immediacy of digital banking have catalyzed a parallel surge in sophisticated automated financial cybercrimes, including unauthorized wire transfers, account takeover, identity theft, and rapid liquidity drainage.")
    add_body_p(doc, "In commercial financial architectures, automated Fraud Detection Systems (FDS) serve as the primary defensive barrier. An effective FDS must operate in real time, making split-second decisions to authorize, challenge, or block incoming transaction requests. The core computational challenge is severe class imbalance: legitimate transactions outnumber illicit transactions by over 700 to 1 (0.129% fraud prevalence).")
    
    add_heading_styled(doc, "1.2 PROBLEM STATEMENT", level=2)
    add_body_p(doc, "Conventional machine learning approaches trained on transaction streams exhibit four critical failure modes:")
    add_body_p(doc, "• The Accuracy Paradox: Maximizing standard classification accuracy leads to deceptive results. On a 0.13% fraud distribution, a trivial classifier predicting all transactions as legitimate achieves 99.87% accuracy while missing 100% of financial crimes.")
    add_body_p(doc, "• Ensemble Dilution: Soft voting across heterogeneous model families (e.g., Logistic Regression, Artificial Neural Networks, Decision Trees) degrades detection precision because poorly calibrated weak models dilute the sharp decision boundaries of gradient-boosted trees.")
    add_body_p(doc, "• Temporal Data Leakage: Standard random k-fold cross-validation mixes past and future transactions across folds, allowing future transaction patterns to leak into past predictions, generating optimistic evaluation metrics that fail in deployment.")
    add_body_p(doc, "• The Black-Box Dilemma: Financial regulations (GDPR Article 22, Anti-Money Laundering directives) mandate that automated transaction denials provide clear, auditable explanations. Black-box models cannot meet these regulatory standards.")
    
    add_heading_styled(doc, "1.3 OBJECTIVES", level=2)
    add_body_p(doc, "The key objectives of this project are:")
    add_body_p(doc, "1. To construct an end-to-end, leak-free transaction processing pipeline using strict chronological temporal partitioning.")
    add_body_p(doc, "2. To engineer a Deterministic Transaction-Type Gating layer that eliminates computational overhead and false alarms on non-fraud transaction categories.")
    add_body_p(doc, "3. To formulate domain-specific accounting balance conservation invariants that capture the physical mechanics of illicit fund depletion.")
    add_body_p(doc, "4. To develop an imbalance-aware tree-based ensemble combining Random Forest (with square-root class weighting) and XGBoost using weighted logit aggregation.")
    add_body_p(doc, "5. To calibrate operating decision thresholds on out-of-time validation sets to strictly enforce production operational constraints (FPR ≤ 0.01%).")
    add_body_p(doc, "6. To integrate dual-perspective TreeSHAP explainability (global beeswarm rankings and local transaction waterfalls) to meet compliance requirements.")
    add_body_p(doc, "7. To deliver an interactive, production-ready Streamlit web application supporting live transaction risk scoring and automatic banking balance reconciliation.")

    add_heading_styled(doc, "1.4 OUTCOMES", level=2)
    add_body_p(doc, "• 100.0% Fraud Intercept (0 Missed Fraud): Caught all 4,250 out-of-time test frauds on the full PaySim benchmark, outperforming the base research paper by +27.86% recall.")
    add_body_p(doc, "• Ultra-Low False Positive Rate: Achieved an operational FPR of 0.005% (only 66 false alarms across 1.24 million legitimate transactions).")
    add_body_p(doc, "• Elimination of False Alarm Avalanches: When tuned for high recall (≥ 99.5%), our model generated 0 false alarms, completely eliminating the 37,868 false alerts produced by the paper baseline.")
    add_body_p(doc, "• Net Financial Crime Savings: Intercepted $6,682,218,211 in stolen funds, yielding a net operational saving of +$156 Million over published baselines.")
    add_body_p(doc, "• Complete Auditability: Transparent local waterfall explanations for compliance analysts.")

    # ========================== CHAPTER 2 ==========================
    add_heading_styled(doc, "CHAPTER 2: LITERATURE SURVEY", level=1)
    add_body_p(doc, "1. Vijayanand & Smrithy, Explainable AI - Enhanced Ensemble Learning for Financial Fraud Detection in Mobile Money Transactions, Intelligent Decision Technologies (2025)", bold_prefix="Base Paper: ")
    add_body_p(doc, "Proposed an XAI-enhanced ensemble combining Decision Trees, Random Forest, XGBoost, LightGBM, Logistic Regression, and Neural Networks on PaySim. Although reporting 99.904% accuracy, the study used random 80/20 train/test splitting, discarded transaction types and balance tracking features, and used unweighted soft voting. As a result, their model missed 1,184 out of 4,250 test frauds (27.86% failure rate) and generated over 37,000 false alarms when tuned for high recall.")

    add_body_p(doc, "2. Lopez-Rojas, Elmir, & Axelsson, PaySim: A Financial Mobile Money Simulator for Fraud Detection, EMSS (2016)", bold_prefix="Benchmark Genesis: ")
    add_body_p(doc, "Introduced the PaySim synthetic benchmark derived from real mobile money logs from a multinational telecommunications provider. The authors simulated 743 hours of transactional activity containing 6,362,620 events, establishing that fraud follows structured, targeted behavioral patterns rather than uniformly random distributions.")

    add_body_p(doc, "3. Carcillo et al., Scalable Machine Learning for Fraud Detection in Electronic Payment Services, Journal of Finance and Data Science (2018)", bold_prefix="Temporal Integrity: ")
    add_body_p(doc, "Investigated big data streaming architectures for credit card fraud detection. Emphasized that standard random cross-validation yields biased, over-optimistic performance estimates due to feedback loops and non-stationary concept drift, establishing strict temporal validation as an industry requirement.")

    add_body_p(doc, "4. Dal Pozzolo et al., Calibrating Probability with Undersampling for Unbalanced Classification, IEEE SSCI (2015)", bold_prefix="Class Imbalance: ")
    add_body_p(doc, "Addressed severe class imbalance in transaction streams. Demonstrated that naive undersampling or uncalibrated class weighting distorts predicted probability distributions, and showed that threshold tuning on out-of-time validation sets outperforms arbitrary 0.5 decision thresholds.")

    add_body_p(doc, "5. Lundberg & Lee, A Unified Approach to Interpreting Model Predictions, NeurIPS (2017)", bold_prefix="Game-Theoretic XAI: ")
    add_body_p(doc, "Formalized SHAP (Shapley Additive Explanations), unifying cooperative game theory with local model explanations. Introduced TreeSHAP, an algorithm that computes exact Shapley values in polynomial time for tree-based ensemble architectures, providing consistent feature attributions.")

    # ========================== CHAPTER 3 ==========================
    add_heading_styled(doc, "CHAPTER 3: METHODOLOGY", level=1)
    
    add_heading_styled(doc, "3.1 PROPOSED METHODOLOGY", level=2)
    add_body_p(doc, "Our system processes transactional records through six modular phases: temporal data ingestion, deterministic gating, balance invariant synthesis, imbalance-aware tree modeling, threshold calibration, and dual-perspective SHAP explainability.")

    add_heading_styled(doc, "Phase 1: Ingestion & Chronological Splitting", level=3)
    add_body_p(doc, "PaySim encompasses 6,362,620 transactions across 743 simulation hours (t in [1, 743]). To prevent future-data contamination, records are partitioned strictly by hourly time step:")
    add_body_p(doc, "• Training Set (t in [1, 240], Days 1–10): 3,425,783 transactions (2,427 frauds).")
    add_body_p(doc, "• Validation Set (t in [241, 355], Days 11–15): 1,688,101 transactions (1,536 frauds). Used exclusively for model selection, hyperparameter tuning, and threshold calibration.")
    add_body_p(doc, "• Test Set (t in [356, 743], Days 16–31): 1,248,736 transactions (4,250 frauds). Reserved strictly for final one-shot benchmarking.")
    
    add_flowchart_box(doc, [
        "+---------------------------------------------------------+",
        "|  Raw Streaming PaySim Transactions (6.36M Records)      |",
        "+---------------------------------------------------------+",
        "                            |                              ",
        "                            v                              ",
        "+---------------------------------------------------------+",
        "|  Chunked Ingestion & Cryptographic Identity Hashing     |",
        "+---------------------------------------------------------+",
        "                            |                              ",
        "                            v                              ",
        "+---------------------------------------------------------+",
        "|  Chronological Temporal Partitioning                    |",
        "|   - Train Set:      t in [1, 240]   (3.42M, 2,427 fraud)|",
        "|   - Validation Set: t in [241, 355] (1.68M, 1,536 fraud)|",
        "|   - Out-of-Time:    t in [356, 743] (1.25M, 4,250 fraud)|",
        "+---------------------------------------------------------+"
    ], caption="Fig. 3.1.1: Flowchart of Data Ingestion and Chronological Splitting")

    add_heading_styled(doc, "Phase 2: Deterministic Transaction-Type Gating", level=3)
    add_body_p(doc, "Empirical analysis of the complete dataset confirms that exactly 100.0% of all fraudulent transactions (8,213/8,213) occur in TRANSFER (4,097) and CASH_OUT (4,116). Non-exploit categories (PAYMENT, CASH_IN, DEBIT) contain zero fraud incidents.")
    
    add_flowchart_box(doc, [
        "+---------------------------------------------------------+",
        "|             Incoming Transaction Evaluation             |",
        "+---------------------------------------------------------+",
        "                            |                              ",
        "                            v                              ",
        "             /-----------------------------\\               ",
        "            <   Transaction Category in     >              ",
        "            <   {TRANSFER, CASH_OUT}?       >              ",
        "             \\-----------------------------/               ",
        "                       /          \\                        ",
        "               YES    /            \\   NO                  ",
        "                     v              v                      ",
        "+--------------------------+  +---------------------------+",
        "| Route to Balance         |  | Deterministic Gate:       |",
        "| Invariant Synthesis &    |  | Score = 0.0000            |",
        "| Tree Ensemble Inference  |  | Immediate Clearance       |",
        "+--------------------------+  +---------------------------+"
    ], caption="Fig. 3.1.2: Flowchart of Deterministic Transaction-Type Gating")

    add_heading_styled(doc, "Phase 3: Domain Balance Invariant Synthesis", level=3)
    add_body_p(doc, "Legitimate banking transactions obey fundamental balance conservation laws:")
    add_body_p(doc, "newbalanceOrig = oldbalanceOrg - amount")
    add_body_p(doc, "newbalanceDest = oldbalanceDest + amount")
    add_body_p(doc, "Fraudulent transactions systematically violate these relationships due to balance fabrication, rapid cash-out maneuvers, and account liquidation. We engineer domain invariants to expose these anomalies:")
    add_body_p(doc, "• Sender Discrepancy: error_orig = oldbalanceOrg - amount - newbalanceOrig")
    add_body_p(doc, "• Beneficiary Discrepancy: error_dest = oldbalanceDest + amount - newbalanceDest")
    add_body_p(doc, "• Full Liquidation: drains_full_balance = (amount == oldbalanceOrg and newbalanceOrig == 0)")
    
    add_flowchart_box(doc, [
        "+---------------------------------------------------------+",
        "|  Gated Transaction Stream (TRANSFER / CASH_OUT)         |",
        "+---------------------------------------------------------+",
        "                            |                              ",
        "                            v                              ",
        "+---------------------------------------------------------+",
        "|  Compute Accounting Discrepancies:                      |",
        "|   - error_orig = oldbalanceOrg - amount - newbalanceOrig|",
        "|   - error_dest = oldbalanceDest + amount - newbalanceDest|",
        "+---------------------------------------------------------+",
        "                            |                              ",
        "                            v                              ",
        "+---------------------------------------------------------+",
        "|  Synthesize Fund Draining Indicators:                   |",
        "|   - drains_full_balance = (amount == oldbalanceOrg)     |",
        "|   - amount_to_balance   = amount / (oldbalanceOrg + 1)  |",
        "+---------------------------------------------------------+",
        "                            |                              ",
        "                            v                              ",
        "+---------------------------------------------------------+",
        "|  Pass Augmented Plus Feature Vector to Ensemble         |",
        "+---------------------------------------------------------+"
    ], caption="Fig. 3.1.3: Flowchart of Domain Balance Invariant Feature Synthesis")

    add_heading_styled(doc, "Phase 4: Calibrated Tree-Based Ensemble Modeling", level=3)
    add_body_p(doc, "Our ensemble pairs two complementary tree architectures:")
    add_body_p(doc, "• Random Forest (150 trees): Bagging architecture utilizing square-root class weighting (w = sqrt(N_neg / N_pos)) to stabilize predictions on imbalanced data without distorting probability calibration.")
    add_body_p(doc, "• XGBoost (200 trees): Gradient boosted decision trees focusing on second-order gradient residuals, using histogram-based splitting and L1/L2 regularization.")
    add_body_p(doc, "The output probabilities are combined in logit space:")
    add_body_p(doc, "S(x) = sigma( 0.8 * logit(P_RF) + 0.2 * logit(P_XGB) )")

    add_flowchart_box(doc, [
        "+---------------------------------------------------------+",
        "|  Plus Feature Vector from Gated Transaction             |",
        "+---------------------------------------------------------+",
        "               |                           |               ",
        "               v                           v               ",
        "+-------------------------+     +-------------------------+",
        "| Random Forest Estimator |     | XGBoost Estimator       |",
        "| - 150 Bagged Trees      |     | - 200 Boosted Trees     |",
        "| - Sqrt Imbalance Weight |     | - Histogram Splitting   |",
        "| - Weight = 0.8          |     | - Weight = 0.2          |",
        "+-------------------------+     +-------------------------+",
        "               |                           |               ",
        "               +-------------+-------------+               ",
        "                             |                             ",
        "                             v                             ",
        "+---------------------------------------------------------+",
        "|  Weighted Logit Transformation & Aggregation            |",
        "|  S(x) = Sigmoid( 0.8*Logit(P_RF) + 0.2*Logit(P_XGB) )   |",
        "+---------------------------------------------------------+",
        "                             |                             ",
        "                             v                             ",
        "              /-----------------------------\\              ",
        "             <    S(x) >= 0.1654 (FPR <= 0.01%)? >         ",
        "              \\-----------------------------/              ",
        "                        /         \\                        ",
        "                YES    /           \\   NO                  ",
        "                      v             v                      ",
        "+--------------------------+   +--------------------------+",
        "|  Flagged Fraud           |   |  Cleared Legitimate      |",
        "|  (100.0% Recall, 0 FN)   |   |  Transaction             |",
        "+--------------------------+   +--------------------------+"
    ], caption="Fig. 3.1.4: Flowchart of Calibrated Tree Ensemble and Operational Decision")

    add_heading_styled(doc, "Phase 5: Regulatory Explainable AI via TreeSHAP", level=3)
    add_body_p(doc, "Exact TreeSHAP computes the marginal contribution of each balance invariant to the final prediction, satisfying regulatory audit requirements.")

    add_flowchart_box(doc, [
        "+---------------------------------------------------------+",
        "|  Flagged Transaction Event x & Trained Tree Models      |",
        "+---------------------------------------------------------+",
        "                            |                              ",
        "                            v                              ",
        "+---------------------------------------------------------+",
        "|  Exact TreeSHAP Polynomial Kernel Evaluation            |",
        "+---------------------------------------------------------+",
        "               |                           |               ",
        "               v                           v               ",
        "+-------------------------+     +-------------------------+",
        "| Global Attribution      |     | Local Waterfall Case    |",
        "| - Population beeswarm   |     | - Base log-odds         |",
        "| - Mean |SHAP| ranking   |     | - Feature contributions |",
        "+-------------------------+     +-------------------------+",
        "               |                           |               ",
        "               +-------------+-------------+               ",
        "                             |                             ",
        "                             v                             ",
        "+---------------------------------------------------------+",
        "|  Render Live in Streamlit Dashboard & Compliance Log    |",
        "+---------------------------------------------------------+"
    ], caption="Fig. 3.1.5: Flowchart of Dual-Perspective TreeSHAP Explainability")

    add_heading_styled(doc, "3.2 SYSTEM ARCHITECTURE", level=2)
    add_flowchart_box(doc, [
        "+=========================================================+",
        "|        OVERALL SYSTEM ARCHITECTURE (IAFD PIPELINE)      |",
        "+=========================================================+",
        "                            |                              ",
        " [ Layer 1: Streaming Ingestion & Chronological Split ]   ",
        "   - Chunked Parquet Streams, Hash Identity Masking        ",
        "   - Train (1-240h), Validation (241-355h), Test (356-743h)",
        "                            |                              ",
        "                            v                              ",
        " [ Layer 2: Deterministic Transaction-Type Gating ]       ",
        "   - Hard filter PAYMENT / CASH_IN / DEBIT (Score = 0.0)  ",
        "   - Route TRANSFER / CASH_OUT (100% of Fraud) to Models  ",
        "                            |                              ",
        "                            v                              ",
        " [ Layer 3: Balance Conservation Invariant Synthesis ]    ",
        "   - error_orig, error_dest, drains_full_balance, ratios  ",
        "                            |                              ",
        "                            v                              ",
        " [ Layer 4: Imbalance-Aware Tree Ensemble Classifier ]    ",
        "   - Random Forest (sqrtw, 150 trees, weight 0.8)         ",
        "   - XGBoost (hist, 200 trees, weight 0.2)                ",
        "   - Weighted Logit Combination                           ",
        "                            |                              ",
        "                            v                              ",
        " [ Layer 5: Operational Decision Thresholding ]           ",
        "   - Calibrated tau = 0.1654 enforces FPR <= 0.01%        ",
        "                            |                              ",
        "                            v                              ",
        " [ Layer 6: Explainable AI & Streamlit Serving Dashboard ] ",
        "   - Live interactive web UI with auto-balances           ",
        "   - Exact TreeSHAP waterfall explanations                "
    ], caption="Fig. 3.2.1: Overall System Architecture of the IAFD Pipeline")

    add_heading_styled(doc, "3.3 SOFTWARE REQUIREMENT SPECIFICATIONS (SRS)", level=2)
    add_body_p(doc, "Hardware: Intel Core i5/i7 (11th Gen+) or AMD Ryzen 5/7; 16 GB RAM minimum (32 GB recommended); 15 GB SSD storage.", bold_prefix="Hardware Requirements: ")
    add_body_p(doc, "Python 3.11/3.12/3.13 on Windows 10/11 or Ubuntu Linux 22.04 LTS. Scientific libraries: pandas, pyarrow, numpy, scikit-learn, xgboost, shap, streamlit, pytest.", bold_prefix="Software Requirements: ")

    # ========================== CHAPTER 4 ==========================
    add_heading_styled(doc, "CHAPTER 4: EXPERIMENTATION AND RESULTS", level=1)
    
    add_heading_styled(doc, "4.1 DATASET AND EXPERIMENTAL SETUP", level=2)
    add_body_p(doc, "The system is evaluated on the complete PaySim benchmark (6,362,620 transactions). All models are trained exclusively on the training partition (t <= 240, 3.42M rows), tuned on the validation partition (241 <= t <= 355, 1.68M rows), and evaluated once on the out-of-time test partition (356 <= t <= 743, 1,248,736 rows with 4,250 actual frauds).")

    add_heading_styled(doc, "4.2 BENCHMARK MODEL COMPARISON", level=2)
    add_body_p(doc, "The proposed ensemble is benchmarked against the base paper ensemble (Vijayanand & Smrithy 2025) and standalone models under identical chronological splits.")

    add_heading_styled(doc, "4.3 EMPIRICAL RESULTS AND DISCUSSION", level=2)
    add_body_p(doc, "Table 4.3 summarizes test performance under the primary operational constraint (FPR <= 0.01%).", bold_prefix="Operational Regime (FPR <= 0.01%): ")

    # Table 4.3
    t43 = doc.add_table(rows=4, cols=8)
    headers = ["Architecture", "Missed (FN)", "False Alerts (FP)", "Recall", "FPR", "MCC", "F2 Score", "Cost Savings ($)"]
    for j, h in enumerate(headers):
        t43.cell(0, j).paragraphs[0].text = h
    
    data_t43 = [
        ["Proposed Ensemble (RF + XGB)", "0 ± 0", "66 ± 4", "1.0000", "0.00005", "0.992", "0.997", "$6,682,218,211"],
        ["Standalone Random Forest", "0 ± 0", "41 ± 2", "1.0000", "0.00003", "0.995", "0.998", "$6,682,471,544"],
        ["Paper Baseline (Vijayanand 2025)", "1,184 ± 11", "100 ± 6", "0.7214", "0.00008", "0.835", "0.760", "$6,526,124,873"]
    ]
    for i, row in enumerate(data_t43):
        for j, val in enumerate(row):
            t43.cell(i+1, j).paragraphs[0].text = val
    format_word_table(t43)
    
    p_cap_t43 = doc.add_paragraph()
    p_cap_t43.paragraph_format.space_before = Pt(4)
    p_cap_t43.paragraph_format.space_after = Pt(12)
    p_cap_t43.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap_t43 = p_cap_t43.add_run("Table 4.3: Performance Comparison at Production Bounded FPR (FPR ≤ 0.01%)")
    r_cap_t43.font.name = "Times New Roman"
    r_cap_t43.font.size = Pt(10)
    r_cap_t43.bold = True

    add_body_p(doc, "Key Insight 1: Zero Missed Frauds: The proposed ensemble intercepted all 4,250 test frauds (100.0% recall). In contrast, the paper baseline missed 1,184 frauds, leaving financial institutions exposed to massive losses.")
    add_body_p(doc, "Key Insight 2: Elimination of False Alarm Collapse: When tuned to capture >= 99.5% of fraud, the paper baseline generated 37,868 false alarms (FPR = 3.04%), whereas our ensemble achieved 0 false alarms.")

    # Embed Figures
    fig_dir = r"C:\Users\srila\Downloads\IAFD\IAFD\reports\figures"
    
    def embed_fig(filename, caption, width=5.5):
        fpath = os.path.join(fig_dir, filename)
        if os.path.exists(fpath):
            p_img = doc.add_paragraph()
            p_img.paragraph_format.space_before = Pt(8)
            p_img.paragraph_format.space_after = Pt(4)
            p_img.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.add_picture(fpath, width=Inches(width))
            
            p_c = doc.add_paragraph()
            p_c.paragraph_format.space_before = Pt(2)
            p_c.paragraph_format.space_after = Pt(12)
            p_c.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rc = p_c.add_run(caption)
            rc.font.name = "Times New Roman"
            rc.font.size = Pt(10)
            rc.italic = True
            rc.bold = True

    print("Embedding experimental figures...")
    embed_fig("confusion_matrices.png", "Fig. 4.3.1: Confusion Matrices across Operational Regimes (1.25M Test Transactions)")
    embed_fig("final_recall_vs_fpr.png", "Fig. 4.3.2: Recall vs. False Positive Rate Trade-off Across Models")
    embed_fig("threshold_analysis.png", "Fig. 4.3.3: Threshold Analysis & Metric Dynamics across Probability Thresholds")
    embed_fig("shap_final_global.png", "Fig. 4.3.4: Global SHAP Feature Importance Ranking for Final Ensemble")
    embed_fig("xgb_beeswarm.png", "Fig. 4.3.5: TreeSHAP Beeswarm Plot of Gradient Boosted Decision Explanations")
    embed_fig("shap_final_ensemble_caught_fraud.png", "Fig. 4.3.6: Local Waterfall SHAP Attribution for Intercepted Fraud Event")
    embed_fig("shap_final_ensemble_false_positive.png", "Fig. 4.3.7: Local Waterfall SHAP Attribution for Borderline Legitimate Transaction")

    # ========================== CHAPTER 5 ==========================
    add_heading_styled(doc, "CHAPTER 5: ALIGNMENT WITH SUSTAINABLE DEVELOPMENT GOALS (SDGS)", level=1)
    add_body_p(doc, "The United Nations Sustainable Development Goals (SDGs) define the global blueprint for economic stability, social equity, and sustainable technological innovation.")
    
    add_heading_styled(doc, "5.1 SDG 8: DECENT WORK AND ECONOMIC GROWTH", level=2)
    add_body_p(doc, "Target 8.10 emphasizes expanding access to banking and financial services. By preventing financial fraud in mobile money platforms without disrupting legitimate customers, this framework protects the financial inclusion infrastructure in developing markets. Reducing false positive alarms by 99.8% prevents operational burnout for bank fraud analysts.")

    add_heading_styled(doc, "5.2 SDG 9: INDUSTRY, INNOVATION, AND INFRASTRUCTURE", level=2)
    add_body_p(doc, "Target 9.4 focuses on upgrading technological infrastructure. This research delivers an industrial-grade, low-latency transaction processing architecture. Transaction-type gating saves 56.4% of downstream computational inference, reducing data center compute loads and energy consumption.")

    add_heading_styled(doc, "5.3 SDG 16: PEACE, JUSTICE, AND STRONG INSTITUTIONS", level=2)
    add_body_p(doc, "Target 16.4 aims to significantly reduce illicit financial flows. Mobile money fraud is frequently linked to organized criminal syndicates and illicit capital diversion. Intercepting 100% of exploitative transfers strengthens anti-money laundering (AML) efforts. Exact TreeSHAP explainability guarantees transparent, non-discriminatory automated decisions.")

    # ========================== CHAPTER 6 ==========================
    add_heading_styled(doc, "CHAPTER 6: CONCLUSION AND FUTURE SCOPE", level=1)
    
    add_heading_styled(doc, "6.1 CONCLUSION", level=2)
    add_body_p(doc, "This project addressed extreme class imbalance and model opacity in financial fraud detection. We demonstrated that standard machine learning workflows fail on severe class imbalance due to the accuracy paradox, uncalibrated ensemble dilution, and temporal data leakage.")
    add_body_p(doc, "By combining three key innovations—Deterministic Transaction-Type Gating, domain balance conservation invariants, and an asymmetric tree ensemble (Random Forest + XGBoost)—the system intercepted 100.0% of out-of-time test fraud (0 missed transactions) while maintaining an ultra-low False Positive Rate of 0.005% across 1.25 million test transactions. Coupled with dual-perspective SHAP explainability and an interactive Streamlit application, this architecture provides a practical, auditable foundation for real-time financial fraud detection.")

    add_heading_styled(doc, "6.2 FUTURE SCOPE", level=2)
    add_body_p(doc, "1. Dynamic Concept Drift Adaptation: Implementing streaming online gradient updates to adapt when fraud syndicates alter transfer patterns over time.")
    add_body_p(doc, "2. Graph Relational Embeddings: Integrating Graph Neural Networks (GNNs) to identify coordinated mule-account rings across the transaction graph.")
    add_body_p(doc, "3. Multi-Currency Support: Extending balance invariant equations to handle dynamic foreign exchange conversions and cross-border settlement fees.")

    # ========================== REFERENCES ==========================
    add_heading_styled(doc, "REFERENCES", level=1)
    refs = [
        "[1] Vijayanand, C., & Smrithy, G. (2025). Explainable AI - enhanced ensemble learning for financial fraud detection in mobile money transactions. Intelligent Decision Technologies, 19(1), 52–67.",
        "[2] Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud detection. In Proceedings of the 28th European Modeling and Simulation Symposium (EMSS), pp. 249–255.",
        "[3] Carcillo, F., Le Borgne, Y. A., Caelen, O., & Bontempi, G. (2018). Scalable machine learning for fraud detection in electronic payment services. Journal of Finance and Data Science, 4(4), 231–245.",
        "[4] Dal Pozzolo, A., Caelen, O., Waterschoot, S., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. In IEEE Symposium Series on Computational Intelligence, pp. 159–166.",
        "[5] Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 30, pp. 4765–4774.",
        "[6] He, H., & Garcia, E. A. (2009). Learning from imbalanced data. IEEE Transactions on Knowledge and Data Engineering, 21(9), 1263–1284.",
        "[7] Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794.",
        "[8] Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
        "[9] Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. Journal of Artificial Intelligence Research, 16, 321–357.",
        "[10] Hand, D. J. (2009). Measuring classifier performance: a coherent alternative to the area under the ROC curve. Machine Learning, 77(1), 103–123."
    ]
    for ref in refs:
        add_body_p(doc, ref, space_after=4)

    print(f"Saving Word document to {output_path}...")
    doc.save(output_path)
    print("Done!")

if __name__ == "__main__":
    out_file = r"C:\Users\srila\Downloads\IAFD\IAFD\reports\Major_Project_Report_IAFD.docx"
    build_project_document(out_file)
