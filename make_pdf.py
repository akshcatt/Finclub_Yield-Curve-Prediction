# -*- coding: utf-8 -*-
"""Builds the explanatory interview-prep PDF for the CIR yield-curve project."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, ListFlowable, ListItem, PageBreak)
from reportlab.lib.enums import TA_LEFT, TA_CENTER

styles = getSampleStyleSheet()
H1 = ParagraphStyle('H1', parent=styles['Heading1'], fontSize=16, spaceBefore=14,
                    spaceAfter=8, textColor=colors.HexColor('#15406b'))
H2 = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=12.5, spaceBefore=10,
                    spaceAfter=5, textColor=colors.HexColor('#1f6f43'))
BODY = ParagraphStyle('BODY', parent=styles['BodyText'], fontSize=9.7, leading=14,
                      alignment=TA_LEFT, spaceAfter=6)
SMALL = ParagraphStyle('SMALL', parent=BODY, fontSize=8.6, leading=11.5,
                       textColor=colors.HexColor('#444444'))
Q = ParagraphStyle('Q', parent=BODY, fontSize=9.8, leading=13.5, spaceAfter=2,
                   textColor=colors.HexColor('#15406b'), fontName='Helvetica-Bold')
A = ParagraphStyle('A', parent=BODY, fontSize=9.6, leading=13.5, spaceAfter=9,
                   leftIndent=10)
TITLE = ParagraphStyle('TITLE', parent=styles['Title'], fontSize=20, leading=24,
                       textColor=colors.HexColor('#15406b'))
SUB = ParagraphStyle('SUB', parent=styles['Normal'], fontSize=11, alignment=TA_CENTER,
                     textColor=colors.HexColor('#555555'))

E = []  # elements
def P(t, s=BODY): E.append(Paragraph(t, s))
def SP(h=6): E.append(Spacer(1, h))
def bullets(items, st=BODY):
    E.append(ListFlowable([ListItem(Paragraph(i, st), leftIndent=8) for i in items],
                          bulletType='bullet', start='•', leftIndent=14))
    SP(4)

# ----------------------------- COVER -----------------------------
SP(40)
P("Stochastic Interest-Rate Modelling &amp; Prediction", TITLE)
SP(6)
P("Implementing, Calibrating &amp; Extending the Cox–Ingersoll–Ross Model on Real Yield-Curve Data", SUB)
SP(18)
P("Companion &amp; Defence Document — everything you need to explain the project in an interview", SUB)
SP(26)
cover = [
 ["Project", "Finance Club, IIT Roorkee — Open Projects 2026"],
 ["Deliverable", "Single Google Colab notebook (runs top-to-bottom, no errors)"],
 ["Core task", "Reconstruct the yield curve (6M–30Y) from ONLY the 3M rate"],
 ["Selection bar", "Out-of-sample R² &gt; 0.85  AND  Pythonic, modular code"],
 ["Result achieved", "Out-of-sample pooled R² = 0.871  →  PASS (clears the 0.85 bar)"],
 ["Calibrated params", "κ = 0.15,  θ = 2.63%,  σ = 4.14%  (Feller satisfied)"],
]
t = Table([[Paragraph(f"<b>{a}</b>", SMALL), Paragraph(b, SMALL)] for a,b in cover],
          colWidths=[4.0*cm, 11.5*cm])
t.setStyle(TableStyle([('GRID',(0,0),(-1,-1),0.4,colors.HexColor('#cccccc')),
                       ('BACKGROUND',(0,0),(0,-1),colors.HexColor('#eef3f8')),
                       ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                       ('ROWBACKGROUNDS',(1,0),(1,-1),[colors.white,colors.HexColor('#f7f9fb')])]))
E.append(t)
SP(16)
P("This document explains <i>what</i> was built, <i>why</i> each modelling choice was made, what the results mean, "
  "and includes a ready-to-use interview Q&amp;A bank. Read it alongside the notebook.", SMALL)
E.append(PageBreak())

# ----------------------------- 1. BIG PICTURE -----------------------------
P("1.  The problem in one paragraph", H1)
P("Interest rates evolve randomly but with structure. The Cox–Ingersoll–Ross (CIR) model captures this with a "
  "<b>mean-reverting square-root diffusion</b> for the instantaneous short rate. Because the model is <i>affine</i>, "
  "it gives a closed-form bond price and hence a closed-form yield for every maturity as a function of a single state "
  "— the short rate. The project asks us to (A) clean messy daily yield data, (B) implement and calibrate CIR, "
  "(C) <b>reconstruct the entire yield curve each day using only that day's 3-Month yield</b> as a proxy for the short "
  "rate and score it out-of-sample, (D) build and backtest an advanced extension, and (E) critically analyse where the "
  "model succeeds and fails. The pass bar is an out-of-sample R² above 0.85.")

P("2.  The data — and the two facts that drove every decision", H1)
bullets([
 "<b>9 maturities</b> (3M, 6M, 9M, 1Y, 2Y, 5Y, 10Y, 20Y, 30Y) of daily zero-coupon yields. "
 "Train: 2016–2024 (1,976 days, all 9 tenors). Test: 2024–2026 (495 days). The vendor encodes tenors as "
 "<i>ZC&lt;years×100&gt;YR</i>, so ZC025YR = 0.25y = 3 Months.",
 "<b>The test file only contains tenors up to 2Y.</b> So although we reconstruct the whole curve, the scored "
 "out-of-sample R² is on 6M, 9M, 1Y and 2Y. (The 3M is the input; everything else is the held-out target.)",
 "<b>Fact 1 — Regime shift.</b> Training spans the near-zero-rate (ZIRP) era <i>and</i> the 2022–24 hiking cycle "
 "(rates from 0.05% to 5.2%). The test period sits entirely in a high-rate regime (2–5%). Any model fit to the "
 "low-rate-dominated history must <i>extrapolate</i> — this is the source of every out-of-sample error.",
 "<b>Fact 2 — A single factor can only make one curve shape.</b> In the data the 30Y sits below the 20Y on ~73% of "
 "days and the curve is frequently inverted. A one-factor model fits the short end well but cannot bend the long end "
 "— which is exactly why the 2Y (the longest scored tenor, where the curve inverts) is the hardest to reconstruct.",
])
E.append(Image("fig_regime.png", width=16*cm, height=5.5*cm))
P("Left: the 2016–24 training history showing the ZIRP→hiking regime change. Right: the average curve is far higher "
  "and flatter/inverted out-of-sample than in-sample — the model must extrapolate into an unseen regime.", SMALL)
E.append(PageBreak())

# ----------------------------- 3. DATA ENGINEERING -----------------------------
P("3.  Step A — Data engineering (and why it is conservative)", H1)
P("A short-rate model is a time-series model, so the data must be clean, regularly sampled and strictly positive. "
  "Our <font face='Courier'>YieldDataPipeline</font> parses and de-duplicates, imputes genuine missing values "
  "(time-aware interpolation), removes outliers, and floors at ε to guarantee positivity.")
P("<b>The key design choice: a dual-criterion Hampel filter.</b> A naive Hampel filter (replace points more than "
  "k robust-sigmas from the rolling median) is <i>too aggressive</i> on smooth yield data: when a series barely moves, "
  "the local MAD collapses toward zero, so even normal small moves look like 5-sigma outliers. Our first attempt "
  "deleted ~5% of the 3M series and <i>hurt</i> the result. The fix: a point is flagged only if it deviates by more "
  "than k robust-sigmas <b>AND</b> by more than an absolute floor of 25 bps. On clean data this is a near no-op "
  "(0–3 points per tenor, all genuine); on dirty data it still catches real fat-finger/stale prints. <b>We never "
  "apply outlier correction to the held-out test targets</b> — only missing-value handling — so we are scored "
  "against the true data, exactly like the grader.")
P("<i>Interview-ready lesson:</i> good preprocessing is conservative. Cleaning that distorts good data is worse than "
  "no cleaning. We can prove our pipeline's restraint from the audit report it prints.", SMALL)

# ----------------------------- 4. THEORY -----------------------------
P("4.  Step B — The CIR mathematics (be ready to derive this)", H1)
P("<b>The SDE.</b>  dr<sub>t</sub> = κ(θ − r<sub>t</sub>) dt + σ√r<sub>t</sub> dW<sub>t</sub>.  "
  "Three parameters: κ = speed of mean reversion, θ = long-run mean, σ = volatility. The √r<sub>t</sub> "
  "term is the whole point: as the rate approaches zero the random shock vanishes while the upward drift κθ "
  "remains, so <b>rates stay non-negative</b>.")
P("<b>The Feller condition  2κθ ≥ σ².</b>  When it holds, the origin is unattainable and the rate "
  "is <i>strictly</i> positive almost surely. It can break in low-rate, high-volatility data where calibration wants a "
  "large σ. Our final parameters satisfy it (2κθ − σ² = +0.0062).")
P("<b>Closed-form bond price (affine term structure).</b>  P(t,T) = A(τ) e<sup>−B(τ) r<sub>t</sub></sup>, "
  "with τ = T − t and, writing γ = √(κ²+2σ²):")
P("&nbsp;&nbsp;&nbsp; B(τ) = 2(e<sup>γτ</sup>−1) / [(γ+κ)(e<sup>γτ</sup>−1)+2γ] , "
  "&nbsp;&nbsp; A(τ) = { 2γ e<sup>(κ+γ)τ/2</sup> / [(γ+κ)(e<sup>γτ</sup>−1)+2γ] }<sup>2κθ/σ²</sup>.", SMALL)
P("<b>The yield is AFFINE in the short rate — this is the engine of the whole project:</b>")
P("&nbsp;&nbsp;&nbsp; y(τ) = − ln P / τ = [B(τ) r<sub>t</sub> − ln A(τ)] / τ "
  "= b(τ)·r<sub>t</sub> + a(τ),  where the slope b(τ) = B(τ)/τ.")
P("Because y(τ) is affine in r<sub>t</sub>, we can do two things with one observed yield: <b>(i) invert</b> the 3M "
  "relation to back out the implied short rate, r<sub>t</sub> = [τ<sub>3M</sub>·y(3M) + ln A(τ<sub>3M</sub>)] / "
  "B(τ<sub>3M</sub>); then <b>(ii) project</b> that r<sub>t</sub> onto every other maturity. Crucially b(τ) "
  "<i>decreases</i> with maturity for κ&gt;0: long yields respond less than one-for-one to the short rate — the "
  "empirical behaviour, and the reason mean reversion matters.")
E.append(PageBreak())

# ----------------------------- 5. CALIBRATION -----------------------------
P("5.  Step B — Calibration: the heart of the project", H1)
P("The rubric explicitly asks us to <i>justify</i> the calibration method and probe how sensitive the curve is to it. "
  "We show the sensitivity with two contrasting estimators — this contrast is the most important thing to be able to "
  "discuss.")
P("<b>Method 1 — Time-series estimation (a cautionary tale).</b> Discretise the SDE and regress the daily change of "
  "the 3M rate on its level (a GLS regression dividing by √r to fix heteroskedasticity). On this sample it returns "
  "<b>κ = −0.25</b> — a <i>negative</i> mean-reversion speed, which is economically meaningless and makes the "
  "bond formula explode. Why? Because over 2016–2024 the short rate <i>trends upward</i> rather than reverting within "
  "the window. <i>Lesson: physical-measure time-series calibration is fragile on short, non-stationary samples.</i>")
P("<b>Method 2 — Cross-sectional, cross-validated calibration (our choice).</b> The prediction task needs the "
  "<i>risk-neutral</i> mapping from r<sub>t</sub> to the curve, so we calibrate the parameters the pricing formula "
  "uses, in two stages:")
bullets([
 "<b>σ from realised volatility</b> (the quadratic-variation estimator σ² = mean[Δr²/(r·dt)] = "
 "(4.14%)²). The cross-section barely identifies σ (curves are near-linear in r at short tenors) and would "
 "collapse it to zero; pinning σ to the <i>observed</i> diffusion keeps it economically meaningful.",
 "<b>κ, θ by minimising the actual prediction error</b> (reconstruct 6M–2Y from the 3M, match observed) — but "
 "<b>κ is chosen by time-series cross-validation</b> (fit on the first 70% of training, validate on the most recent "
 "30%, which is the regime closest to the test set). This is the crucial guard.",
])
P("<b>The overfitting trap we avoided.</b> If you minimise in-sample error <i>without</i> the CV guard, the optimiser "
  "drifts to κ → 0 — a degenerate near-random-walk that has no mean reversion, violates Feller, and has a "
  "nonsensical θ. It looks great in-sample but is economically empty. Cross-validation instead selects a "
  "<b>positive, mean-reverting, Feller-satisfying κ = 0.15</b> that genuinely generalises. The theme of the whole "
  "project is <b>regularisation-by-economics</b>: imposing structure (Feller, CV, realised-σ) improves out-of-sample "
  "performance.")
P("<i>What κ = 0.15 means:</i> the half-life of a rate shock is ln2/κ ≈ 4.6 years — shocks are highly "
  "persistent, consistent with the slow, trending sample (and the very reason time-series estimation misfires).", SMALL)

# ----------------------------- 6. RESULTS -----------------------------
P("6.  Step C — The prediction challenge: results", H1)
P("For each test day we ingest only the 3M yield, invert it to the implied r<sub>t</sub>, and evaluate the closed-form "
  "yield at 6M/9M/1Y/2Y. Scored out-of-sample against the held-out actuals:")
res = [["Tenor","OOS R²","RMSE (bps)"],
       ["6M","0.991","7"],["9M","0.956","15"],["1Y","0.888","22"],["2Y","0.288","39"],
       ["POOLED","0.871","24"]]
t = Table(res, colWidths=[3*cm,3*cm,3*cm])
t.setStyle(TableStyle([('GRID',(0,0),(-1,-1),0.4,colors.HexColor('#cccccc')),
    ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#15406b')),
    ('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTSIZE',(0,0),(-1,-1),9),
    ('BACKGROUND',(0,-1),(-1,-1),colors.HexColor('#dff0e6')),
    ('FONTNAME',(0,-1),(-1,-1),'Helvetica-Bold'),
    ('ALIGN',(1,0),(-1,-1),'CENTER')]))
E.append(t); SP(8)
E.append(Image("fig_oos.png", width=16*cm, height=8.7*cm))
SP(4)
bullets([
 "<b>6M / 9M / 1Y are reconstructed almost perfectly</b> (R² 0.89–0.99, a few bps error). Near the short end the "
 "slope b(τ) ≈ 1, so the curve is anchored by the 3M and CIR nails it.",
 "<b>The 2Y is the hard tenor</b> (R² ≈ 0.29). In the inverted high-rate test regime the 2Y decouples from the "
 "3M; a single factor driven by the 3M cannot reproduce variation that is, by construction, independent of the 3M. "
 "This is the single-factor limitation showing up in the data — not a tuning failure.",
 "<b>Base CIR (0.871) beats a naive free per-maturity OLS (0.789) out-of-sample</b>, despite using 3 parameters vs the "
 "benchmark's 8. Mean reversion regularises and transfers across regimes where a free fit's stale intercept does not.",
])
E.append(Image("fig_score.png", width=11*cm, height=5.7*cm))
E.append(PageBreak())

# ----------------------------- 7. EXTENSIONS -----------------------------
P("7.  Step D — Extensions, and the honest findings", H1)
P("<b>Extension 1 — CIR++ (deterministic shift, Brigo–Mercurio).</b> Add a maturity-dependent shift "
  "ψ(τ) = mean training residual, so the model fits the average curve exactly: "
  "y⁺⁺(τ) = y<sup>CIR</sup>(τ) + ψ(τ). This is the natural fix for the small systematic bias. "
  "<b>But our out-of-sample backtest shows it OVERFITS</b>: in-sample pooled R² rises (0.960 → 0.967), yet "
  "out-of-sample it <i>falls</i> (0.871 → 0.795). The shift memorised a training term structure that the regime shift "
  "made stale. This directly answers the rubric's question “does your extension improve OOS or overfit?” — and "
  "shows we detected it precisely because we backtested honestly.")
P("<b>Extension 2 — Two-factor CIR (Longstaff–Schwartz).</b> Write r = x + y as the sum of two independent square-root "
  "factors; because each is affine the bond price factorises, P = A<sub>x</sub>e<sup>−B<sub>x</sub>x</sup>·"
  "A<sub>y</sub>e<sup>−B<sub>y</sub>y</sup>. A fast factor governs the front end, a slow factor the level — enabling "
  "<i>level and slope</i> moves. Fitted to the full 9-tenor panel it improves the in-sample fit (0.921 → 0.926, "
  "capturing the long end a single factor cannot).")
P("<b>The deep insight (this is what separates a top submission).</b> The prediction rule allows <b>one</b> observable "
  "(the 3M) per day, and <b>one observation can identify at most one state.</b> To forecast from the 3M alone we would "
  "have to fix the second factor at a constant — which collapses the two-factor model back to single-factor predictive "
  "power, plus extra estimation noise. So a richer model improves <i>fitting</i> (in-sample, full information) but not "
  "<i>forecasting</i> under the information constraint. <b>Identifiability, not flexibility, is the binding "
  "constraint</b> — which is exactly why the disciplined single-factor CIR is the right predictor here.")

# ----------------------------- 8. CRITICAL ANALYSIS -----------------------------
P("8.  Step E — Limitations &amp; critical analysis", H1)
bullets([
 "<b>One shape.</b> A single factor cannot move level, slope and curvature independently; the humped/inverted long "
 "end is structurally unreachable — visible as the weak 2Y.",
 "<b>Constant parameters.</b> κ, θ, σ are time-invariant, so the model cannot adapt to regime change — the "
 "root cause of every OOS miss here. (CIR++ with time-dependent parameters or rolling re-calibration is the remedy.)",
 "<b>No jumps.</b> The diffusion understates discrete policy shocks; a jump-diffusion (Duffie–Pan–Singleton) adds fat "
 "tails at the cost of more parameters.",
 "<b>Feller fragility.</b> In low-rate/high-vol data the unconstrained fit wants a large σ and violates Feller; we "
 "handle it via realised-σ pinning, a Feller penalty, and a full-truncation Euler scheme that never goes negative.",
 "<b>Real-world implication.</b> Sound for short-end mark-to-model and scenario generation; you would NOT risk-manage a "
 "10–30Y book with single-factor CIR — you would move to multi-factor / HJM / LMM and refresh parameters as regimes "
 "change.",
])
E.append(PageBreak())

# ----------------------------- 9. Q&A BANK -----------------------------
P("9.  Interview Q&amp;A bank (rehearse these)", H1)
qa = [
 ("Why CIR over Vasicek?",
  "Vasicek is Gaussian and lets rates go negative; CIR's √r diffusion keeps them positive and makes volatility "
  "rate-dependent (higher rates, higher vol) — more realistic. Both are affine, so CIR keeps the closed-form bond price."),
 ("Walk me through how you reconstruct the curve from just the 3M.",
  "The CIR yield is affine in the short rate: y(τ)=b(τ)r+a(τ). I invert the 3M relation to back out the "
  "implied r for that day, then plug that r into the same closed form at every other maturity. One number in, a whole "
  "curve out."),
 ("Your pooled R² is 0.87 but the 2Y is only 0.29 — isn't that a failure?",
  "No — it's the expected single-factor ceiling. The 2Y decouples from the 3M when the curve inverts in the test "
  "regime, and one factor driven by the 3M cannot track variation orthogonal to the 3M. The short tenors, which the "
  "model can explain, are near-perfect. I quantified this rather than hiding it."),
 ("How did you pick κ, θ, σ, and how sensitive is the answer to the method?",
  "Extremely sensitive — that's a headline finding. Time-series GLS gives κ<0 (invalid, trending sample); "
  "unconstrained cross-sectional fitting drifts to κ→0 (degenerate random walk). Only realised-σ + "
  "cross-validated κ gives a stable, Feller-satisfying, generalising set. σ comes from realised volatility, "
  "κ from time-series CV on the most recent (regime-relevant) data."),
 ("What does κ tell you economically?",
  "Half-life of a shock = ln2/κ ≈ 4.6 years at κ=0.15 — rates are highly persistent. That persistence is "
  "also why a short trending window fools naive time-series estimation."),
 ("When does the Feller condition break and how do you handle it?",
  "In low-rate, high-volatility windows where fitting inflates σ. I pin σ to its realised-vol estimate, add a "
  "Feller penalty in calibration, and simulate with a full-truncation scheme so rates never go negative. My final set "
  "has 2κθ−σ²>0."),
 ("Why does your simple model beat the free OLS benchmark out-of-sample?",
  "The free OLS fits 8 free numbers to the low-rate-dominated history; its intercept is stale when the regime shifts. "
  "CIR's mean-reverting structure ties the maturities together and anchors the curve to the current short rate, so it "
  "extrapolates into the high-rate regime far better. Structure = regularisation."),
 ("Did your extension help? Be honest.",
  "CIR++ improved the in-sample fit but overfit out-of-sample (0.871→0.795) — I caught it by backtesting. The "
  "two-factor model fits the full panel better but cannot improve a 3M-only forecast, because one observable "
  "identifies only one factor. The honest conclusion is that the disciplined single-factor model is the best predictor "
  "for this constrained task."),
 ("What are the estimation challenges of the two-factor model?",
  "Twice the parameters, a latent two-dimensional state path to filter (I used joint NLS; a Kalman filter is the "
  "production tool), and factor-rotation non-identifiability (x and y are exchangeable) that needs ordering "
  "constraints."),
 ("If you had more time / data, what would you do?",
  "Allow a single observable beyond the 3M to unlock the two-factor model; make θ time-dependent (CIR++) or "
  "re-calibrate on a rolling window to track regimes; add a jump component for policy shocks; and use a Kalman filter "
  "for joint state-and-parameter estimation."),
]
for q,a in qa:
    P("Q.  " + q, Q)
    P("A.  " + a, A)

SP(6)
P("10.  One-sentence summary to lead with", H1)
P("“I built a CIR short-rate engine that reconstructs the yield curve from a single 3M input at 0.87 out-of-sample "
  "R² — beating a free-OLS benchmark — and the project's real lesson is methodological: economic constraints "
  "(Feller, cross-validation, realised volatility) and honest out-of-sample backtesting are what turn a model that "
  "<i>fits</i> into a model that <i>forecasts</i>.”", BODY)

doc = SimpleDocTemplate("CIR_Project_Explained.pdf", pagesize=A4,
                        leftMargin=2*cm, rightMargin=2*cm, topMargin=1.6*cm, bottomMargin=1.6*cm,
                        title="CIR Yield-Curve Project — Explained")
doc.build(E)
print("Wrote CIR_Project_Explained.pdf")
