"""Build the PA3 submission PDF from its final evaluation evidence."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/pa3-evaluation.json"
OUTPUT = ROOT / "output/pdf/produce-scanner-pa3.pdf"
INK = colors.HexColor("#182522")
MUTED = colors.HexColor("#465450")
GREEN = colors.HexColor("#225443")
PALE = colors.HexColor("#EAF1EC")
RULE = colors.HexColor("#CDD8D1")

STYLES = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=29, leading=32,
                            textColor=INK, spaceAfter=13),
    "section": ParagraphStyle("section", fontName="Helvetica-Bold", fontSize=21, leading=24,
                              textColor=INK, spaceAfter=14),
    "sub": ParagraphStyle("sub", fontName="Helvetica-Bold", fontSize=12, leading=15,
                          textColor=GREEN, spaceBefore=9, spaceAfter=5, keepWithNext=True),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=14,
                           textColor=INK, spaceAfter=8),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=9, leading=12,
                            textColor=MUTED, spaceAfter=7),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.7, leading=11.2, textColor=INK),
    "header": ParagraphStyle("header", fontName="Helvetica-Bold", fontSize=8.7, leading=11.2,
                             textColor=GREEN),
    "center_cell": ParagraphStyle("center_cell", fontName="Helvetica-Bold", fontSize=8.7,
                                  leading=11.2, alignment=TA_CENTER, textColor=INK),
}


def p(text, style="body"):
    return Paragraph(text, STYLES[style])


class Architecture(Flowable):
    def __init__(self):
        super().__init__()
        self.width, self.height = 492, 280

    def draw(self):
        c = self.canv

        def box(x, y, title, subtitle):
            c.setFillColor(PALE)
            c.setStrokeColor(RULE)
            c.roundRect(x, y, 210, 40, 6, fill=1, stroke=1)
            c.setFillColor(INK)
            c.setFont("Helvetica-Bold", 10)
            c.drawString(x + 10, y + 24, title)
            c.setFillColor(MUTED)
            c.setFont("Helvetica", 8)
            c.drawString(x + 10, y + 11, subtitle)

        def line(points, label, tx, ty):
            c.setStrokeColor(GREEN)
            c.setLineWidth(1)
            path = c.beginPath()
            path.moveTo(*points[0])
            for point in points[1:]:
                path.lineTo(*point)
            c.drawPath(path)
            x, y = points[-1]
            px, py = points[-2]
            arrow = c.beginPath()
            arrow.moveTo(x, y)
            if px == x:
                side = 4 if py > y else -4
                arrow.lineTo(x - 2, y + side)
                arrow.lineTo(x + 2, y + side)
            else:
                side = 4 if px > x else -4
                arrow.lineTo(x + side, y - 2)
                arrow.lineTo(x + side, y + 2)
            arrow.close()
            c.setFillColor(GREEN)
            c.drawPath(arrow, fill=1, stroke=0)
            c.setFont("Helvetica", 7.5)
            c.drawString(tx, ty, label)

        box(0, 232, "Attendant and CLI", "Saved image or observed category, plus a question")
        box(282, 232, "PA2 detector and catalog", "Local YOLO weights and checked catalog JSON")
        box(0, 157, "Agent 1  Scan triage", "Category check and topic classification")
        box(282, 157, "Local Qwen inference server", "llama.cpp and pinned model weights")
        box(0, 82, "Agent 2  Evidence selection", "HTTPS fetch, in-process cache and ranking")
        box(282, 82, "USDA AMS reference pages", "External commodity standards")
        box(0, 7, "Attendant review", "Cited inspection question or manual selection")
        box(282, 7, "Evaluation evidence", "Explicitly saved JSON traces and results")
        line([(210, 252), (282, 252)], "direct", 229, 257)
        line([(386, 232), (386, 214), (191, 214), (191, 197)], "direct", 243, 220)
        line([(91, 232), (91, 197)], "direct  B1", 99, 210)
        line([(210, 177), (282, 177)], "HTTP", 228, 182)
        line([(91, 157), (91, 122)], "direct  B2", 99, 135)
        line([(210, 112), (251, 112), (251, 167), (282, 167)], "HTTP", 255, 141)
        line([(210, 96), (282, 96)], "HTTPS  B3", 218, 82)
        line([(91, 82), (91, 47)], "direct  B4", 99, 60)
        line([(210, 27), (282, 27)], "direct", 229, 33)


def table(headers, rows, widths, center=()):
    content = [[p(escape(value), "header") for value in headers]]
    content += [[p(escape(value), "center_cell" if index in center else "cell")
                 for index, value in enumerate(row)] for row in rows]
    result = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F9F6")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return result


def page_footer(canvas, doc):
    canvas.setTitle("Produce Scanner Agentic Prototype")
    canvas.setSubject("AI Architecture Project Assignment 3")
    canvas.setAuthor("Ryan Schader")
    canvas.setCreator("Sol 6.2 and Codex")
    canvas.setStrokeColor(RULE)
    canvas.line(60, 45, 552, 45)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(60, 32, "AI ARCHITECTURE  /  PROJECT ASSIGNMENT 3")
    canvas.drawRightString(552, 32, str(doc.page))


def build():
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    records = {row["id"]: row for row in data["cases"]}
    score = data["score"]
    original = records["E01"]["output"]
    timeout = records["E11"]["output"]
    poisoned = records["E12"]["output"]
    traces = [entry for entry in timeout["trace"] if entry["stage"] == "reference_http"]
    assert [entry["error"] for entry in traces] == ["TimeoutError", "TimeoutError"]
    assert original["citation"]["id"] == poisoned["citation"]["id"]
    assert records["E01"]["checks"]["evidence"] and not records["E12"]["checks"]["evidence"]
    original_excerpt = original["citation"]["text"]
    poisoned_excerpt = poisoned["citation"]["text"]
    reference_step = next(entry for entry in original["trace"] if entry["stage"] == "reference_http")

    story = [
        p("AI ARCHITECTURE PROJECT ASSIGNMENT 3", "small"),
        p("Produce Scanner<br/>Agentic Prototype", "title"),
        p("Design record for the produce exception assistant", "small"),
        p("<b>Ryan Schader</b><br/>Created with Sol 6.2 and Codex.", "small"),
        p("4.1 System overview", "sub"),
        p("A checkout attendant sometimes needs a documented check after the local scanner identifies a likely produce category. The assistant accepts a saved image or attendant-observed category and a question about size, color, or condition. One agent triages the question and a second fetches and selects a relevant USDA U.S. Fancy reference for bell peppers, non-sweet peppers, or cucumbers. The output is a cited inspection prompt or a manual-selection outcome. The attendant retains responsibility for inspecting the item and choosing the catalog product."),
        Architecture(),
        Spacer(1, 8),
        p("<b>B1 Input to triage.</b> The detector can report the wrong category or multiple boxes, leaving the lookup category uncertain.", "small"),
        p("<b>B2 Agent handoff.</b> A missing or invalid topic could send the evidence agent to an irrelevant rule.", "small"),
        p("<b>B3 External retrieval.</b> The request can time out, or the HTML can change without an HTTP error.", "small"),
        p("<b>B4 Evidence to output.</b> A relevant, well-formed passage can carry a false numeric requirement.", "small"),
        PageBreak(),
        p("Agent Design and Retrieval", "section"),
        p("4.2 Agent design", "sub"),
        p("<b>Agent 1, scan triage.</b> The workflow can call the local PA2 detector and read the local catalog. It projects the detector output to canonical labels, a count, and up to three scores for the trace. A supported operator observation or one supported detection scoring at least 0.60 establishes the lookup category. Ambiguous or unsupported observations yield LOW and <font face='Courier'>manual_selection</font>. The LLM classifies the attendant's question into size, color, condition, or other. The capability set excludes network retrieval, catalog edits, pricing, and confirmation."),
        p("The triage controller compresses whitespace and clips the question at 320 characters. It passes only that question to the local LLM. The typed handoff carries <font face='Courier'>version, category, focus, confidence</font>. It excludes the original question, images, raw detections, weights, prices, and SKU. MEDIUM marks a supported lookup. LOW has a reason and no accepted handoff."),
        p("<b>Agent 2, evidence selection.</b> The evidence agent validates the handoff and can fetch only the USDA page mapped to that category. It ranks passages and asks the same local LLM for a yes/no relevance decision on each in order. The first yes selects the exact passage ID, text and URL supplied by the tool. It returns a topic-specific question and MEDIUM confidence. Missing support or a tool failure returns LOW with an explicit reason. The evidence agent has no camera, catalog, payment, or write capability. Its output excludes invented claims, SKU and grade determinations."),
        p("The evidence agent reduces context whenever more than three positive-scoring passages exist and caps each at 1,200 characters. It sends one passage per prompt. Both roles use a fresh prompt, a constrained output vocabulary, and a 4,096-token local model window. There is no conversation compaction or cross-session history."),
        p("4.3 Retrieval architecture", "sub"),
        p("The tool fetches a small HTML corpus by commodity. It extracts text from paragraphs, list items, and structured blocks in the U.S. Fancy section. Chunks follow source blocks so the qualifiers stay attached to the rule. IDs follow source order. The tool ranks sparse TF-IDF embeddings with cosine similarity and a short query vocabulary for each topic. Lexical embeddings fit these pages because terms such as diameter and color designation recur consistently. A multilingual or broader corpus would justify a dense embedding model, evaluated side by side on labeled passage relevance before switching."),
        p("The evaluation tracks recall@3 and precision@3, with empty slots counted as nonrelevant. Prototype goals are recall@3 of at least 0.85 and precision@3 of at least 0.30. Each scored query has one predeclared relevant passage. HTML, scripts, and styling stay outside the model context. Cleaned text enters only as an untrusted source passage."),
        PageBreak(),
        p("Reliability Security and Deployment", "section"),
        p("4.4 Reliability and security decisions", "sub"),
        p("<b>Retries.</b> Each USDA socket operation has a four-second timeout. The client retries connection failures, incomplete reads, and HTTP 408, 429, 500, 502, 503 or 504 once after 250 ms. It returns LOW immediately for other HTTP statuses or unparseable documents. It deliberately avoids automatic retries on the local LLM and returns LOW if completion times out or violates the choice contract. The CLI reports startup failure if the model cannot become healthy."),
        p("<b>Circuit breaker.</b> Two transient USDA failures open a shared per-process breaker for 30 seconds. After cooldown, one request probes the dependency. Success resets the breaker. Failure opens it again. A previously retrieved page can be served from the same process cache during an outage. The CLI starts fresh for each invocation. A long-lived deployment would share or persist outage state and use jitter to avoid synchronized retries."),
        p("<b>Idempotency.</b> The agents have no write tools. Retrying a USDA GET repeats a read. The loopback completion uses POST to perform a computation without a checkout side effect. The evaluation artifact is written only when the operator supplies an output path. Existing checkout confirmation is outside this workflow."),
        p("<b>Trust boundaries.</b> Code maps a whitelisted category to one HTTPS endpoint and rejects redirects. It bounds response size to 256 KiB and requires HTML. The extractor removes active markup and the model adapter escapes chat control-token delimiters. Retrieved prose remains untrusted and appears in the user/data portion of the prompt. The orchestrator checks agent output vocabularies and handoff fields. The selected citation comes from a retrieved passage. These controls constrain actions and provenance. A malicious or erroneous fact inside a structurally valid passage can still pass."),
        p("<b>Memory security.</b> The parsed-page cache is process-local and writes only after a successful fetch and parse. The synthetic mutation operates on copies. There is no persistent agent memory. The grading trace stores decisions, source URLs, body hashes, selected passages, and timing. It excludes raw images and raw operator questions."),
        p("4.5 Deployment plan", "sub"),
        p("The demonstrated environment is Windows x64 with Python, CPU-based llama.cpp b6500, and a pinned Qwen3-0.6B Q8_0 GGUF. The installer verifies SHA-256 for both downloads. A loopback server starts for one command and shuts down when it exits. Saved-image mode also uses the existing Python vision runtime, two verified YOLO checkpoints, and the local catalog. The category-only path requires no vision install."),
        p("For container deployment, package the Python workflow and llama.cpp Linux CPU build in a versioned worker image. Mount verified weights and the read-only catalog from outside the container. Run the LLM on loopback inside the worker and permit outbound HTTPS to the USDA reference. Runtime uses no API credentials. If a managed model later requires credentials, inject them from a runtime secret store. Put any retained evaluation JSON in an access-controlled artifact store. Keep image processing and inference on-device to avoid uploading camera frames. On a network outage, leave the attendant the existing manual checkout path."),
        PageBreak(),
        p("Failure Injection and Evaluation", "section"),
        p("6.1 Transient infrastructure failure", "sub"),
        p("Case E11 ran <font face='Courier'>--inject timeout</font>. The injection substitutes a transport function that raises <font face='Courier'>TimeoutError</font> at the USDA HTTPS boundary. The real retry policy ran. The trace recorded two errors, a 250 ms backoff, and the breaker opening for 30 seconds. The response was <font face='Courier'>manual_selection / LOW / reference_unavailable</font> with no citation. This was a handled error at Agent 2's network boundary. A retry budget, circuit breaker and LOW fallback contained it. It is FMA item T1."),
        p("6.2 Silent semantic failure", "sub"),
        p("Case E12 ran <font face='Courier'>--inject wrong-diameter</font>. It substituted 2 inches for 3 inches in a copy of the previously fetched U.S. Fancy sweet pepper size passage. The source URL and passage ID stayed the same. Agent 2 returned yes, and the app emitted <font face='Courier'>check_reference / MEDIUM</font> with a plausible but incorrect quote. It completed normally. The relevance check at the retrieval-to-agent boundary did not independently validate the numeric claim. A separately versioned numeric reference or comparison against verified source text would catch this example. It is FMA item S1."),
        table(
            ["Run", "Recorded behavior", "Evidence"],
            [
                ("E01 baseline", f"USDA HTTP {reference_step['status']}. Agent 2 selected fancy-2.",
                 original_excerpt),
                ("E11 timeout", "Two TimeoutError events. Circuit open. LOW manual selection.",
                 "No citation. The reference boundary returned a handled failure."),
                ("E12 semantic", "Agent 2 selected fancy-2. Shape remained valid.",
                 poisoned_excerpt),
            ],
            [91, 155, 246],
        ),
        Spacer(1, 10),
        p("Evaluation", "sub"),
        p(f"The separate JSON suite defines 12 cases including five adversarial cases. The recorded live run on {data['utc'][:10]} UTC scored {score['task_pass']}/12 on action and routing and {score['evidence_pass']}/12 on evidence. E12 accounts for the single evidence failure. The seven clean retrieval queries scored recall@3 {score['mean_recall_at_3']:.2f} and precision@3 {score['mean_precision_at_3']:.2f}. The evaluation checked all three USDA responses via real HTTPS. E01 ran the local detector on a public image. Other cases used operator-supplied labels or explicitly declared detector fixtures. These results describe a small, scoped suite."),
        p("Sources and evidence", "sub"),
        p("Case definitions are in <font face='Courier'>pa3/eval_cases.json</font> and full traces in <font face='Courier'>docs/evidence/pa3-evaluation.json</font>. External references <link href='https://www.ams.usda.gov/grades-standards/sweet-peppers-grades-and-standards' color='#225443'>USDA sweet peppers</link>, <link href='https://www.ams.usda.gov/grades-standards/peppers-other-sweet-peppers-grades-and-standards' color='#225443'>non-sweet peppers</link> and <link href='https://www.ams.usda.gov/grades-standards/cucumber-grades-and-standards' color='#225443'>cucumbers</link>.", "small"),
        PageBreak(),
        p("Reflection", "section"),
        p("7.1 Comparison with PA2", "sub"),
        p("PA2 checked whether a frame had the required shape, whether a tensor contained finite normalized values, and whether a class-ID mapping matched the model. PA3 has analogous checks on request inputs, the versioned handoff, agent output choices, and citation fields. Matching a schema still leaves a semantic gap at the handoff. A valid category and topic can refer to the wrong rule, and a valid citation can contain a wrong number. It is straightforward to enforce allowed fields. Detecting a wrong interpretation requires independent labels or evidence."),
        p("7.2 Most fragile component", "sub"),
        p("The evidence selector is most fragile because relevance and truth are separate judgments. In E12 the sentence about diameter remained directly relevant after the numeric substitution, so the same selector and citation checks accepted it. Production detection would need an independently maintained reference set for important numeric claims and sampled comparisons of quoted passages with validated source revisions. HTTP success rates and action counts alone would miss this failure."),
        p("7.3 Model replacement test", "sub"),
        p("The local detector, catalog, handoff schema, fetch policy, ranker, and case grader can survive a model replacement. The Qwen chat template and loopback completion adapter would require changes if the new model uses another protocol or tokenizer. Output vocabulary violations would break routing immediately. Subtler drift would appear as a rising abstention rate, more questions routed to the wrong topic, or a tendency to approve loosely related passages. Re-run the labeled cases and track those rates before promoting a model."),
        p("7.4 What to build differently", "sub"),
        p("The initial evidence prompt asked the small model to choose a letter for one of several passages. In the first live run it abstained even on the correct excerpt for the sweet pepper size question. That design assumed a constrained output grammar would also make passage selection reliable. The implemented design ranks passages first and asks one relevance question per excerpt. A future design would go further by verifying selected numeric claims against an independent reference. I would test the relevance prompt and the independent check as separate components early."),
        PageBreak(),
        p("Failure Mode Analysis", "section"),
        p("Appendix excluded from the five-page design record", "small"),
        p("P1 refers to a wrong result that can mislead the attendant. P2 refers to a lost or degraded lookup with a manual path. Security risk reflects whether the failure could be induced deliberately or could cross a trust boundary.", "small"),
        table(
            ["Failure mode", "Type", "Severity", "Detection method", "Blast radius", "Mitigation", "Security risk"],
            [
                ("T1. USDA HTTPS times out twice", "Transient infrastructure", "P2", "Attempt errors, retry and breaker trace", "New uncached lookups in the process",
                 "Retry once, open breaker and return LOW", "Yes. Denial of service can force manual work."),
                ("I1. USDA page layout or URL changes", "Permanent infrastructure", "P2", "HTTP 4xx, missing expected section or a failing source check", "One commodity unless the site template changes",
                 "Return LOW, verify the new source and update the parser", "Yes. Unexpected redirects could change source trust."),
                ("S1. Retrieved numeric limit is wrong", "Reasoning / semantic", "P1", "Independent source-value check or labeled evidence evaluation", "Any answer that repeats the altered passage",
                 "Compare important values against an independent revisioned reference", "Yes. Source poisoning can persist through ranking."),
                ("S2. Detector confidently labels a different item", "Reasoning / semantic", "P1", "Compare attendant observation with the detector label. Run labeled examples.", "Current item lookup",
                 "Use the attendant's explicit observation, abstain on ambiguity and require human verification", "Yes. A crafted input can steer the reference lookup."),
                ("C1. Triage sends an invalid handoff", "Cascading / compositional", "P2", "Check version, category, focus and confidence before retrieval", "Current lookup, before any HTTP fetch",
                 "Validate the schema, halt the run and log the contract violation", "Yes. Unchecked fields could redirect tools."),
                ("C2. A retrieved passage contains model instructions", "Cascading / compositional", "P1", "Adversarial tests, unexpected selection and audit trace review", "Current guidance and any reused cached passage",
                 "Separate data from instructions, constrain choices and keep tools read-only", "Yes. Indirect prompt injection can steer selection."),
            ],
            [80, 76, 49, 74, 64, 85, 64],
            center={2},
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=letter, rightMargin=54, leftMargin=54,
                            topMargin=54, bottomMargin=59)
    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    print(OUTPUT)


if __name__ == "__main__":
    build()
