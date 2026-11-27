import io
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

RULE_GUIDANCE = {'B104': ('The service may listen on all network interfaces.',
          'Check whether network access is intentional and which clients can actually reach the '
          'service.',
          'Use loopback for a local-only app. Where network access is required, restrict it to the '
          'intended interfaces and clients.',
          'Verify the actual listening address and permitted network access. Review together with B201 '
          'when both appear.'),
 'B105': ('A string literal may contain a credential or secret.',
          'Check how the value is used and whether a blank value is rejected before authentication.',
          'Move active credentials to managed configuration, require a value at startup, and rotate any '
          'exposed credential.',
          'Check that missing or blank configuration is rejected and valid configuration works.'),
 'B201': ('Flask debug mode may be enabled.',
          'Check the startup command, configuration and environment for the deployed app.',
          'Disable debug mode outside local development and use a production WSGI server for '
          'deployment.',
          'Check that the deployed process has debug disabled and errors return generic pages.'),
 'B608': ('The scanner found SQL assembled as a string.',
          'Trace whether request data or another untrusted value enters the SQL text. Constant '
          'fragments can be safe.',
          'Bind SQL values with query parameters. Choose dynamic table names, columns or sort '
          'directions from a fixed allowlist.',
          'Test that input containing apostrophes is handled as a literal value and unsupported '
          'identifiers are rejected.')}

FALLBACK_GUIDANCE = ('Bandit flagged a pattern that needs context.',
 'Review the referenced source and the documentation for this Bandit rule.',
 'Choose a fix after confirming the behaviour and its impact.',
 'Test the corrected behaviour and run Bandit again.')

def render_pdf(report):
    output = io.BytesIO()
    styles = getSampleStyleSheet()
    styles["Heading2"].textColor = colors.HexColor("#305445")
    story = []

    def add(text, style="BodyText"):
        story.append(Paragraph(escape(str(text)), styles[style]))

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 36, f"Page {doc.page}")

    add("Source Review", "Title")
    add(report["target"], "Heading2")
    add(f"Bandit {report['bandit_version'] or 'unavailable'} | Runtime {report['runtime_seconds']} s")
    add(f"Authorship model: {report['model']['name']}. Findings require manual verification.")
    outcomes = report["scan_status_counts"]
    add(f"Files attempted: {report['files_attempted']} | Excluded: {report['files_excluded']} | "
        f"Completed: {outcomes.get('completed', 0)} | Partial: {outcomes.get('partial', 0)} | "
        f"Failed: {outcomes.get('failed', 0)} | Findings: {report['bandit_findings']}")
    order = {path: index for index, path in enumerate(report["review_queue_ai_assisted"])}
    files = sorted(report["files"], key=lambda file: (order.get(file["path"], len(order)), file["path"]))
    for file in files:
        scan = file["scan"]
        add(file["path"], "Heading2")
        score = file["ai_score"]
        authorship = file["classification"]
        if score is not None:
            authorship += f" | AI score {score:.1%}"
        add(f"Scan: {scan['status']} | Authorship estimate: {authorship}")
        if scan["status"] != "completed":
            add("Review the scan diagnostics in the browser. Coverage is incomplete for this file.")
        if not scan["findings"] and scan["status"] == "completed":
            add("Bandit reported zero findings for this file.")
        for finding in scan["findings"]:
            cwe = f" | CWE-{finding['cwe']}" if finding.get("cwe") else ""
            add(f"{finding['rule']} | Line {finding.get('line') or 'unknown'}{cwe}", "Heading3")
            add(f"Severity: {finding['severity']} | Confidence: {finding['confidence']} | Needs review")
            guidance = RULE_GUIDANCE.get(finding["rule"], FALLBACK_GUIDANCE)
            for label, message in zip(("Meaning", "Check", "Possible fix", "Verify"), guidance):
                add(f"{label}: {message}")

    if report["excluded"]:
        add("Excluded files", "Heading2")
        for item in report["excluded"]:
            add(f"{item['path']} | {item['reason']}")

    SimpleDocTemplate(output, title="Source Review Report", author="Source Review").build(
        story, onFirstPage=footer, onLaterPages=footer
    )
    return output.getvalue()
