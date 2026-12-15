"""
report.py — downloadable PDF case report (plan section 12).

    from src.report import build_pdf
    pdf_bytes = build_pdf(result)      # result = the JSON api.py sends to the frontend
"""
import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.graphics.shapes import Drawing, Rect, Line, String
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle)

VCOL = {"GENUINE": colors.HexColor("#1f9d74"),
        "SUSPICIOUS": colors.HexColor("#d9472b"),
        "INCONCLUSIVE": colors.HexColor("#c98a10")}
MARK = {"pass": "PASS", "flag": "FLAG", "info": "INFO"}


def _timeline_drawing(result, width=170 * mm, height=45 * mm):
    d = Drawing(width, height)
    pad_l, pad_b = 22, 14
    w, h = width - pad_l - 4, height - pad_b - 6
    dur = result["file"].get("duration") or (result["timeline"][-1]["end"] if result["timeline"] else 1)
    x = lambda t: pad_l + w * t / max(dur, 1e-6)
    y = lambda p: pad_b + h * p
    d.add(Rect(pad_l, pad_b, w, h, fillColor=colors.HexColor("#f4f2ee"), strokeColor=None))
    for s in result["segments"]:
        d.add(Rect(x(s["start"]), pad_b, x(s["end"]) - x(s["start"]), h,
                   fillColor=colors.HexColor("#fbd5cc"), strokeColor=None))
    flag = result.get("thresholds", {}).get("flag", 0.5)
    d.add(Line(pad_l, y(flag), pad_l + w, y(flag), strokeColor=colors.HexColor("#d9472b"),
               strokeDashArray=[3, 2], strokeWidth=0.7))
    for wdw in result["timeline"]:
        sc = wdw["score"]
        if sc is None:
            continue
        mid = (wdw["start"] + wdw["end"]) / 2
        bw = max(2, w * 0.5 / max(dur, 1e-6) - 1)
        c = VCOL["SUSPICIOUS"] if sc > flag else colors.HexColor("#5b6b8c")
        d.add(Rect(x(mid) - bw / 2, pad_b, bw, h * sc, fillColor=c, strokeColor=None))
    for q in (0, 0.5, 1):
        d.add(String(2, y(q) - 3, f"{q:.1f}", fontSize=7, fillColor=colors.grey))
    for i in range(5):
        t = dur * i / 4
        d.add(String(x(t) - 6, 2, f"{t:.1f}s", fontSize=7, fillColor=colors.grey))
    return d


def build_pdf(result):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title="Deepfake voice analysis report")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10.5, leading=14)
    small = ParagraphStyle("s", parent=body, fontSize=9, leading=12, textColor=colors.HexColor("#555555"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=4)
    v = result["verdict"]
    f = result["file"]

    story = [
        Paragraph("Deepfake voice analysis — case report", ss["Title"]),
        Paragraph(f"Generated {datetime.now():%d %b %Y, %H:%M} · Report ID {result.get('id', '-')}", small),
        Spacer(1, 8),
        Paragraph(f'<font color="#{VCOL[v].hexval()[2:]}" size="20"><b>{v}</b></font>', body),
        Spacer(1, 4),
        Paragraph(result["reason"], body),
        Paragraph(f"<b>Likely root cause:</b> {result['root_cause']['label']}. {result['root_cause']['explanation']}", body),
        Paragraph(f"<b>Peak synthetic likelihood:</b> {result['fake_probability']:.0%} (average over the clip {result.get('mean_probability', 0):.0%})", body),
    ]

    story += [Paragraph("Recording", h2)]
    facts = [["File", f.get("name", "-")], ["Original", f.get("original", "-")],
             ["Analysed as", f.get("converted", "WAV, 16 kHz, mono")],
             ["Length", f"{f.get('duration', 0):.1f} s"],
             ["Windows scored", str(sum(1 for w in result["timeline"] if w["score"] is not None))]]
    t = Table(facts, colWidths=[40 * mm, 130 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9.5),
                           ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#555555")),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)

    story += [Paragraph("Second by second", h2), _timeline_drawing(result)]
    if result["segments"]:
        segs = "; ".join(f"{s['start']:.1f}–{s['end']:.1f} s (peak {s['peak']:.0%})" for s in result["segments"])
        story.append(Paragraph(f"<b>Suspicious sections:</b> {segs}. Timestamps are accurate to about ±0.5 s.", body))
    else:
        story.append(Paragraph("No section crossed the suspicious line (dashed).", body))

    story.append(Paragraph("Tests run", h2))
    rows = [["", "Test", "Result"]]
    for tt in result["tests"]:
        rows.append([MARK.get(tt["status"], ""), tt["name"], Paragraph(tt["detail"], small)])
    tbl = Table(rows, colWidths=[14 * mm, 38 * mm, 118 * mm], repeatRows=1)
    style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#dddddd")),
             ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#555555"))]
    for i, tt in enumerate(result["tests"], start=1):
        c = {"flag": VCOL["SUSPICIOUS"], "pass": VCOL["GENUINE"]}.get(tt["status"], colors.grey)
        style.append(("TEXTCOLOR", (0, i), (0, i), c))
    tbl.setStyle(TableStyle(style))
    story.append(tbl)
    story.append(Paragraph("The ML classifier decides the verdict; the other tests explain it.", small))

    story += [Paragraph("Limitations", h2), Paragraph(
        "This is an estimate, not proof. Timestamps are accurate to about half a second. Edits shorter "
        "than half a second, heavy background music or noise, non-English speech and voices from AI "
        "generators the model has not seen can all lead to wrong results. The uploaded audio was deleted "
        "after analysis. For anything important, verify through another channel.", body)]

    m = result.get("model", {})
    if m:
        story.append(Paragraph(
            f"Model: {m.get('model', '')}. Trained on {m.get('dataset', '')}. "
            f"scikit-learn {m.get('sklearn_version', '')}.", small))
    doc.build(story)
    return buf.getvalue()
