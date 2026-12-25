from __future__ import annotations

from datetime import datetime

from fpdf import FPDF

from schemas import AnalysisResponse

_UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "--",
    "\u2026": "...",
    "\u2022": "-",
    "\u00a0": " ",
    "\u00f7": "/",
    "\u00d7": "x",
    "\u2192": "->",
}


def _safe(value: object) -> str:
    text = "" if value is None else str(value)
    for src, dst in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class _ReportPDF(FPDF):
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.cell(0, 6, "PP&DT Analysis Report", align="R", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            8,
            f"Provisional review aid only - Page {self.page_no()}/{{nb}}",
            align="C",
        )

    def section_title(self, title: str) -> None:
        self.ln(4)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(20, 50, 100)
        self.set_fill_color(235, 242, 252)
        self.cell(0, 8, _safe(title), fill=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)
        self.set_text_color(30, 30, 30)
        self.set_font("Helvetica", "", 10)

    def body_text(self, text: str, *, bold: bool = False, size: int = 10, color: tuple[int, int, int] = (30, 30, 30)) -> None:
        self.set_font("Helvetica", "B" if bold else "", size)
        self.set_text_color(*color)
        self.multi_cell(0, 5.2, _safe(text), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(30, 30, 30)
        self.set_font("Helvetica", "", 10)

    def simple_table(self, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None) -> None:
        if not rows:
            return
        usable = self.epw
        if col_widths is None:
            col_widths = [usable / len(headers)] * len(headers)
        else:
            total = sum(col_widths)
            col_widths = [w * usable / total for w in col_widths]

        self.set_font("Helvetica", "B", 8.5)
        self.set_fill_color(240, 243, 248)
        with self.table(
            col_widths=col_widths,
            line_height=5.0,
            padding=1.8,
            borders_layout="HORIZONTAL_LINES",
            text_align="LEFT",
        ) as table:
            header_row = table.row()
            for h in headers:
                header_row.cell(_safe(h))
            self.set_font("Helvetica", "", 8.5)
            for r in rows:
                data_row = table.row()
                for val in r:
                    data_row.cell(_safe(val))
        self.ln(2)


def generate_pdf_report(res: AnalysisResponse) -> bytes:
    """Build a downloadable PDF report from an AnalysisResponse."""
    pdf = _ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(14, 14, 14)
    pdf.add_page()

    # Title banner
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(20, 50, 100)
    pdf.cell(0, 10, "PP&DT Analysis Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 100, 100)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf.cell(
        0,
        5,
        f"Generated: {timestamp} | Post-session provisional review aid (no official score)",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)
    pdf.set_draw_color(200, 210, 225)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)

    # Processing notices
    if res.notices:
        pdf.section_title("Processing Notices")
        for notice in res.notices:
            pdf.body_text(f"- {notice}", size=9, color=(130, 80, 0))

    # 1. Character Identification Comparison
    pdf.section_title("1. Character Identification Comparison")
    if res.character_comparison:
        pdf.body_text(res.character_comparison.summary)
        pdf.ln(1)
        if res.character_comparison.rows:
            pdf.simple_table(
                ["Field", "Candidate", "Picture Obs.", "Status", "Explanation"],
                [
                    [r.field, r.candidate_answer, r.picture_observation, r.status, r.explanation]
                    for r in res.character_comparison.rows
                ],
                col_widths=[16, 18, 20, 18, 28],
            )
    else:
        pdf.body_text("Character comparison unavailable.", color=(110, 110, 110))

    # 2. Extracted Handwritten Story
    pdf.section_title("2. Extracted Handwritten Story (Read-Only)")
    if res.handwritten_sheet:
        sh = res.handwritten_sheet
        count_display = sh.character_count if sh.character_count is not None else sh.character_count_raw
        pdf.body_text(f"Recorded character count: {count_display}   |   Main character: {sh.main_character}", bold=True, size=9.5)
        pdf.ln(1)
        if sh.characters:
            pdf.simple_table(
                ["Label", "Age", "Gender", "Mood", "Main", "Note"],
                [
                    [c.label, c.age, c.gender, c.mood, "Yes" if c.is_main else "No", c.note]
                    for c in sh.characters
                ],
                col_widths=[16, 12, 14, 16, 10, 32],
            )
        pdf.body_text("Extracted story text:", bold=True, size=9.5)
        pdf.body_text(sh.story_text or "(empty)", size=9.5)
        if sh.uncertain_notes:
            pdf.ln(1)
            pdf.body_text("Uncertain handwriting notes: " + " | ".join(sh.uncertain_notes), size=8.5, color=(100, 100, 100))
    else:
        pdf.body_text("Handwritten sheet extraction unavailable.", color=(110, 110, 110))

    # 3. Independent Picture Observation
    pdf.section_title("3. Independent Picture Observation")
    if res.picture_observation:
        obs = res.picture_observation
        pdf.body_text(obs.scene_summary)
        pdf.body_text(f"Clarity: {obs.clarity_note}", size=9, color=(90, 90, 90))
        pdf.body_text(
            f"Clearly visible figures: {obs.clearly_visible_count}   |   Uncertain figures: {obs.uncertain_count}",
            bold=True,
            size=9.5,
        )
        pdf.ln(1)
        if obs.figures:
            pdf.simple_table(
                ["Figure", "Position", "Visibility", "Age / Gender / Mood", "Evidence"],
                [
                    [
                        f.label,
                        f.position,
                        f.visibility,
                        f"{f.estimated_age} / {f.estimated_gender} / {f.estimated_mood}",
                        f.evidence,
                    ]
                    for f in obs.figures
                ],
                col_widths=[14, 16, 16, 26, 28],
            )
    else:
        pdf.body_text("Picture observation unavailable.", color=(110, 110, 110))

    # 4. Written Story Review
    pdf.section_title("4. Written Story Review")
    if res.story_review:
        pdf.body_text(res.story_review.summary)
        pdf.ln(1)
        for item in res.story_review.items:
            pdf.body_text(item.area, bold=True, size=9.5, color=(20, 50, 100))
            pdf.body_text(item.feedback, size=9.5)
            if item.example_from_story:
                pdf.body_text(f'Example: "{item.example_from_story}"', size=8.5, color=(80, 80, 80))
            if item.note:
                pdf.body_text(f"Note: {item.note}", size=8.5, color=(80, 80, 80))
            pdf.ln(1)
        if res.story_review.imaginative_additions:
            pdf.body_text(
                "Imaginative additions: " + ", ".join(res.story_review.imaginative_additions),
                size=9,
                color=(80, 80, 80),
            )
    else:
        pdf.body_text("Story review unavailable.", color=(110, 110, 110))

    # 5. Narration Transcript & Delivery Metrics
    pdf.section_title("5. Narration Transcript & Delivery Metrics")
    if res.narration_transcript:
        tr = res.narration_transcript
        if tr.audio_note:
            pdf.body_text(tr.audio_note, size=9, color=(90, 90, 90))
        if tr.transcription_uncertain:
            pdf.body_text("Note: Some segments of the transcript may be uncertain.", size=9, color=(130, 80, 0))
        dur = f"{tr.duration_seconds:.1f}s" if tr.duration_seconds is not None else "N/A"
        sdur = f"{tr.speech_duration_seconds:.1f}s" if tr.speech_duration_seconds is not None else "N/A"
        wpm = f"{tr.words_per_minute:.1f}" if tr.words_per_minute is not None else "N/A"
        pdf.body_text(f"Video duration: {dur}   |   Speech duration: {sdur}   |   WPM: {wpm}", bold=True, size=9.5)
        if tr.wpm_denominator_note:
            pdf.body_text(tr.wpm_denominator_note, size=8.5, color=(100, 100, 100))
        if tr.full_text:
            pdf.ln(1)
            pdf.body_text("Full transcript:", bold=True, size=9.5)
            pdf.body_text(tr.full_text, size=9.5)
        if tr.segments:
            pdf.ln(1)
            pdf.simple_table(
                ["Start (s)", "End (s)", "Uncertain", "Transcript"],
                [
                    [f"{s.start_seconds:.2f}", f"{s.end_seconds:.2f}", "Yes" if s.uncertain else "No", s.text]
                    for s in tr.segments
                ],
                col_widths=[14, 14, 14, 58],
            )
        if tr.pauses:
            pdf.body_text("Notable pauses:", bold=True, size=9.5)
            pdf.simple_table(
                ["Start (s)", "End (s)", "Duration (s)"],
                [
                    [f"{p.start_seconds:.2f}", f"{p.end_seconds:.2f}", f"{p.duration_seconds:.2f}"]
                    for p in tr.pauses
                ],
            )
    else:
        pdf.body_text("Narration transcript unavailable.", color=(110, 110, 110))

    # 6. Written Story vs Spoken Narration
    pdf.section_title("6. Written Story vs Spoken Narration")
    if res.narration_comparison:
        pdf.body_text(res.narration_comparison.summary)
        pdf.ln(1)
        if res.narration_comparison.items:
            pdf.simple_table(
                ["Type", "Written", "Spoken", "Time (s)", "Explanation"],
                [
                    [
                        i.type,
                        i.written_point,
                        i.spoken_point,
                        f"{i.timestamp_seconds:.1f}" if i.timestamp_seconds is not None else "-",
                        i.explanation,
                    ]
                    for i in res.narration_comparison.items
                ],
                col_widths=[14, 22, 22, 12, 30],
            )
    else:
        pdf.body_text("Story-vs-narration comparison unavailable.", color=(110, 110, 110))

    # 7. Sampled Video-Frame Observations
    pdf.section_title("7. Sampled Video-Frame Observations")
    if res.visual_observations:
        vo = res.visual_observations
        pdf.body_text(vo.disclaimer, size=8.5, color=(90, 90, 90))
        pdf.ln(1)
        if vo.items:
            pdf.simple_table(
                ["Timestamp (s)", "Observation"],
                [[f"{i.timestamp_seconds:.1f}", i.observation] for i in vo.items],
                col_widths=[20, 80],
            )
        else:
            pdf.body_text("No sampled-frame observations returned.", color=(110, 110, 110))
    else:
        pdf.body_text("Sampled-frame review unavailable.", color=(110, 110, 110))

    # 8. Practical Improvement Suggestions
    pdf.section_title("8. Practical Improvement Suggestions")
    if res.improvement_suggestions:
        for idx, sug in enumerate(res.improvement_suggestions, start=1):
            pdf.body_text(f"{idx}. {sug.title}", bold=True, size=9.5, color=(20, 50, 100))
            pdf.body_text(sug.suggestion, size=9.5)
            pdf.body_text(f"Evidence: {sug.evidence}", size=8.5, color=(80, 80, 80))
            pdf.ln(1)
    else:
        pdf.body_text("Improvement suggestions unavailable.", color=(110, 110, 110))

    return bytes(pdf.output())
