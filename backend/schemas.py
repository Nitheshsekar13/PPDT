from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ComparisonStatus = Literal[
    "consistent",
    "possible mismatch",
    "unclear",
    "not provided",
    "trainer review needed",
]


class RecordedCharacter(BaseModel):
    label: str
    age: str = "unknown"
    gender: str = "unknown"
    mood: str = "unknown"
    is_main: bool = False
    note: str = ""


class HandwrittenSheet(BaseModel):
    character_count: int | None = Field(default=None, ge=0)
    character_count_raw: str = "unknown"
    characters: list[RecordedCharacter] = Field(default_factory=list)
    main_character: str = "unknown"
    story_text: str = ""
    uncertain_notes: list[str] = Field(default_factory=list)


class PictureFigure(BaseModel):
    label: str
    position: str
    visibility: Literal["clearly visible", "uncertain"]
    estimated_age: str = "uncertain"
    estimated_gender: str = "uncertain"
    estimated_mood: str = "uncertain"
    evidence: str


class PictureObservation(BaseModel):
    scene_summary: str
    clarity_note: str
    clearly_visible_count: int = Field(ge=0)
    uncertain_count: int = Field(ge=0)
    figures: list[PictureFigure] = Field(default_factory=list)


class ComparisonRow(BaseModel):
    field: str
    candidate_answer: str
    picture_observation: str
    status: ComparisonStatus
    explanation: str


class CharacterComparison(BaseModel):
    summary: str
    rows: list[ComparisonRow] = Field(default_factory=list)


class StoryFeedbackItem(BaseModel):
    area: Literal["Picture relevance", "Situation", "Actions", "Logical sequence", "Outcome"]
    feedback: str
    example_from_story: str = ""
    note: str = ""


class StoryReview(BaseModel):
    summary: str
    items: list[StoryFeedbackItem] = Field(default_factory=list)
    imaginative_additions: list[str] = Field(default_factory=list)


class TranscriptSegment(BaseModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    text: str
    uncertain: bool = False


class PauseInterval(BaseModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=0.0)


class NarrationTranscript(BaseModel):
    has_audio: bool = True
    audio_note: str = ""
    transcription_uncertain: bool = False
    full_text: str = ""
    segments: list[TranscriptSegment] = Field(default_factory=list)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    speech_duration_seconds: float | None = Field(default=None, ge=0.0)
    words_per_minute: float | None = Field(default=None, ge=0.0)
    wpm_denominator_note: str = ""
    pauses: list[PauseInterval] = Field(default_factory=list)


class NarrationComparisonItem(BaseModel):
    type: Literal["match", "omission", "addition", "contradiction"]
    written_point: str
    spoken_point: str
    timestamp_seconds: float | None = Field(default=None, ge=0.0)
    explanation: str


class NarrationComparison(BaseModel):
    summary: str
    items: list[NarrationComparisonItem] = Field(default_factory=list)


class VisualObservationItem(BaseModel):
    timestamp_seconds: float = Field(ge=0.0)
    observation: str


class VisualObservations(BaseModel):
    disclaimer: str = (
        "Sampled-frame review only: observations come from a few still frames and cannot "
        "establish continuous movement. No inference is made about honesty, personality, "
        "confidence, nervousness, or SSB suitability."
    )
    sampled_timestamps_seconds: list[float] = Field(default_factory=list)
    items: list[VisualObservationItem] = Field(default_factory=list)


class ImprovementSuggestion(BaseModel):
    title: str
    suggestion: str
    evidence: str


class AnalysisResponse(BaseModel):
    notices: list[str] = Field(default_factory=list)
    character_comparison: CharacterComparison | None = None
    handwritten_sheet: HandwrittenSheet | None = None
    picture_observation: PictureObservation | None = None
    story_review: StoryReview | None = None
    narration_transcript: NarrationTranscript | None = None
    narration_comparison: NarrationComparison | None = None
    visual_observations: VisualObservations | None = None
    improvement_suggestions: list[ImprovementSuggestion] = Field(default_factory=list)
