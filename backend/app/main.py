"""HTTP interface to the detector.

Stateless by design: text arrives, evidence goes back, nothing is written to
disk. Student essays are sensitive documents and there is no reason for this
service to keep them.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .pipeline import analyse

# Long enough for an admissions essay with room to spare. Beyond this the
# request is rejected rather than silently truncated.
MAX_CHARACTERS = 20_000

# Below this there is not enough text for the essay-level signals (rhythm,
# vocabulary breadth) to mean anything.
MIN_CHARACTERS = 100

app = FastAPI(
    title="Verdict",
    description="Sentence-level AI-writing detection with visible evidence.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


class AnalyseRequest(BaseModel):
    text: str = Field(..., description="The essay to analyse")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/about")
def about() -> dict:
    """What this detector is, and where it should not be trusted.

    Served as data so the interface can show the limitations next to the
    results rather than burying them in a README nobody opens.
    """
    return {
        "measured": {
            "auroc": 0.883,
            "auroc_ci": [0.852, 0.913],
            "false_positive_rate": 0.0093,
            "machine_essays_flagged": 0.93,
            "polished_essays_flagged": 0.57,
            "calibration_error": 0.049,
        },
        "fairness": {
            "native_writers_fpr": 0.0057,
            "non_native_writers_fpr": 0.0126,
            "non_native_ci": [0.0061, 0.0258],
            "note": (
                "Detectors of this kind habitually flag writers of English as a "
                "second language. Ours flagged 8.65% of non-native writers before "
                "we removed the features that predicted writer group; it now flags "
                "1.26%, against 0.57% for native writers. The gap is smaller, not "
                "gone."
            ),
        },
        "limitations": [
            "Built for college admissions essays. It misfires on technical and "
            "academic writing, which is uniform for reasons that have nothing to "
            "do with machines.",
            "English only, US school and college-application writing.",
            "Trained against GPT-3 and GPT-4 era text; newer models will differ.",
            "Sentences under eight words are marked uncertain rather than judged.",
            "Evidence for a reader, not a verdict. It should never be the sole "
            "basis for an accusation.",
        ],
        "how_it_works": (
            "Two small language models score how predictable each word is. Those "
            "numbers, plus measurements of sentence rhythm and word choice, are "
            "compared against a reference distribution built from real student "
            "essays. A logistic regression combines them, so every flag can be "
            "traced to the signals that caused it."
        ),
    }


@app.post("/analyse")
def analyse_essay(request: AnalyseRequest) -> dict:
    text = request.text.strip()

    if len(text) < MIN_CHARACTERS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Too short to analyse. The rhythm and vocabulary signals need at "
                f"least {MIN_CHARACTERS} characters; this was {len(text)}."
            ),
        )

    if len(text) > MAX_CHARACTERS:
        raise HTTPException(
            status_code=422,
            detail=f"Too long. Maximum {MAX_CHARACTERS:,} characters, this was {len(text):,}.",
        )

    result = analyse(text)

    return {
        "sentences": [asdict(s) for s in result.sentences],
        "passages": result.flagged_passages,
        "summary": result.summary,
        "truncated": result.truncated,
    }
