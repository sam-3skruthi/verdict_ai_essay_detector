/* Demo entry point: the real interface driven by a stored analysis, so the app
   can be seen and reviewed without running the scoring models. */
import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import AnnotatedEssay from "./components/AnnotatedEssay.jsx";
import Limitations from "./components/Limitations.jsx";
import MarginNote from "./components/MarginNote.jsx";
import MarginRail from "./components/MarginRail.jsx";
import fixture from "./fixture.json";
import "./styles.css";

const ABOUT = {
  measured: { auroc: 0.955, auroc_ci: [0.917, 0.982], false_positive_rate: 0.0093,
    machine_essays_flagged: 0.8, polished_essays_flagged: 0.7, calibration_error: 0.049 },
  fairness: { native_writers_fpr: 0.0, non_native_writers_fpr: 0.0108,
    note: "Detectors of this kind habitually flag writers of English as a second language. Ours flagged 8.65% of non-native writers before we removed the three features that predicted writer group; it now flags 1.08%, against 0.00% for native writers. The gap is smaller, not gone." },
  limitations: [
    "Built for college admissions essays. On technical writing it produced 2.61% false positives against 0.00% on student essays.",
    "English only, US school and college-application writing.",
    "Trained against GPT-3 and GPT-4 era text; newer models will differ.",
    "Sentences under eight words are marked uncertain rather than judged.",
    "Evidence for a reader, not a verdict. It should never be the sole basis for an accusation.",
  ],
  how_it_works: "Two small language models score how predictable each word is. Those numbers, plus measurements of sentence rhythm and word choice, are compared against a reference distribution built from real student essays. A logistic regression combines them, so every flag can be traced to the signals that caused it.",
};

function Demo() {
  const [active, setActive] = useState(2);
  const r = fixture;
  return (
    <>
      <header className="masthead">
        <div className="masthead-inner">
          <h1 className="wordmark">Verdict</h1>
          <p className="tagline">where a machine touched the page</p>
          <button className="link-button masthead-spacer">New essay</button>
        </div>
      </header>
      <main className="page">
        <div className="tally">
          <div className="tally-item is-marked">
            <span className="tally-figure">{r.passages.length}</span>
            <span className="tally-label">passages marked</span>
          </div>
          <div className="tally-item is-marked">
            <span className="tally-figure">{r.summary.n_flagged}</span>
            <span className="tally-label">of {r.summary.n_sentences} sentences</span>
          </div>
          <div className="tally-item">
            <span className="tally-figure">{r.summary.n_uncertain}</span>
            <span className="tally-label">too close to call</span>
          </div>
        </div>
        <div className="reading">
          <MarginRail sentences={r.sentences} activeIndex={active} onSelect={setActive} />
          <AnnotatedEssay sentences={r.sentences} activeIndex={active} onSelect={setActive} />
          <MarginNote sentence={r.sentences[active]} index={active} />
        </div>
      </main>
      <Limitations about={ABOUT} />
    </>
  );
}

createRoot(document.getElementById("root")).render(<React.StrictMode><Demo /></React.StrictMode>);
