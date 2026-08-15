import { useEffect, useState } from "react";

import AnnotatedEssay from "./components/AnnotatedEssay.jsx";
import Limitations from "./components/Limitations.jsx";
import MarginNote from "./components/MarginNote.jsx";
import MarginRail from "./components/MarginRail.jsx";
import { about as fetchAbout, analyse } from "./api.js";

const MIN_CHARACTERS = 100;

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [active, setActive] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [about, setAbout] = useState(null);

  useEffect(() => {
    fetchAbout().then(setAbout).catch(() => setAbout(null));
  }, []);

  async function run() {
    setBusy(true);
    setError(null);
    setActive(null);
    try {
      setResult(await analyse(text));
    } catch (problem) {
      setError(problem.message);
      setResult(null);
    } finally {
      setBusy(false);
    }
  }

  function select(index) {
    setActive(index);
    document.getElementById(`sentence-${index}`)?.scrollIntoView({
      block: "center",
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth",
    });
  }

  return (
    <>
      <header className="masthead">
        <div className="masthead-inner">
          <h1 className="wordmark">Verdict</h1>
          <p className="tagline">where a machine touched the page</p>
          {result && (
            <button
              type="button"
              className="link-button masthead-spacer"
              onClick={() => { setResult(null); setActive(null); }}
            >
              New essay
            </button>
          )}
        </div>
      </header>

      <main className="page">
        {!result ? (
          <section className="compose">
            <p className="compose-lede">
              Paste an admissions essay. The detector marks the sentences that
              read as machine-written, and shows what made it think so.
            </p>
            <p className="compose-note">
              It reports passages, not a percentage — a single number gives a
              reader nothing to act on and nothing to argue with.
            </p>

            <textarea
              className="essay-input"
              value={text}
              onChange={(event) => setText(event.target.value)}
              placeholder="The morning I found my grandmother's recipe box…"
              spellCheck="false"
              aria-label="Essay text"
            />

            <div className="compose-actions">
              <button
                type="button"
                className="button"
                onClick={run}
                disabled={busy || text.trim().length < MIN_CHARACTERS}
              >
                {busy ? "Reading…" : "Read the essay"}
              </button>
              <span className="char-count">
                {text.trim().length < MIN_CHARACTERS
                  ? `${MIN_CHARACTERS - text.trim().length} more characters needed`
                  : `${text.trim().length.toLocaleString()} characters`}
              </span>
            </div>

            {error && <p className="notice">{error}</p>}
          </section>
        ) : (
          <section>
            <Tally summary={result.summary} passages={result.passages} />

            {result.truncated && (
              <p className="notice">
                Only the first part of this essay was read. The scoring model
                stops at 1,024 tokens, and the rest was left unexamined rather
                than guessed at.
              </p>
            )}

            <div className="reading">
              <MarginRail
                sentences={result.sentences}
                activeIndex={active}
                onSelect={select}
              />
              <AnnotatedEssay
                sentences={result.sentences}
                activeIndex={active}
                onSelect={select}
              />
              <MarginNote
                sentence={active === null ? null : result.sentences[active]}
                index={active ?? 0}
              />
            </div>
          </section>
        )}
      </main>

      <Limitations about={about} />
    </>
  );
}

function Tally({ summary, passages }) {
  /* Counts, not a percentage. "Two passages, 6 of 31 sentences" is something a
     reader can go and look at; "73% AI" is not. */
  return (
    <div className="tally">
      <div className="tally-item is-marked">
        <span className="tally-figure">{passages.length}</span>
        <span className="tally-label">
          {passages.length === 1 ? "passage marked" : "passages marked"}
        </span>
      </div>
      <div className="tally-item is-marked">
        <span className="tally-figure">{summary.n_flagged}</span>
        <span className="tally-label">of {summary.n_sentences} sentences</span>
      </div>
      <div className="tally-item is-marked">
        <span className="tally-figure">{summary.n_leaning ?? 0}</span>
        <span className="tally-label">leaning machine</span>
      </div>
      <div className="tally-item">
        <span className="tally-figure">{summary.n_uncertain}</span>
        <span className="tally-label">too close to call</span>
      </div>
    </div>
  );
}
