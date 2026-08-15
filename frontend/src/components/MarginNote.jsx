/* The margin note: why this sentence carries the mark it does.
 *
 * The brief's requirement is that a reader can argue with a flag. So each
 * signal is named in English, given a direction, and shown as a deviation from
 * how students actually write — not as a coefficient, and never as a single
 * percentage.
 */

const VERDICT_TEXT = {
  likely_machine: "Marked",
  leaning_machine: "Leaning machine",
  uncertain: "Queried",
  likely_human: "Unmarked",
};

/* The gloss for each band states what the score was measured to mean on the
   held-out split, rather than a vague hedge. */
const VERDICT_GLOSS = {
  likely_machine: "reads as machine-written",
  leaning_machine: "sentences scoring this high are machine-written about four times in five",
  uncertain: "not enough to say either way",
  likely_human: "reads as the writer's own",
};

export default function MarginNote({ sentence, index }) {
  if (!sentence) {
    return (
      <aside className="margin">
        <p className="margin-empty">
          Choose a sentence — in the text or on the rail — to see what the
          detector noticed about it.
        </p>
      </aside>
    );
  }

  const band = sentence.band;

  return (
    <aside className="margin" aria-live="polite">
      <div className="margin-card">
        <p className={`margin-verdict ${band === "likely_machine" ? "is-marked" : ""} ${band === "leaning_machine" ? "is-leaning" : ""} ${band === "uncertain" ? "is-queried" : ""}`}>
          {VERDICT_TEXT[band]} · sentence {index + 1}
        </p>
        <p className="margin-confidence">{VERDICT_GLOSS[band]}</p>

        <blockquote className="margin-quote">{sentence.text}</blockquote>

        {!sentence.reliable && (
          <p className="evidence-note" style={{ marginTop: 0, borderTop: "none", paddingTop: 0 }}>
            Under eight words. The rhythm and vocabulary signals need more text
            than this to mean anything, so the detector does not judge it.
          </p>
        )}

        {sentence.evidence.length > 0 && (
          <>
            <p className="evidence-heading">What the detector noticed</p>
            {sentence.evidence.map((item) => (
              <div className="evidence-item" key={item.signal}>
                <p className="evidence-reading">{item.reading}</p>
                <Deviation z={item.z_score} />
              </div>
            ))}
            <p className="evidence-note">
              Each measurement is compared against a reference built from real
              student essays. σ is how far this sentence sits from that.
            </p>
          </>
        )}

        {band === "likely_human" && sentence.evidence.length === 0 && (
          <p className="evidence-note" style={{ borderTop: "none", paddingTop: 0, marginTop: 0 }}>
            Nothing here stood out from ordinary student writing.
          </p>
        )}
      </div>
    </aside>
  );
}

function Deviation({ z }) {
  /* Bar grows from a centre line: right of centre is more machine-like than
     typical, left is less. Clamped at 3σ, beyond which the exact figure stops
     carrying useful meaning. */
  const magnitude = Math.min(Math.abs(z), 3) / 3;
  const width = magnitude * 50;

  return (
    <div className="deviation" role="img" aria-label={`${z.toFixed(1)} standard deviations from typical`}>
      <span
        className="deviation-bar"
        style={z >= 0
          ? { left: "50%", width: `${width}%` }
          : { right: "50%", width: `${width}%` }}
      />
    </div>
  );
}
