/* What this detector gets wrong, on the page rather than in a README.
 *
 * The brief asks whether we noticed our detector flagging writers of English as
 * a second language. We did, we measured it, and it is printed next to the
 * results — a fairness caveat that only exists in documentation is a fairness
 * caveat nobody reads.
 */

export default function Limitations({ about }) {
  if (!about) return null;

  const { measured, fairness } = about;

  return (
    <footer className="limitations">
      <h2 className="limitations-title">What this detector gets wrong</h2>

      <div className="limitations-grid">
        <section>
          <h3 className="limitation-heading">Measured on held-out essays</h3>
          <Row label="Essays flagged, machine-written" value={percent(measured.machine_essays_flagged)} />
          <Row label="Essays flagged, machine-polished" value={percent(measured.polished_essays_flagged)} />
          <Row label="Sentences wrongly flagged" value={percent(measured.false_positive_rate, 2)} />
          <Row label="Ranking accuracy (AUROC)" value={measured.auroc.toFixed(3)} />
        </section>

        <section>
          <h3 className="limitation-heading">Who it flags unfairly</h3>
          <Row label="Native English writers" value={percent(fairness.native_writers_fpr, 2)} />
          <Row label="Second-language writers" value={percent(fairness.non_native_writers_fpr, 2)} />
          <p className="limitation-body" style={{ marginTop: "0.7rem" }}>
            {fairness.note}
          </p>
        </section>

        <section>
          <h3 className="limitation-heading">Where not to trust it</h3>
          <ul className="limitation-body" style={{ paddingLeft: "1.1rem", margin: 0 }}>
            {about.limitations.map((line) => (
              <li key={line} style={{ marginBottom: "0.45rem" }}>{line}</li>
            ))}
          </ul>
        </section>

        <section>
          <h3 className="limitation-heading">How it decides</h3>
          <p className="limitation-body">{about.how_it_works}</p>
        </section>
      </div>
    </footer>
  );
}

function Row({ label, value }) {
  return (
    <div className="measured-row">
      <span>{label}</span>
      <span>{value}</span>
    </div>
  );
}

function percent(value, places = 0) {
  return `${(value * 100).toFixed(places)}%`;
}
