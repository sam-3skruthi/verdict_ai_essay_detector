/* The rail: the whole essay's shape in one column, and its table of contents.
 *
 * One tick per sentence, in order. Bar length is the score, so an essay's
 * profile is legible before reading a word — a run of long plum bars is a
 * polished paragraph. Clicking a tick selects that sentence.
 */

export default function MarginRail({ sentences, activeIndex, onSelect }) {
  return (
    <nav className="rail" aria-label="Sentence overview">
      <p className="rail-caption">Shape</p>
      {sentences.map((sentence, index) => (
        <button
          key={index}
          type="button"
          className={[
            "rail-tick",
            sentence.band === "likely_machine" && "is-marked",
            sentence.band === "leaning_machine" && "is-leaning",
            sentence.band === "uncertain" && "is-queried",
            index === activeIndex && "is-active",
          ].filter(Boolean).join(" ")}
          onClick={() => onSelect(index)}
          aria-label={`Sentence ${index + 1}: ${label(sentence.band)}`}
          aria-current={index === activeIndex}
        >
          <span
            className="rail-bar"
            /* Floor at 18% so every sentence stays clickable. */
            style={{ width: `${Math.max(18, sentence.probability * 100)}%` }}
          />
        </button>
      ))}
    </nav>
  );
}

function label(band) {
  if (band === "likely_machine") return "marked";
  if (band === "leaning_machine") return "leaning machine";
  if (band === "uncertain") return "queried";
  return "unmarked";
}
