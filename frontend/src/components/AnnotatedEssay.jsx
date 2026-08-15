/* The essay, marked in place.
 *
 * Highlighting sits on the sentence inside the text rather than in a separate
 * report, because the reader's question is "which part of this" — and an
 * answer that makes them cross-reference a list is a worse answer.
 */

export default function AnnotatedEssay({ sentences, activeIndex, onSelect }) {
  return (
    <article className="manuscript">
      {sentences.map((sentence, index) => (
        <span key={index}>
          <span
            className={[
              "sentence",
              sentence.band === "likely_machine" && "is-marked",
              sentence.band === "leaning_machine" && "is-leaning",
              sentence.band === "uncertain" && "is-queried",
              index === activeIndex && "is-active",
            ].filter(Boolean).join(" ")}
            onClick={() => onSelect(index)}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onSelect(index);
              }
            }}
            role="button"
            tabIndex={0}
            id={`sentence-${index}`}
          >
            {sentence.text}
          </span>{" "}
        </span>
      ))}
    </article>
  );
}
