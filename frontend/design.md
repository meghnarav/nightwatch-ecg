# Site design

The site is a report on the project, written for a reader with no background in medicine or
computing, with the working model inside it. It should read like a clear academic
report: neutral, precise and understandable.

## Order

1. A thin header with the name and "Not for clinical use".
2. The question, the author, a short abstract, and one real night as the experts and the model marked it.
   This picture is the project in one glance, so nothing comes before it but words.
3. A four-line summary, for people who stop there.
4. Problem, aim, approach, work, findings, the live model, novelty, use in healthcare,
   limits, next steps, sources.

Chapters are listed beside the text on wide screens and above it on narrow ones.

## Color

Color carries meaning or it isn't used.

| Token | Value | Only used for |
| --- | --- | --- |
| `--ink` | `#1b2733` | Text, traces, the experts' marks, rules that open a section or table |
| `--quiet` | `#52606d` | Captions, labels |
| `--rule` | `#cbd3da` | Dividers |
| `--panel` | `#f2f5f7` | Header, the tool's control bar |
| `--action` | `#1d4f73` | Controls, and the proposed model in charts |
| `--paper`, `--grid` | `#fff8f7`, `#f0d3d0` | ECG paper, only behind heart signals |
| `--flag` | `#b3202f` | Apnea, and error messages |
| `--below`, `--gap` | `#bfc8d1`, `#e8ecef` | Scored minutes under the cutoff; minutes without a mark |
| `--caution` | `#fff3c4` | The unreliable-signal notice |

Other methods in charts are gray, so the proposed model is the only one in color.

## Type

Source Sans 3, served with the site.

- Title up to 44 px, chapters 28 px, sections 20 px, reading text 18 px at up to 40 rem wide.
- Captions, labels and the tool are 16 px. Nothing is under 15 px except citation numbers.
- Sentence case. Tabular figures in columns. No monospace for flavor.

## Layout

- Rules separate chapters. No cards, stat tiles, pills, shadows, gradients, icons or
  numbered-step graphics. Only the working tool has a border, because it is a thing to use.
- Text keeps a readable width; figures may run wider.

## Figures

- Every figure shows real data, read from `src/data`. Nothing is drawn by hand or simulated.
- Each has a caption that says what is plotted and what to be careful about.
- AUC scales start at 0.5, the result expected by chance, and say so.

## Words

- Use an academic, neutral tone in plain sentences. Describe the project, the model and the results
  rather than "we", and do not address the reader.
- State findings without comment on their honesty, surprise or importance to the author. No
  rhetorical questions, contractions, asides or conversational headings.
- Prefer the ordinary word where it is equally exact. Neutral does not mean dense.
- Explain a term the first time it is needed, or avoid it. Standard terms (AUC,
  sensitivity, specificity, RR interval, ablation) are used, each defined once in plain words at first use.
  People in the data are "participants". Confidence intervals are in the README.
- State a limit next to the result it limits, not only in the limits chapter.
- Say "could" about healthcare. Never "diagnosis" as something this does, and never "AI-powered".
- Facts from outside the project carry a source.
