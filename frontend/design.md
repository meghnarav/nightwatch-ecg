# Dashboard design

The page is laid out like the report a sleep lab hands over: what was recorded, what was
found, the evidence, then how to read it. It should feel like an instrument, not a product
launch. When in doubt, make it plainer.

## Order

1. A thin header with the name and "Not for clinical use", always in view on opening.
2. One toolbar row for choosing a recording.
3. The finding as a sentence, with a ruled table of the figures behind it.
4. The night as strips of ECG paper, one per hour and sixty minutes wide, so the same
   minute of different hours lines up vertically.
5. Longest stretches, interpretation and limits, sources.

On a laptop the finding, the figures and the first strips fit on the first screen.

## Color

Color carries meaning or it isn't used.

| Token | Value | Only used for |
| --- | --- | --- |
| `--ink` | `#1b2733` | Text, the trace, the rule that opens a table |
| `--quiet` | `#52606d` | Labels and secondary text |
| `--rule` | `#cbd3da` | Dividers |
| `--panel` | `#f2f5f7` | Header, button hover |
| `--action` | `#1d4f73` | Things you can press: main button, links, focus ring |
| `--paper`, `--grid` | `#fff8f7`, `#f0d3d0` | ECG paper |
| `--flag` | `#b3202f` | Flagged minutes and error messages |
| `--below` | `#bfc8d1` | Scored minutes under the cutoff |
| `--gap` | `#e8ecef` | Minutes not scored, disabled buttons |
| `--caution` | `#fff3c4` | The unreliable-signal notice |

## Type

Source Sans 3, served with the site: a plain text face with clear figures.

- Report title 24 px, section titles and the finding 19 px, everything else 16 px.
  Table headings and the footer are 15 px. Nothing is smaller.
- Hierarchy comes from order, weight and rules, not from size. No oversized numbers and no
  colored words in headings.
- Tabular figures in columns. Sentence case everywhere. No monospace for flavor.

## Layout

- Left aligned, 1080 px at most. Rules separate sections; a dark rule opens a table.
- No cards, stat tiles, pills, shadows, gradients or icons. Corners are 3 px, on controls only.
- On phones the tables stack and the strips stay sixty minutes wide.

## Behavior

- The page opens on a finished example, never on an empty box.
- Pointing, touching or using the arrow keys reads out one minute in words. The line for
  that readout is always there, so nothing jumps.
- New strips feed out once, in under a second. Reduced motion turns this off.
- An unreliable signal is announced above the finding, with reasons.

## Words

- Neutral and exact, as in a lab report: "284 of 512 scored minutes (55%) look like apnea."
- Name limits on the same page as the result.
- Buttons name the action: "Score example night", "Open ECG file".
- Errors say what to do next.
- Never "diagnosis", "patient" or "AI-powered".
