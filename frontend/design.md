# Dashboard design

One question drives the page: **which minutes of this night look like apnea?** The answer
is the largest text, the evidence is directly below it, and nothing competes with them.

## Idea

Overnight ECGs are traditionally printed as a stack of strips on pink graph paper, one row
per stretch of time. The night is shown the same way: one strip per hour, sixty minutes
wide. The eye can compare 1:20 with 2:20 by looking straight down, which one long
timeline squeezed into a single row can't offer.

## Color

Color carries meaning or it isn't used.

| Token | Value | Only used for |
| --- | --- | --- |
| `--ink` | `#17212e` | Text, the trace, the main button |
| `--quiet` | `#566272` | Secondary text |
| `--rule` | `#cfd5dc` | Dividers and control borders |
| `--paper` | `#fff6f5` | Strip background |
| `--grid` | `#f1cdca` | Graph-paper lines |
| `--flag` | `#b4182d` | Flagged minutes, and the count of them |
| `--below` | `#c9d0d9` | Scored minutes under the cutoff |
| `--gap` | `#eceff2` | Minutes that could not be scored |
| `--caution` | `#ffd84d` | The unreliable-signal notice, and nothing else |

The page itself is white. There is no brand accent: a second bright color would compete
with the red that means "flagged".

## Type

Atkinson Hyperlegible Next, drawn by the Braille Institute so that similar characters
(0/O, 1/l) stay distinct. It suits a page of times and counts. It is served with the site.

- Answer: 700, 30 to 50 px, tight leading, at most about 20 characters a line.
- Section titles: 700, 18 px. Body: 400, 17 px, 1.5 leading, at most 62 characters a line.
- Numbers in columns use tabular figures. Nothing is smaller than 14 px.
- Sentence case everywhere. No all-caps labels, and no monospace for flavor.

## Layout

- Left aligned, 1120 px at most. White space and one rule separate sections, not boxes.
- No cards, pills, shadows, gradients or icons. Corners are 3 px, on controls only.
- The strips take the full width. On phones they stay sixty minutes wide and get shorter.

## Behavior

- The page opens on a finished example, never on an empty box.
- Pointing, touching or using the arrow keys reads out one minute in words. The line for
  that readout is always there, so nothing jumps.
- New results feed out hour by hour, once, in under a second. Reduced motion turns this off.
- An unreliable signal is announced above the answer, with reasons, and the answer loses
  its red.

## Words

- Say what was found: "284 of 512 scored minutes look like apnea", not "Flagged: 284".
- Name limits next to the result, not only in the footer.
- Buttons say what happens: "Score this night live", "Save the result".
- Errors say what to do next.
- Never "diagnosis", "patient" or "AI-powered".
