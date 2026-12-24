# Design

Draft from the current page. `STYLE_CONTRACT.md` asks for a pixel/pastel NES.css look, but the
page today is plain Arial on a light background. Do not restyle toward either without asking.

- Plain HTML, CSS and JS in `app/web/`. No framework or build step.
- Readable by someone who has never seen it: little text, plain words, no decoration for its own sake.
- Keep `aria-label` and `aria-live`. Status messages say what happened.
- Must work at 375px wide. Wide tables scroll inside their box, not the page.
- Show a preview before a big visual change.
