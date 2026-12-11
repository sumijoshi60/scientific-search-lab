# Desktop search layout — approved preview implementation

Mode: Operate. Code-led extension of the established journal/library interface.

The user approved the screenshot codex-clipboard-fa39fd31-f5fd-44ff-abf3-0b4545e885cf.png (2816 × 1244). Its inspectable source is journal-two-column.html in the chat visualization directory. Reuse those layout values, fonts and material, rather than reconstructing the screenshot at raster dimensions.

Contract: desktop search/landing screen only, from 821 CSS pixels. Two bounded columns at .9fr / 1.1fr, max-width 1200px including 34px side padding, 56px column gap, 64px top padding; 48px heading; three example rows; footer follows content. No preview toolbar/note, viewport height stretching or pinned bottom footer. Header and existing palette/type/control styles are inherited.

Preserve current mobile layout (including its single example), results layout and all search behavior/settings. The existing uncached-search disclosure remains accurate. The only JavaScript change may fill the query from any example button. No deployment, model changes, API calls for new queries or dataset changes are required.

Previous interface: previous/web/public and previous/web/README.md. Protected source/assets are recorded in protected-files-before.json. Verify mobile geometry before and after, desktop against the approved preview, saved search records and existing web contract tests.

## THESIS
Make the approved desktop search page real: the research question and Search action sit beside the introduction, with concrete examples directly below the form. Preserve the working search and phone experience.

## OWN-WORLD
User-pinned journal/library world: paper #f7f5ef, ink #243330, teal #285b51, existing locally served Source Serif 4 headings and system sans controls. No new palette, font, imagery or identity choice. The pinned seed/reference is the user screenshot codex-clipboard-fa39fd31-f5fd-44ff-abf3-0b4545e885cf.png and its inspectable journal-two-column.html source in the visualization directory. This prior approved preview is the visual authority for geometry.

## STORY
Collection identity → research introduction alongside question entry → three optional collection questions → collection footer. Search continues into the existing ranked paper list and abstract reader. The main action is finding papers; no technical algorithm controls or preview toolbar.

## FIRST VIEWPORT
At the screenshot-equivalent 1408×622 desktop viewport, header spans the page at 81px tall. The 1200px bounded main begins below it, with content at x138 and x678 approximately. Top inset is 64px; columns are 484px / 592px with a 56px gap. Heading is 48px with the approved explicit two-line break. Form and examples occupy the right column; footer spans both columns and follows the content (around y553). No viewport-height grid row, stretched columns, or bottom-pinned footer. At <=820px, retain the prior working app, including its original one-example flow. Existing results layouts are out of scope.

## FORM
seed: none (pinned)

User authority: “Okk, apply this exact screenshot’s layout to the working custom frontend. Keep the same proportions and spacing, save the current interface, and keep the search algorithm and settings unchanged. And there is no need to change the mobile layout”. The exact screenshot and its inspectable source pin both the inherited world and this surface's composition.

Operate: semantic HTML form, visible question label, native text input, one Search action. Existing privacy disclosure remains accurate to uncached live searches. Existing keyboard focus, error, loading, cache, feedback and result behavior stay intact. The three desktop example buttons fill the same input and require Search to run; the existing mobile example behaves identically.

## INTERACTION AND MOTION
Preserve the app's current interaction grammar and reduced-motion behavior. No new entrance animation or decorative motion. The identifying interaction is the existing paper list with an abstract reader; this task adds only desktop example-field filling and the approved composition.


## Latest correction — desktop bottom spacing
The user reports: “there is too much space at the bottom”. The earlier `ship` review covered a 1408×622 short viewport. The ordinary browser is 1280×720; the page ends at620px, footer ends at616.4px and the document viewport has720px. This correction must account for real browser height. The prior compact composition is still the visual reference, but the user's correction supersedes the content-following-footer constraint where it leaves excessive unused space below the footer.

Preserve desktop column widths, typography, example controls, existing results and all mobile rules. Improve only desktop search-page vertical responsiveness. No new product content or changes to retrieval/settings/API behavior. Save previous interface and validate a normal-height desktop plus a taller desktop and the unchanged mobile geometry. FORM seed remains none (pinned).


## Correction implemented
Desktop search only: app uses a two-row viewport-height grid; its existing bounded main fills the remaining row. Heading/form/example controls keep intrinsic sizes and original widths/gaps. Top spacing stays64px at the short622px reference and grows by half the extra viewport height, distributing spare room around the content; the examples row consumes remaining spare space before the footer. Footer retains its existing24px bottom padding. No fixed/sticky footer, overlap, altered mobile rule or result layout. Only two existing desktop CSS declarations changed. Public HTML and JavaScript remain byte-identical to this correction's backup.

Verified1280×720,1408×622 and1408×900: footer box ends exactly at viewport bottom, without horizontal or vertical overflow. At1408×622 the heading/form remain at their original y positions; the footer moves5.6px to use the viewport's last few pixels. All16 mobile geometry/font/spacing/visibility measurements at429×1210 match before; the mobile screenshot is unfocused whereas the earlier baseline had input focus. 288 protected source/assets remain unchanged. Layout detector has no findings. No search was run or API call made during this CSS-only correction.
