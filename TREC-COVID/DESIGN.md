---
name: "TREC-COVID Scientific Search"
description: "The approved journal/library visual system for the public scientific search app."
colors:
  library-paper: "#f7f5ef"
  library-ink: "#243330"
  library-secondary: "#56615a"
  library-teal: "#285b51"
  library-teal-hover: "#1d473f"
  library-wash: "#e9eee7"
  library-rule: "#d5d8cf"
  library-field: "#fffefa"
  library-input: "#8e9c92"
typography:
  display:
    fontFamily: '"Source Serif 4", Georgia, serif'
    fontSize: "48px"
    fontWeight: 400
    lineHeight: 1.13
    letterSpacing: "-0.028em"
  headline:
    fontFamily: '"Source Serif 4", Georgia, serif'
    fontSize: "26px"
    fontWeight: 400
    lineHeight: 1.25
    letterSpacing: "-0.025em"
  title:
    fontFamily: '"Source Serif 4", Georgia, serif'
    fontSize: "24px"
    fontWeight: 500
    lineHeight: 1.3
    letterSpacing: "-0.015em"
  brand:
    fontFamily: '"Source Serif 4", Georgia, serif'
    fontSize: "27px"
    fontWeight: 500
    letterSpacing: "-0.025em"
  body:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    fontSize: "15px"
    lineHeight: 1.65
  label:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    fontSize: "14px"
    fontWeight: 500
rounded:
  control: "7px"
  feedback: "5px"
spacing:
  compact: "4px"
  small: "8px"
  regular: "16px"
  section: "22px"
components:
  button-primary:
    backgroundColor: "{colors.library-teal}"
    textColor: "{colors.library-field}"
    rounded: "{rounded.control}"
  button-primary-hover:
    backgroundColor: "{colors.library-teal-hover}"
    textColor: "{colors.library-field}"
  button-example:
    backgroundColor: "transparent"
    textColor: "{colors.library-teal}"
    padding: "0"
  button-feedback:
    backgroundColor: "transparent"
    textColor: "{colors.library-secondary}"
    rounded: "{rounded.feedback}"
    padding: "4px 11px"
  button-feedback-selected:
    backgroundColor: "{colors.library-wash}"
    textColor: "{colors.library-teal}"
    rounded: "{rounded.feedback}"
    padding: "4px 11px"
  input-question:
    backgroundColor: "{colors.library-field}"
    textColor: "{colors.library-ink}"
    rounded: "{rounded.control}"
    padding: "14px 16px"
  paper-item:
    padding: "22px 0 16px"
  abstract-disclosure:
    backgroundColor: "transparent"
    textColor: "{colors.library-teal}"
    padding: "0"
---

# Design System: TREC-COVID Scientific Search

## Overview

**Creative North Star: "journal/library"**

Warm off-white paper, dark green ink and muted teal actions support a question followed by scientific papers. Source Serif 4 gives headings and paper titles their journal character; a native sans stack supports questions, excerpts, labels and status information.

The interface is a flat, single-column reading surface. Fine separators, quiet ranks and expandable abstracts organize the list without individual paper cards. This document records the implementation in `assets/journal.css` and `app.py`; it applies only to this public TREC-COVID app. SciFact, the country-search app and the separate laboratory interface are outside its scope. Product behavior and search settings remain governed by `PRODUCT.md`.

**Key Characteristics:**

- Warm paper with dark ink and muted teal actions.
- Serif headings paired with sans reading and control text.
- Unboxed papers, quiet ranks and restrained separators.
- Short excerpts with full abstracts available on demand.

## Colors

The frontmatter contains the source palette; prose names its roles without creating a second token set.

### Primary

- **Muted teal** (`library-teal`): primary Search action, collection brand, links, disclosure actions, caret and focus treatment.
- **Deep teal** (`library-teal-hover`): hover state of primary and example actions.

### Neutral

- **Warm paper** (`library-paper`): app, main surface and header background.
- **Dark green ink** (`library-ink`): headings, input content and reading text.
- **Secondary ink** (`library-secondary`): collection context, captions, ranks, identifiers and idle feedback text.
- **Pale wash** (`library-wash`): selected and hovered feedback controls.
- **Quiet rule** (`library-rule`): header, footer, paper separators and idle feedback borders.
- **Field paper** (`library-field`): question field and inverse text on the primary action.
- **Field border** (`library-input`): textarea stroke, active feedback borders and scrollbar thumb.

**The Action Color Rule.** Use teal for actions and focus; keep supporting metadata in secondary ink.

## Typography

**Display Font:** Source Serif 4, with Georgia and serif fallbacks. The Latin and Latin Extended font files are served locally; their source and license are recorded in `assets/fonts/`.

**Body Font:** the native sans stack recorded in the frontmatter. It is deliberately distinct from the serif heading stack.

### Hierarchy

- **Display:** introductory heading; uses the display token, reduced on phone (36px).
- **Headline:** results and section headings; uses the headline token, reduced on phone (24px).
- **Title:** paper titles; uses the title token, reduced on phone (22px).
- **Brand:** compact collection identity; uses the brand token, reduced on phone (25px).
- **Body:** paper excerpts use the body token and a reading measure (72ch maximum). Full abstracts retain the same text size with more leading (1.75). Introductory prose and question content are slightly larger (16px); question content uses leading (1.55).
- **Label:** question label uses the label token. Disclosure and feedback labels are smaller (13px); identifiers and footer context are smaller again (12px). Captions use a separate reading size (0.8125rem) and leading (1.6).

The observed scale is role based, with no fixed mathematical ratio.

**The Type Roles Rule.** Keep the serif on identity, headings and paper titles; use the sans stack for controls and reading text.

## Layout

The centered main container has a maximum width (920px), desktop padding (2.5rem 2.375rem 3rem), and a compact vertical block gap (0.85rem). The form uses question/action columns in the implemented proportion (0.8/0.2). Header and footer context can wrap naturally.

Paper titles pair a rank column (28px) with the title and a gap (15px). Metadata, excerpts, disclosures and feedback align to the title text with an offset (43px). Papers have a top separator and the padding recorded by `paper-item`. Excerpts are truncated at a word boundary from the first 260 characters; full original abstracts remain in a disclosure.

At the phone breakpoint (640px maximum width), the container padding becomes (2.3rem 1.375rem 2rem), the form stacks, deliberate desktop line breaks disappear, and the footer stacks. The rank column shrinks (21px) with a smaller gap (10px), giving aligned content an offset (31px). The primary action has a smaller minimum height (48px, from 100px on desktop); abstract and feedback targets increase to a minimum height (44px). The question field has a phone minimum height (128px).

## Elevation & Depth

The custom interface uses no shadows. Paper, field and wash tones, thin borders and spacing distinguish regions. Focus is an explicit teal outline (3px, offset 3px); the textarea places this on its surrounding control rather than doubling the outline on the text area.

Control color changes use a short transition (140ms, ease-out) only when reduced motion is not requested. There is no transform or decorative entrance animation in this system.

**The Reading List Rule.** Separate papers with fine rules and shared alignment; keep their titles more prominent than ranks and identifiers.

## Shapes

Controls have gently rounded corners using `rounded.control`; feedback buttons use the smaller `rounded.feedback`. Reading-list entries and abstract disclosures remain unboxed, with square, borderless disclosure surfaces. The primary action and textarea have thin borders (1px); paper, header and footer divisions use fine horizontal rules (1px).

## Components

### Buttons

The Search action is a solid teal control with field-paper text, medium sans text (16px, weight 500), and the control radius. Hover deepens the teal. The example question is an underlined, transparent text action with no border or padding and a minimum target height (44px). Its underline sits below the text (4px offset).

### Inputs / Fields

The question field uses field paper, ink text, a muted border and the `input-question` padding. Placeholder text remains fully opaque in secondary ink. The caret and surrounding focus outline use teal. The native textarea remains resizable.

### Feedback

Use a quiet outlined pair beneath each paper. Idle text uses secondary ink; hover and selected states use wash, teal text and the field-border stroke. Controls retain full opacity when disabled so that a selected state remains legible. The horizontal group uses a compact gap (8px) and stays on one row on phone.

### Paper Reading List

Each entry contains a serif title with quiet two-digit rank, dataset identifier, a short sans excerpt, an underlined abstract disclosure and the feedback pair. Full abstracts use generous leading and the same reading measure as excerpts. Disclosure content has vertical padding (8px 0 10px). Keep this hierarchy when a title wraps or an abstract is absent.

### Collection Header and Footer

The header pairs the serif collection name with small secondary collection context and a bottom rule. The footer uses small secondary text and a top rule. They are context regions, not navigation bars.

## Do's and Don'ts

### Do:

- **Do** keep the warm paper, dark ink and muted teal roles consistent.
- **Do** preserve the serif/sans division and quiet rank hierarchy.
- **Do** align paper details with their titles at both viewport sizes.
- **Do** retain visible focus and the reduced-motion condition for control transitions.

### Don't:

- **Don't** give each paper a raised card or shadow.
- **Don't** make ranks or identifiers compete with paper titles.
- **Don't** substitute a remote font dependency for the locally served heading font.
- **Don't** apply this app-specific system to the other preserved apps by default.
