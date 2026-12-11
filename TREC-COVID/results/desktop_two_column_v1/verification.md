# Desktop landing layout verification

- Applied the inspectable approved composition at desktop widths >= 821 CSS pixels: 1200px bounded main, .9fr/1.1fr columns, 56px gap, 64px top spacing, 48px heading, three example rows, content-following footer.
- The screenshot reference is 2816×1244 (2× the equivalent 1408×622 layout). Final desktop-search.jpg is 1408×622. Original source spacing is reused directly; no viewport stretching or bottom anchoring was introduced.
- Existing phone layout measured at 429×1210 before/after: all 16 measured element rectangles, fonts, padding, margins, display values and visible copy exactly equal. The two extra examples remain hidden on phones/tablets. mobile-before/after JSON and JPG contain the evidence.
- All existing CSS bytes outside the inserted desktop-only extension remain unchanged. Results main remains block. Existing DESIGN.md/PRODUCT.md and 288 protected source/asset files retain their hashes; fonts match the approved preview binaries.
- All 12 existing web tests passed, including fixed search settings and exact projection of all 50 saved rankings. node --check passed for app.js. HTTP checks used a temporary loopback server/fake engine and no paid API calls.
- Live cached dexamethasone search returned 100 papers with “No new API charge”; Show 5 more revealed ten, and the abstract reader opened the first paper. Added desktop examples fill the input without starting retrieval. live-checks.json records this.
- Static detector ran once. Its 27 reports concern the user-pinned cream palette, a Source Serif 4 parsing mismatch, and inherited type-size/radius advisories against the Streamlit design document. No design-system/palette replacement is part of this change.
- Previous public files and web README are preserved under previous/web. Current documentation records breakpoint, backup and unchanged service behavior. No deployment was performed.

The reference tab has 110% browser zoom, so desktop-reference.jpg and its DOM viewport are 1280×565 for a 1408×622 viewport request. Its inner 1200px region, column widths and 56px gap match the working app; compare relative geometry rather than differently zoomed full screenshots. Final app and mobile proof were captured at consistent 100% zoom.
