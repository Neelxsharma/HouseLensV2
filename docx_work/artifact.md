# HouseLens portfolio snapshot template contract

## Reference and evidence

- Retained reference: G:\Fontys\Projects\CoenDillenAI\CoenAI_V1_Portfolio_Snapshot.docx
- SHA-256 before authoring: 477173f1b3e6afa3019c3e638e27149ba62ac1582761c64319e6db26cf181057
- Word-reported page count: 4. Reference exported with the installed Microsoft Word automation; packaged documents renderer used to rasterize all four pages for visual inspection.
- Reference page renders: G:\Fontys\Projects\Houselens\docx_work\reference_render\pages\page-1.png through page-4.png
- Style evidence: G:\Fontys\Projects\Houselens\docx_work\reference-style.json
- Audits: one section; four inline images; no fields, footnote/endnote references, or content controls.

## Page system

- One A4 portrait section: 8.27 x 11.69 inches.
- Margins: left 0.78, right 0.78, top 0.72, bottom 0.68 inches.
- Header and footer distances: 0.32 inches. Different-first-page is off; odd/even headers are not enabled.
- Keep the single section, its page size, margins, manual page break before the final page, header/footer relationships, and four-page flow.

## Typography and color

- Body: Aptos, 10 pt, #202735, 6 pt after, line spacing 1.079.
- Title style: 29 pt bold, #18243A; retain its thin blue rule beneath.
- Heading 1: 18 pt bold, #18243A, 9 pt before and 5 pt after.
- Heading 2: 12 pt bold, #B3212B, 9 pt before and 5 pt after.
- Metadata: 9 pt bold, gold #D39A3C.
- Header: 8 pt bold, right aligned, red #B3212B.
- Footer: 8 pt, centered, muted #566171.
- Preserve Aptos typography, paragraph direct formatting, and the source's red/navy/gold palette.

## Components and content flow

- Page 1: title and metadata; warm-gray one-cell project-summary band; “Project at a glance”; wide embedded visual; short explanatory paragraph; two-column technology table; blue-gray key-distinction band.
- Page 2: process heading and summary; five numbered explanation paragraphs with red bold lead-ins; data heading and paragraph; three-column source/scope table; “What HouseLens can do” subheading, one bullet and a wide visual.
- Page 3: red limitations subheading; three list paragraphs and two wide visuals; “Project files” two-column table; blue-gray current-scope band.
- Page 4 starts after the existing manual page break: next-steps heading and six bullets; local-run heading and two-row command table; references heading and three source bullets.
- Header currently reads “COENAI V1 | MoonshotAI”; replace with “HOUSELENS | LOCAL PROTOTYPE”.
- Footer currently reads “Developed by Nilay Sharma”; replace with “HouseLens submission snapshot | 8 November 2026”. Do not add an author name.
- Keep each image anchor and dimensions. Replace images with HouseLens-specific visuals at these source pixel sizes and aspect ratios: image1 landing-page overview (782 x 258); image2 Dutch estimate workflow (745 x 280); image3 model sample coverage (1207 x 197); image4 separation of web-search context from valuation inputs (740 x 137). Update drawing alt text.

## Table geometry and fills

- One-cell summary and distinction/scope bands use a 9663-twip grid (about 6.71 inches). Preserve source padding, cell spacing and fills: summary #F4F1EA; distinction/scope #EDF1F6.
- Technology table is 8 x 2 with grid columns 2044 and 7709 twips, automatic layout, 15-twip cell spacing and #DBE5F1 header fill. Preserve alternating source-row treatment.
- Data table is fixed layout, 3 x 3, grid columns 1944 / 4392 / 3312 twips; header #18243A with white text, body band #F7F8FA alternating with white.
- Project-file table is fixed layout, 6 x 2, grid columns 3384 / 6264 twips; navy #18243A header with white text and #F7F8FA / white body banding.
- Run-command table is 2 x 2, grid columns 4939 / 4940 twips with the source Table Grid borders.
- Preserve original list styles and numbering; use each source paragraph as an edit slot. Process/data titles use direct formatting rather than heading styles, so retain that formatting rather than replacing styles.

## Editable slot map

- word/document.xml body child 0: title.
- body child 1: version/date/runtime metadata; preserve bold gold runs.
- body child 2, table 0 cell 0: project summary; preserve red bold lead.
- body child 4: “Project at a glance” Heading 1.
- body child 5: image1; change media only.
- body child 6: overview paragraph.
- body child 10, table 1: technology table; preserve 8 x 2 geometry, header and banded rows.
- body child 14, table 2 cell 0: key-distinction band; preserve red lead.
- body child 19: process title; preserve direct 14 pt bold treatment.
- body child 20: process introduction.
- body children 21–25: five numbered steps; preserve red bold lead and plain body runs.
- body child 27: data heading; preserve direct 18 pt bold treatment.
- body child 28: data introduction.
- body child 29, table 3: source/scope table; preserve 3 x 3 geometry and header shading.
- body child 31: capability subheading.
- body child 33: one capability bullet. body child 34 image2 stays at its anchor.
- body child 38: limitations subheading.
- body children 39, 41, 43: three limitation paragraphs; preserve list styles and image3/image4 anchors.
- body child 45: project-file subheading.
- body child 46, table 4: file table; preserve 6 x 2 geometry and styles.
- body child 48, table 5 cell 0: current-scope band; preserve red lead.
- body child 50: existing manual page break; preserve.
- body child 52: final-page heading.
- body children 53–58: six next-step bullets.
- body child 59: local-run heading.
- body child 60, table 6: two command rows.
- body child 62: references heading.
- body children 63–65: three reference bullets.
- word/header1.xml and word/footer1.xml: replace only displayed text; keep formatting.
- docProps/core.xml and docProps/app.xml: refresh title and document metadata; do not identify an individual author.
- word/media/image1.png through image4.png: replace content with the four HouseLens visuals.

## Package preservation

The reference package has 23 parts. Only word/document.xml, word/header1.xml, word/footer1.xml, the four existing media images, docProps/core.xml, and docProps/app.xml may change. Preserve all other parts and all relationships byte-for-byte; no new relationships or content types are needed.

| Package part | Bytes | SHA-256 |
| --- | ---: | --- |
| [Content_Types].xml | 2147 | bb20ca5f86b2a6eda78fcafa41c2c782212a2f5bafc1dc326ad056224f188afe |
| _rels/.rels | 590 | e19238d7a71fa7a2490776252686f70e2de6238c87cd509b5e3a3cc07c2ea4df |
| word/document.xml | 52550 | 1611ac98744d7af13bd576c9b6694ca26256ecbf62a3a60adaf9879e018a490a |
| word/_rels/document.xml.rels | 2146 | b944d81e710306d1c1b01da12fe453300edd6c3962deffc5fb256ad168a6e5d7 |
| word/footnotes.xml | 3158 | 20369d647fc518a09f6ca1480afbe6c37141a4344f66ad18cb33c64402783d20 |
| word/endnotes.xml | 3152 | 9238c9658bfe9319f6f4ed7a2e1b3e518a6a03226fcbe5b40cec2d5d922d44de |
| word/header1.xml | 3023 | d67177eb751f2d595fb75075818ec87521ab6e6193bcfb9ddd9d41acefb0fa0d |
| word/footer1.xml | 2975 | 30942f4316750f17eb565e82d548668c3afb4ef778949cb5066950cd539f761c |
| word/media/image1.png | 20382 | f9e893696abd0e0a2fcd8a012cf8c3b104735023a831372ea7f7dfb0eb3b5e39 |
| word/media/image2.png | 25990 | ab9f6859979867c9171f77e9d45ca8842fa669788ea91afde44e72dc8c640bf8 |
| word/media/image3.png | 13783 | ab0e63010b30c879e4f45e569ca7e49d74e119c42ab5ffe791c2c88a6b3a29e4 |
| word/media/image4.png | 6364 | a831667a8b3d546f6cd3eae8fed5fa80b02c15ad20262a14ed39aa571dff2fe4 |
| word/theme/theme1.xml | 7643 | b2295d3198893d2c03f5e584c749a15751b798aefdcd9bee2889f13903d68cb2 |
| word/settings.xml | 3817 | af4dca670e6b10cb0c58d86cd8431efcf97b5d009cd3750ea47c8ee8a030a736 |
| customXml/item1.xml | 260 | fd38bf9d14299ec0909557ff8b08b38816a6860d488f11a7c53dc63eb13ee44f |
| customXml/itemProps1.xml | 341 | 4c998dc0bc6eb6f38ecc20856255fff6891d5b6345a7260698c53063da4bc5f2 |
| word/numbering.xml | 19068 | a1ec1867e73b0704a8982c912538d342e78534670060db710dec11e55e62c993 |
| word/styles.xml | 344989 | cc9769d8c1f2b8c88d9e41f7c19a2bf939409e936d99bec87cd9e93a8c4b1b17 |
| word/webSettings.xml | 1060 | 246ca94e5cbe02df81802f83f143f829966fdef93bc242fa568e1de2497ecdea |
| word/fontTable.xml | 3960 | 1fe767646dd0014d96c1e319eef2af46ce81babfb5c067737e8c3fb5e27ba099 |
| docProps/core.xml | 964 | 69a0ec3c1130d5815cc05c504b0a94e48fee897186112dc7184a810a7141daf6 |
| docProps/app.xml | 1067 | d009a7eaccfe4f0dffb66c8b0196a81d2d7ea11c12a36f3a4f3297735b075adf |
| customXml/_rels/item1.xml.rels | 296 | 80482f86e196171d66001e0e74d1900408a3aaf2463e54005d251b5f2db9a0b0 |

## Fidelity gates

- Retained source path remains unchanged and SHA-256 remains 477173f1b3e6afa3019c3e638e27149ba62ac1582761c64319e6db26cf181057.
- Recheck page count, section geometry, header/footer, styles, table geometry, drawings, and package-part inventory.
- Render the final DOCX through Word PDF export followed by the packaged renderer; inspect every final page at full size. Compare reference and final renders; content/image differences are expected, but no unexplained layout movement, overflow, clipped text, or missing anchors is allowed.
- Make only source-derived styling changes and permitted content changes; keep the sample dataset scope, no-taxvalue target, model limitations, and rental/photo availability accurate.

