# Part reconstruction and reference texturing

## Inputs and geometry review

Keep an immutable reference set and raw reconstruction per part. Prepare transparent front, back and side images where available, preserving complete hands and ears and some joint overlap. Agree view axes before inference: provider view indices may differ from file labels. Check a contact sheet before a long run. Provider recentering can invalidate assumptions about calibrated input views.

Inspect orientation, normals, fragments, broken faces and thin accessories. Compare the reference and clay render using fixed cameras and common scale; independent image scaling can hide proportion errors. Overlays or silhouette differences support visual review but cannot detect all anatomical errors. Preserve an accepted geometry baseline before color work.

## Two-view head sheet

1. Use the chosen turnaround and the clearest likeness reference. Save a separate high-resolution `head-two-views.png` in the character's development references. Reuse an equivalent pair if available. Identify which anatomical side is visible and which details were inferred. If image generation is unavailable, use suitable supplied views or report the missing view.
2. Frame the upright head twice on a plain background under even light. Put the orthographic front on the left and a strict profile on the right, at eye level. Rotate only around the vertical axis. Keep the same resting expression, gaze relative to the head, hair and intentional asymmetries. Include hair tips, ears, back of skull and the full underside of the jaw. Omit neck, clothing, shoulders and anything obscuring the contour. Complete hidden areas from the other references.
3. Align both views at a common scale. Check crown, eyes, nose base, mouth and chin heights. Resolve mismatches before shaping the head. Maintain the original width-to-depth relationship without stretching either image. Retain the full-body views for head size, pose and neck attachment. The neck omission applies only to the sheet.
4. Match front width, cheek fullness and jaw taper, then profile depth, brow, nose, lips, chin and back of skull. Compare clay renders at matching angles and scale, and inspect the transition in three-quarter view. Check the texture around eyes, brows, nose and mouth on the exported model. For inference, separate the panels and follow the backend's supported input views. Never submit the entire sheet as one object.

## Completing occluded parts before inference

Start from the approved full-character turnaround. For each part and camera, identify visible pixels, the foreground object hiding the part, and surfaces revealed by animation or equipment removal. Use a direct masked crop when the required part is fully visible. A hole left by erasing an overlapping object, or an edge introduced by the crop, can become a false boundary in the mesh.

- For a local overlap, mask the occluder and use reference-guided image editing to reconstruct the missing contour and surface. Supply the original full view for placement and the clearest other view of the same part for shape and color. Composite back the observed pixels outside the edit mask. For example, complete the cheek underneath a sword grip before submitting the head profile.
- For a substantially hidden part, generate a coordinated set of isolated views using the approved turnaround and all visible fragments as anchors. A torso under a cape needs a plausible back, matching shoulder and hip widths, and enough surface at the neck and limbs to assemble and animate. Generate the cape separately, preserving its opening, attachment edge and hem. Where every view hides a surface, choose the simplest continuation consistent with the visible edges. Record any design decision that affects an exposed surface.
- Keep camera direction, pose, scale, handedness, attachment landmarks and asymmetrical details consistent. Register each completed view back to its original panel. Overlay the observed regions and inspect the inferred silhouette across adjacent views. For a gripping hand, compare the reconstructed palm and fingers against the separate grip at the original hand position.
- Keep originals, masks distinguishing observed and inferred regions, completed views and a labeled contact sheet. Use the checked, completed views for geometry inference. Give observed pixels priority during texture projection. If a completed view changes identity, loses an attachment or contradicts another view, correct that view before spending a reconstruction run. Carry unresolved ambiguity into clay review.

## Registered projection into UVs

1. Unwrap accepted geometry with intentional seams and adequate face/detail texel density. Check distortion and unintended overlap before baking guides.
2. Bake neutral lighting, AO and normals into separate UV guide images and render matching neutral views. Guides explain surface layout; shading is not a unique correspondence map.
3. Mark matching structural landmarks in reference and model views: eye/mouth corners, nose, ear roots, collar, garment openings, belt and hems. Do not rely only on the outline.
4. Register projections using appropriate landmark-guided warps. Thin-plate splines with external anchors or restrained per-axis mappings are options, not mandatory algorithms. Registration changes texture placement, not already accepted geometry.
5. Blend front/side/back projections using surface orientation and visibility. Exclude transparent pixels, occluded samples and grazing angles. Do not project frontal facial details onto the back of the head. Use reviewed prior texture or controlled base colors for unsupported regions.
6. Protect semantic regions with masks: skin, hair, ears, clothing and equipment. Inspect hands, face and clothing borders closely; a plausible global palette can conceal incorrect placement.
7. Bake registered color to the destination atlas through emission, with mipmap padding. Exclude guide lighting and guide AO from the color bake. Separately assess shadows already painted into the input reference.
8. Review base color in several neutral lighting directions, all views and seam close-ups. For texture-only changes, compare geometry/topology data or hashes against the accepted baseline.

Retain UV guides, landmarks, masks, source views, color atlas, editable scene and comparison renders. Do not arbitrarily assign mesh faces to similarly colored image areas as a substitute for registered projection.

## Reduction and atlases

Reduce an internal working copy, protecting face, ears, fingers, silhouette and joints. Weld only vertices that are genuinely intended to connect; proximity alone is insufficient. Imported split vertices can hamper reduction, but UV, normal, material and skinning discontinuities must be preserved deliberately. Recheck deformation and rebake maps after changes.

For an opaque consolidated character, tightly pack occupied UV regions with padding. Avoid equally sized tiles for differently sized parts; share genuinely identical islands where appropriate and use small swatches for constant colors. Document atlas dimensions, occupied area and packing efficiency. Different roughness/metallic regions can share one material through an ORM map; local emission can use its own mask. Do not carry reference-image transparency into an opaque atlas.

Use consolidation only when compatible with the target renderer and asset behavior. Transparent parts, modular equipment or different shaders can justify multiple surfaces. One shared material does not itself merge geometry into one surface. When combining buffers, offset triangle and joint indices correctly and preserve skin, morph and animation data required by the contract. Compare the actual merged export visually with the accepted source.
