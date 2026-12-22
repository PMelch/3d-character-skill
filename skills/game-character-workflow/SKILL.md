---
name: game-character-workflow
license: MIT
description: Create, reconstruct, texture, rig, animate, optimize, and validate game-ready 3D characters from visual references or existing models. Use for whole characters or individual production stages, especially part-based image-to-3D workflows. Not for standalone character illustrations, sprite sheets, or ChatGPT Pets.
---

# Game Character Workflow

Produce a reference-faithful, animation-ready character whose actual exported asset works in the target renderer. Apply only the stages needed for the user's request; a texture fix does not authorize redesigning the model, and an asset task does not imply deployment.

Runtime requirements: Requires a local shell, Python 3.10+, Git, uv and Blender. Reconstruction uses separate POSIX environments: Apple Silicon MPS/MLX or Linux CUDA; use WSL2 for Windows inference. Model downloads may require Hugging Face login and approval.

## Set up on a new machine

For installation, missing tools, logins or moving to another computer, first read [machine setup](references/setup.md). Use the bundled setup controller; skill discovery alone does not install Blender, reconstruction runtimes or model weights. Ask for user input in the host agent’s native way when a real interactive login or gated-model approval is required. Never assume a ChatGPT-only image tool is available in another client.

## Opening questions for every new character

Start with a brief conversation in the user's language before generating views, spending inference time or building geometry. First read the brief and project conventions. Always surface the three decisions below in the opening exchange. If the user already answered one, state their choice and ask the remaining questions. An explicit request to use your judgment delegates the choice.

1. **Geometry method.** “Should we generate the geometry from reference images with Hunyuan3D-2mv, Hunyuan3D 2.1 or TRELLIS.2, model it from geometric primitives such as spheres, boxes and cylinders, or combine both methods?” For a hybrid build, record the method for each relevant part. Apply the chosen method to new geometry, including additions to an existing asset.
2. **Assembly and starting asset.** “Which approach should we use: reconstruct the whole figure in one pass, reconstruct separate parts and assemble them, or start from an existing model or rig?” If both approaches are wanted, agree which comes first and what would justify the second pass. For a parts build, establish which items must move independently or be removable.
3. **Facial performance.** “Will a face texture be enough, or do you want extended facial animation?” Briefly explain the practical difference using a requested shot or action. For extended performance, identify which controls the character needs: gaze and blinks, brows, independent mouth corners, full lip closure and wide opening, or speech shapes synchronized to dialogue. Speech shapes require their own scope.

Group the remaining open decisions into one short follow-up. Use concrete questions and offer a project-based recommendation when the user has no technical preference. Select questions whose answers change the build:

- **Design and references.** “Which image or model defines the likeness, scale and silhouette? Which views are available, and may we infer hidden details?” Establish important asymmetries and distinctive features.
- **Performance.** “What is the most demanding pose, contact or close-up the character must handle?” Ask about gripping and finger articulation, overhead reach, crossing arms, clothing deformation or delayed hair motion when the intended action calls for them. Identify any existing skeleton or clips to preserve.
- **Use and budget.** “Where will the character run, how close will the camera get and what budget applies to the complete equipped figure?” Resolve target renderer/device, triangle and texture limits and whether accessories count. Offer a proposed budget if the project has none.
- **Deliverables and acceptance.** “What do you need at handoff, and which shot or pose should demonstrate that it works?” Clarify editable source, export format, named clips, loop or root motion and review views as applicable. Distinguish a prototype or single stage from an integrated character.

Record answers, delegated choices and remaining unknowns in the working contract below. Resolve choices that change the next production stage before starting it. For a continuation or a correction to an existing figure, reuse the contract and ask about changed requirements only.

State the chosen build in one sentence before reconstruction, identifying what goes into each inference run and which parts will be modeled or reused. Resolve ambiguous wording such as “single piece” when it could mean a whole-character inference, one inference per part, or one joined export. Agree on any change to the chosen method before using the substitute.

## Establish the project contract

Read local project instructions and inspect the existing character pipeline and one representative production asset before choosing tools. Record a compact working contract in the project's development area:

- Character role, approved design, observed references versus inferred views, proportions and intentional asymmetries.
- Engine, export format, coordinate axes, units, target size, camera distance and target devices.
- Total character triangle budget, treatment of removable equipment, material/surface/draw-call budget, texture sizes/channels and transparency requirements.
- Skeleton, clip IDs, looping, root motion or in-place motion, weapon sockets, gameplay markers and animation events.
- Source/work directory, production destination, available modeling/reconstruction tools and validation commands.

Infer conventions from the project where possible. Ask only for missing decisions that materially affect the result. If no budget exists, propose a target appropriate to the platform and record it as an assumption, not an established requirement. Never silently apply another project's numeric budgets or paths. Keep project-specific profiles and numeric budgets in the destination project, outside this portable skill.

Keep editable originals, high-resolution models, model caches and evidence outside the production asset tree. Discover installed tools rather than assuming a specific OS, Blender location, GPU, external provider or access to the originating repository. Use the bundled [local tools](references/tools.md) for Hunyuan reconstruction, Blender processing, texture repair and budgeted GLB export. For Hunyuan3D 2.1, TRELLIS.2 (including native Apple MLX) or model/object benchmarks, read [backend selection and benchmarks](references/model-benchmarks.md). Keep the selected model, runtime implementation and input mode in the contract; do not silently substitute a port or give a single-image model inferred multiview input. Read project settings and pass the selected paths and role budget explicitly. If a required capability is unavailable, state the missing capability and complete the independent preparation; do not represent a mockup as a generated model.

## Choose the face setup before reconstruction

Default to a face texture on the head mesh. Put the eyes, brows and mouth in the texture and omit separate facial geometry and facial controls. A body rig or a walk clip alone uses this default.

When the brief asks for extended facial expression, including independently directed gaze or continuously controllable mouth and expressions, use the [extended facial head assembly](references/animation-export.md#extended-facial-head-assembly). A request for those capabilities selects this route even if the brief never uses the term “extended”.

## Prepare a separate two-view head mockup

For every new character with a head or a change to head shape, prepare or reuse a [two-view head sheet](references/reconstruction-texturing.md#two-view-head-sheet) from the chosen design before modeling or reconstructing the head. This applies to textured and animated faces, manual modeling and whole-body inference alike. Show a straight front view and a true 90° profile at the same scale, with the entire head visible **without neck, collar or shoulders**. Keep the sheet with the design references. If the user requests only the body views, defer the sheet until head work begins.

Compare the untextured head against both views before baking. After export, review the textured face from both angles, a three-quarter close-up and the gameplay camera. Keep the original likeness check below.

## Production stages

1. **Reference and parts:** Choose the authoritative full-body reference. Plan head, torso, arms with hands, legs with feet, and separate equipment as appropriate. Align view pose, orientation and relative scale. Label left/right from the character's perspective. Mirror only genuinely symmetric designs. Generated missing views remain inferred evidence. When clothing, equipment or another limb obscures a part, use [occluded-part completion](references/reconstruction-texturing.md#completing-occluded-parts-before-inference) before geometry inference.
2. **Geometry:** Reconstruct or model each needed part, preserving raw output. Inspect untextured clay renders from front, sides, back and three-quarter views with consistent framing. Check silhouette and internal anatomy separately, especially hands, ears, face and clothing structure. Fix form before texturing. Similar silhouettes alone do not establish correctness.
   For a character whose likeness comes from an image, compare the first recognizable head render side by side with a crop of the authoritative original before detailed rigging. Match head angle, scale, framing and expression as closely as the evidence allows. Inspect cheeks, chin, eye openings and mouth even when hair and accessories already identify the character. Correct visible discrepancies and repeat the comparison.

3. **Texture:** For reference projection and UV baking, read [reconstruction and texturing](references/reconstruction-texturing.md). Preserve accepted geometry during texture-only work. Inspect real textured renders and seams under neutral lighting.
4. **Assembly:** Match whole-body proportions before refining joints. Align neck, shoulders, wrists, hips and feet; remove visible gaps and excessive intersections. Keep replaceable parts separate while iterating. Joining objects does not weld seams. Retopologize continuous skin where required and rebake affected textures. Overlapping unjoined prototypes must be labeled as prototypes.
5. **Rig and motion:** Use a coherent skeleton with controlled weights and equipment attachments. Read [animation and export review](references/animation-export.md) for deformation, locomotion, weapon actions and attack readability. Validate the requested clips, not just the neutral pose. For directional eyes, use the [gaze rig and export checks](references/animation-export.md#directional-gaze-and-facial-controls). For cloth, follow the [garment setup and playback checks](references/animation-export.md#simulated-capes-and-loose-garments).
   For a humanoid body rig, raise each arm independently and bend each knee in the exported rig. Check anatomical side, thumb orientation and the hip and knee pivots against the visible mesh. For a snap in captured motion, inspect adjacent frames of the source video, detected joints and rendered rig at the same timestamps. Mark occluded or uncertain joints and identify where the jump first appears before changing weights, pivots or tracking.

   For extended facial performance, inspect the exported face with no clip playing. Compare the intended resting expression and contrasting reference frames (for example neutral, concerned and smiling) at close range. Check the direction of each mouth corner, lip closure and the inner brow lift. Verify landmark coordinates against a known expression before changing a sign or gain.

6. **Optimize:** Work on a copy. Allocate the total budget across the assembled character, including fixed equipment. Protect silhouette, face, hands and deformation loops; rebake after topology/UV changes. Choose atlas consolidation and surface merging according to the project contract. Preserve skin indices, weights, bind poses, clips and gameplay markers.
7. **Export and integrate:** Inspect the actual exported file, then import and render it in the target engine. Check geometry totals, materials, textures, skeleton, animation channels, timing, attachments and gameplay behavior. A successful export or a source-scene render is insufficient evidence. Promote only the checked resources into production when integration is in scope.

## Evidence and completion

For characters with animated eyes, apply the [iris and sclera occlusion acceptance criteria](references/animation-export.md#acceptance-criteria-for-iris-and-sclera-occlusion) to the exported performance.

After part reconstruction, texture changes, assembly and optimization, save actual model renders and a brief disposition: accepted, needs correction, or blocked, with the concrete reason. Before/after views use the same camera, scale and lighting. Generated concept illustrations are never evidence of the current mesh.

Retain inputs, settings, seeds where supported, tool versions, output paths and checks sufficient to reproduce the run. Reuse cached geometry only when its inputs match. Do not repeat expensive inference unchanged; diagnose the failure and bound retries by the agreed time/cost scope.

For each reconstruction claim, trace the actual reference input through the run and preserved raw mesh to the part used in the export. Identify mirrored, reused and manually modeled parts. Use stable file identifiers or hashes where available. Describe any gap in provenance explicitly.

Report the delivered asset and editable source paths, measured export budgets, clips and validation results, plus unresolved defects. Distinguish structural checks, visual inspection and actual device performance. Never mark an untested stage as passed.
