# Animation and exported-asset review

## Rig and locomotion

Check shoulder attachment, elbows, neck, hips, knees, wrists and feet in motion from front, back and sides. Inspect weight normalization, unintended unweighted vertices, finite evaluated positions, extreme stretching, joint collapse, clipping and floor penetration. Hands must hold the actual equipped item through the action, not only in the bind pose.

Choose the gait required by the design. A requested run needs visible forward inclination, push-off, knee action and a flight phase with both feet clear of the ground; speeding up or renaming a walk is insufficient. Match step length, cadence and runtime movement speed. Review loop seams and foot sliding at playback speed and sampled contact/flight frames.

For grounded stylized bipeds, let torso sway follow the step cycle and apparent mass. Let the head follow with a phase delay and strength consistent with muscle tone: strong characters stabilize more, soft heavy characters can wobble more. Secondary motion must support the intended action. These are style-dependent choices, not mandatory motion for every species or art direction.

Free arms swing naturally. In forward-aimed firearm locomotion, preserve weapon aim; melee weapons can follow the weapon arm. For layered melee combat, keep the locomotion/idle phase of the legs independent from upper-body actions. Preserve legacy clip IDs where runtime compatibility requires them; name new run clips `run` unless the project specifies otherwise.

## Combat readability

For attacks designed to be dodged by reading animation, establish a distinct anticipation before execution: tension, shaking, weight shift or wind-up. Make attack type and safe movement learnable without relying only on an overlay. In the originating combat design, late overlays confirm the hit area after the usable reaction window has begun; use this timing model only where the gameplay contract calls for it.

Commit direction/target early enough that correct dodging remains valid. Strong or nearly lethal attacks need reliably distinct cues and reachable safe areas. Keep secondary movement from obscuring or imitating cues. Check the actual runtime relationship between anticipation, target commitment, hit event, damage area and recovery; clip appearance alone does not verify combat timing.

## Export checks

Inspect the delivered artifact rather than trusting editor statistics:

- Count triangles across all rendered character parts and fixed equipment. For glTF triangle-list primitives, use index counts divided by three, or position counts for unindexed geometry; account for primitive mode, instancing and active LOD policy instead of assuming every mesh is one triangle list. Report removable equipped items separately and include them where the project budget requires it.
- Check used mesh/primitive/material counts, transparency mode, image channels, atlas dimensions and referenced resources. A one-material file may still contain multiple primitives and draw calls.
- Check skeleton/bind pose, normalized weights, joint mappings, required sockets/markers and all required animation channels, names, durations, loops and event timing.
- Reimport and render the exported asset in the target engine. Sample each required clip, transitions and weapon actions. Compare fixed-camera before/after views. Check missing textures, normals, culling, shadows and lighting.
- Measure performance in a representative scene and on the target device when available. Triangles alone do not explain stalls; report draw calls, shader/material cost, texture memory, animation load and other observed bottlenecks as relevant. Do not claim device validation from desktop previews.

Keep the previous accepted asset until the candidate passes the applicable checks. If the engine or target device is unavailable, deliver the verified subset with the untested stage clearly identified.

## Simulated capes and loose garments

Keep the garment independently addressable through optimization. Build a continuous deformable surface with enough subdivisions for the folds. Inspect the inner surface, hem, and clearance around the body. A thick closed shell from image reconstruction can serve as a visual reference for a thinner simulation mesh.

Anchor the collar vertices to the animated shoulders or neck, ease the constraint weights into the free fabric, and leave the hem mobile. Test collision against the moving torso, arms and any tail that crosses the drape. Check the rest pose, startup, direction changes and multiple locomotion loops for sliding pins, clipping and unstable folds.

Choose the delivery path for the target renderer. For reactive cloth, preserve the editable simulation setup and configure the solver, anchors and collision geometry in the engine. Standard GLB carries mesh and animation data but has no portable cloth solver setup. For a repeatable authored motion, bake to supported joints or morph targets and check the loop seam. Reimport and play the delivered asset in the target renderer. Record which behavior was actually verified.

## Extended facial head assembly

1. Prepare aligned front, back and both profile views of a bare head with ears, jaw and neck visible. Remove eyewear from the inputs. Build the head and neck together using the geometry method chosen at kickoff. For Hunyuan3D-2mv, reconstruct them from the aligned views. For a primitive build, shape the head and neck from geometric primitives against those views. Build a substantial hairstyle separately, using its own references for the hairline and underside. Keep removable eyewear as a separate mesh.
2. In Blender, fit the head to the collar and model the facial controls on a neutral skin surface. Clear painted duplicates beneath movable features. Keep the nose readable from the front and in profile. Check the jaw and nape with the hair hidden and the mouth wide open.
3. Build each eye with a fixed curved sclera and a separate curved iris carrying the pupil and highlight. Bind each iris to its own eye pivot and aim both at one movable target. Build upper and lower lids that occlude the iris independently of gaze, give each eye its own blink control, and attach any eyelashes to the upper lid. Rig the brows independently for lift and tilt.
4. Fit a mouth opening with deformable lip loops to the jaw. Provide continuous full closure through wide opening, independent left/right corner lift and downturn, pucker and stretch. Place the cavity, upper teeth and tongue behind the lips. Test closed, intermediate and open poses in combination with a smile and a frown.
5. Preserve the editable rig in Blender, bake constraints for the runtime and verify the exported controls. Apply the [iris and sclera occlusion acceptance criteria](#acceptance-criteria-for-iris-and-sclera-occlusion) and test combined facial poses during head turns.

## Directional gaze and facial controls

When expressive gaze is in scope, keep the visible eye outline stable. A useful stylized setup combines a fixed sclera, an iris and pupil moving together on a curved surface, and independent upper/lower eyelids. A rotating textured globe behind a fixed socket can achieve the same result. Test the silhouette of the opening and the occlusion of the iris at its edges.

Provide one aim target with an independent pivot at each eye centre. This makes a near target converge naturally. Choose comfortable yaw, pitch and near-focus limits on the actual character, including eyewear and fringe. Retain a per-eye override if the performance calls for it. Keep blink and wink independent of gaze so the eyes reopen looking at the same point.

Keep the editable target and constraints in the authoring file. For a runtime that does not evaluate them, sample the evaluated joint rotations in the correct parent space, alongside the lid weights. Reimport the exported clip and review cardinal and diagonal glances with a still head, near/far fixation and a blink during a held side glance. Check a moving-head clip separately for unwanted double rotation.

### Acceptance criteria for iris and sclera occlusion

For characters with exposed eyes and animated gaze or lids, review the actual exported model at face close-up distance. Check both eyes from the front and three-quarter views. Use the intended eyewear and repeat with removable eyewear hidden to reveal the entire lid margin.

- Exercise neutral gaze, the supported horizontal and vertical limits, and all four diagonal extremes. At each pose the iris, pupil, highlights and sclera must remain inside the visible lid opening. Reject detached crescents, slivers or flickering patches on the eyelid, cheek or temple.
- Hold a diagonal gaze through a blink. Inspect intermediate closing and reopening frames as well as full closure. Covered regions must stay occluded throughout. At full closure no iris or sclera may show. Reopening must restore the held gaze. Repeat per eye when independent winks are supported.
- For a suspect frame, hold the camera and pose fixed and isolate the sclera and iris in turn to identify the leaking surface. After repair, repeat that frame, the opposite extreme and the transition in the target renderer. Save close-up evidence and record the disposition.
