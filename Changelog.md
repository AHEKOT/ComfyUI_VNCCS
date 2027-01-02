# VNCCS 3.4.7 Changelog

## MiniMax H3 Image

- **Character Creator** now opens on **MiniMax** by default. The MiniMax tab replaces Illustrious and shares the style library and character presets with Qwen Image 2.1 and Ideogram 4.6.
- **Control Center** now uses MiniMax H3 Image to generate still images directly, without a video or audio VAE. Saved Ref2VA selections switch to H3 Image when it is available in the catalog.
- The MiniMax download includes the INT8 ConvRot model, Qwen3-VL 32B NVFP4 text encoder, FP16 image VAE, and **VNCCS Lucid Dreams H3** LoRA. VNCCS downloads missing files on demand and verifies their checksums.
- MiniMax H3 Image defaults to **16 MP** and six Euler steps. The resolution slider covers **1–32 MP**. **Clothes Designer** remembers the MiniMax resolution separately from other models.
- **Character Creator** and the pose generators apply Lucid Dreams H3 automatically. **Clothes Designer**, **Clothes Generator**, and the **Remove Clothes** stage of **Character Clone Generator** can use H3 Image without the Clothes Core LoRA.
- **Background Generator** can now use H3 Image to create variants of a source background.

## Reference Images and Output Resolution

- **VNCCS Flux Klein Encoder**, **Ideogram 4.6**, and **MiniMax H3 Image** keep reference images at their original dimensions when encoding them. The resolution setting controls the generated image size. Ideogram resizes the first reference for **Snapback** only when its dimensions differ from the decoded image.
- **CG Creator** now captures the camera reference using the source background's pixel count and the selected aspect ratio. Changing the final CG resolution leaves the reference size unchanged.
- Fixed a **Character Cloner** error when creating thumbnails for extremely wide or tall reference images.

## Background Removal

- Removed **SAM3 Details Recovery** from **BG Remove** and **VNCCS Chroma Key**. **Control Center** no longer checks for Easy SAM3. The generators ignore saved SAM3 options and keep existing chroma key settings.

# VNCCS 3.4.6 Changelog

## Ideogram 4.6

- **Control Center** now supports Ideogram 4.6 INT8 ConvRot with the Qwen3-VL 8B text encoder, a four-channel VAE, and separate LoRAs for transparency, pose generation, and Magic Prompt. The Ideogram tab links to the Hugging Face terms required to download the model and Magic Prompt LoRA.
- **Character Creator** and **Emotion Studio** now have dedicated Ideogram profiles. The default sampler is Euler with 12 steps. Ideogram uses its own scheduler and a fixed CFG of 1.
- **Character Creator** and **Clothes Designer** show **Magic Prompt** for Ideogram and **Prompt Enhancement** for Qwen Image 2.1. Turn off Magic Prompt to use the structured prompt directly. **Clone Clothes** skips prompt rewriting.
- **Character Cloner**, **Clothes Designer**, and the sprite generators support native transparency with Ideogram. **Clothes Designer** defaults to 3.0 MP and hides the Clothes Core LoRA card. Ideogram outfit edits do not require Clothes Core.
- **Emotions Generator** edits a cropped face with Ideogram and blends it back into the original image. **Background Generator** can also use Ideogram to generate variants from the source background.
- Added **VNCCS Load VAE** for FLUX.2 Klein RGBA checkpoints, including variants with a smaller decoder.

## VNCCS Snapback

- Added **VNCCS Snapback** to restore unchanged areas from the reference image and blend the edges of edits. It supports RGB and RGBA images, separate transparency masks, and an optional mask for areas that should always keep the edited pixels.
- **Clothes Designer** applies Snapback before saving previews in both **Generate Clothes** and **Clone Clothes**. Ideogram 4.6, Qwen Image 2.1, Flux Klein 9B, and MiniMax H3 all use the character sprite as the reference. Previews cached before this change regenerate on the next run.
- **Clothes Generator**, **Character Clone Generator** (Remove Clothes), and **Emotions Generator** now expose controls for the change threshold, blur, feathering, and shade matching.

## Characters and Clothes

- **Character Creator** now saves the generation profile with the character: mode, checkpoint, text encoder, VAE, LoRA stack and strengths, sampler, scheduler, steps, CFG and the seed that was used. Opening a character switches the UI back to that profile, so a character authored on Illustrious no longer reopens on Qwen with default sampling and no LoRAs. Characters saved before this change keep their current behaviour until they are generated again.
- **Character Creator** now also saves the per-mode style and prompt settings (aesthetics, negative prompt, style selection and its custom fields) instead of only the mode that was active. Selecting a character brings back the style it was authored with, per mode, rather than that mode's stock defaults.
- **Character Creator** and **Clothes Designer** now remember the pose number from the sprite filename. Removing an earlier pose no longer shifts the saved reference to a different image. Older drafts that store only a list position still load.
- **Character Cloner** now distinguishes a missing upload, a deleted file, an unreadable image, and a reference belonging to another character.
- **Clothes Designer** keeps browser drafts separate by workflow. Costumes such as `Red Dress` and `Red_Dress` now have distinct preview caches.
- **Clothes Designer** checks for existing sprites, faces, and sheets before creating a costume. Saving a draft can no longer recreate a deleted character. If the save fails, VNCCS removes only the empty folders created by that attempt.
- Deleting a character or background now removes it from the library before clearing its files. If cleanup fails, VNCCS reports the problem and keeps the partially deleted entry out of the library.
- Fixed overflowing columns in **Character Creator**. A malformed character preset file now produces a warning and leaves the rest of VNCCS available.
- **Qwen Image 2.1** previews now account for changes to the prompt enhancement template and generation settings. Character and background style libraries hide outdated user previews when the recorded prompt or reference no longer matches the style.

## Emotions and Poses

- **Emotion Studio** shows the actual pose numbers available across the selected costumes, including additional poses and gaps in numbering. The generation count reflects the poses available for each costume.
- **Emotion Studio** and **Additional Poses** preserve unavailable selections so you can restore the missing files or choose a replacement.
- Custom emotion names now avoid version folders such as `V1`. If saving the emotion fails, VNCCS removes the newly written artwork.
- **Pose Manager** reports incompatible VNCCS-Utils installations. The pose set library loads individual thumbnails without copying the entire set and processes large preview batches in smaller groups.
- Removing a pose set repository during a refresh now prevents the pending download from adding it back. The preview source picker checks that the costume has every numbered sprite needed to save the set.

## Generation and Image Processing

- VNCCS checks the editors and generators before randomizing seeds or preparing the gallery for a queued run. Unrelated interruption events no longer stop an active background preview or mark gallery stages as stopped.
- Related sprite writes now roll back together if a later write fails. This covers the Original and Naked sets from **Character Clone Generator** and the sprite and face crop from **Emotions Generator**.
- Regeneration reuses decoded inputs and avoids rewriting unchanged cache files. Updating sprites also avoids copying the contents of older version folders.
- VNCCS now normalizes each image in a batch independently and preserves alpha values in the 0–1 range when RGB values use the 0–255 range. **Screen Matte** uses less temporary memory for batches.

## Backgrounds and CG Creator

- **Background Creator** keeps the draft when its saved background is missing and attempts to finish pending saves when the editor closes. An unreadable folder no longer blocks the entire background library.
- **Background Generator** checks that the input image still matches the saved source and clears regeneration state after a failed run.
- **CG Creator** now counts only active CGs toward the 512-CG limit per background. Cancelled or rejected generations clean up newly written dataset files.
- Camera movement and gallery scrolling trigger fewer saves. If scene settings grow too large to reload, CG Creator warns you and keeps the last valid save.
- **MoGe** reads vertex and triangle data using the layout recorded in the GLB file. **WorldMirror** limits cached position data and restores temporary memory settings after reconstruction.

## Models and Diagnostics

- **Control Center** avoids invalidating the selected model cache when unrelated models or LoRAs change. Widgets share simultaneous catalog and download status requests and retry less often after repeated failures.
- VNCCS verifies existing managed model files against their pinned checksums when available. A mismatch leaves the file in place and reports the problem.
- Console logs now show full generation prompts, Magic Prompt input and output, sampling settings, and which models and LoRAs each node used. Set the `VNCCS` logger to `DEBUG` to see internal system prompts.

# VNCCS 3.4.5 Changelog

## CG Creator

- **Adaptive camera.** MoGe and WorldMirror can now add a fourth generated view alongside the original image and three standard views. CG Creator uses the existing MoGe depth map to score candidate angles on the CPU. It generates the extra image only when a candidate offers enough new coverage. The candidate previews and scores are saved in the model’s `reconstruction` folder.
- **MoGe reconstruction.** When using scene cameras, MoGe checks generated surfaces against the depth visible in the original view. It rejects geometry that would block a known line of sight and uses neighboring depth and color samples to fill narrow gaps. This reduces jagged foreground edges when viewing the scene from above or from the side.
- **WorldMirror reconstruction.** In **Cameras** mode, WorldMirror uses captured depth where the rendered and refined images agree. It uses matching points across views to estimate depth scale when a frame lacks captured depth. This reduces doubled contours on thin objects. **Sky mask** now defaults to off and can be enabled in WorldMirror settings.
- **Expand Scene** is available again, directly to the right of **Regenerate model**. Capture the current angle, compare the capture with the refined frame using the slider, then choose **Rebuild Scene**. The rebuilt scene can be inspected before saving or discarding it. MoGe now reuses saved visibility masks during expansion, along with capture colors and depths when available.

# VNCCS 3.4.4 Changelog

## CG Creator

- Fixed the `Extension named 'VNCCS.PoseStudio' already registered` error when opening the Pose Library. The library and radar controls now reuse the Pose Studio module loaded by ComfyUI.
- Fixed characters flipping upside down when applying a library pose in WorldMirror scenes. CG Creator converts the pose's rotation to the scene's coordinate system, preserving intentional turns and tilts.

# VNCCS 3.4.3 Changelog

## CG Creator

- Fixed 3D Factory viewer imports that could resolve to an unrelated ComfyUI extension. CG Creator now serves the installed viewer and its assets through a stable VNCCS route that works with renamed VNCCS Utils folders and preserves reverse-proxy prefixes.
- **Generate model** loads the 3D Factory viewer before submitting a reconstruction job. If the viewer fails to load, CG Creator displays the error before reconstruction starts.

# VNCCS 3.4.2 Changelog

## Model Downloads

- **CG Creator** automatically downloads MoGe 2 weights when they are first needed for a reconstruction. This applies to both MoGe and WorldMirror scenes.
- **Background Creator** shows **Missing** and **Download** on the MOSS-Image card when required files are absent. The button downloads only the missing diffusion model, text encoder, or VAE through Background Creator itself, independently of the Control Center catalog.
- **Emotions Generator** automatically downloads the default YOLOv8 face detector and SAM weights when the selected processing path needs them.
- **SeedVR2** download dialogs show live progress for the diffusion model and VAE, including the downloaded size and percentage when the total size is available.

# VNCCS 3.4.1 Changelog

## Saved Selections

- **CG Creator** and **Background Creator** now open workflows that reference a missing background. They select the first available background or leave the selection empty when the library is empty. CG Creator also clears the old scene, preview, and pending job references when it switches backgrounds.
- **Background Creator** falls back to an available source image when the saved image is missing, preserving the editor settings for that background.
- **Additional Poses** restores valid character, costume, emotion, and sprite selections. If an entry is missing, it selects the first available option at that level and resolves the dependent selections from it. Empty lists leave the corresponding selection blank.

# VNCCS 3.4.0 Changelog

VNCCS 3.4.0 adds background creation and variation generation, 3D scene composition and CG rendering, a Pose Manager with pose libraries, and a way to append poses to existing characters. This draft compares the 3.4.0 release working tree with `main` (`3.3.4`).

## Background Creator

- Added **VNCCS Background Creator** to create named backgrounds, generate or upload a source image, and edit the scene and its variants in one widget. The node outputs the source image and a list of variant prompts. Queued runs reuse a current generated preview, regenerate it when settings change, or pass through an uploaded source.
- Added scene fields for Interior or Exterior, the overall description, and the front, back, left, and right of the composition. The Background Wizard expands a short brief into those fields while retaining the selected style and scene type. Art direction, prompt enhancement, and the negative prompt have their own controls.
- Added a searchable visual library of 25 bundled background styles with WebP previews. Custom styles can be saved, edited, and given their own generated covers. Covers use the current generation settings, a square composition, and seed 0.
- Added Qwen Image 2.1 and Moss generation profiles with independent settings. The editor exposes aspect ratio, resolution in megapixels, sampler, scheduler, steps, CFG, fixed or randomized seed, and a LoRA stack. Qwen also exposes cache device and precision, with support for the Turbo checkpoint and the six-step Viggle Turbo adapter.
- Added editable variation cards for time of day, weather, and additional details. New backgrounds start with Morning, Evening, and Night cards. Variant prompts ask the model to preserve the scene, viewpoint, framing, architecture, and objects.
- Added full-size previews, in-place generation progress, and confirmed permanent deletion. The last available source remains visible while a replacement is pending. Creating a new background resets the editor to its defaults.

## Background Generator and Storage

- Added **VNCCS Background Generator**. It upscales the original with SeedVR2, generates the requested variants using the Control Center model, and optionally upscales the generated variants. The gallery shows the Original and named variants as they finish. Results are exposed as a complete background list, the upscaled source, and a variation list.
- Added regeneration from a selected stage or for an individual result. The generator reuses unaffected images and checks the source fingerprint and variant definitions before publishing a partial rerun. Only the images being written are converted for publication during a partial rerun.
- Backgrounds live under `output/VNCCS/Backgrounds`. Source images, editor settings, generated sets, models, and CG results are organized by background. Generated background sets are published as complete batches, with earlier versions retained in numbered archives.
- Added recovery for interrupted background and CG writes, migration of older background layouts, and read-only recovery for existing assets when metadata cannot be safely rewritten. A failed initial background write cleans up the empty folder so creation can be retried.
- Background edits, uploads, and deletion share a job lock with generation and CG work. Changes cannot slip in between the busy check and the write. Background generator caches now participate in the same pruning as pose generator caches.

## CG Creator and 3D Reconstruction

- Added **VNCCS CG Creator**. Select a saved background or generated variant, reconstruct it in 3D, position the camera, and generate a named CG from the captured view. Running the node outputs the selected finished CG as an image.
- CG Creator reuses the registered VNCCS Utils 3D Factory runtime and viewer. The editor supports camera navigation, field-of-view controls, recentering, and inline source and result previews. Background selection, camera, model settings, character edits, and the selected CG persist with the node.
- WorldMirror V2 generates a Gaussian splat stored as PLY. MoGe generates a textured GLB mesh. Both reconstruct from multiple views refined with Qwen Image 2.1. WorldMirror supports supplied or predicted cameras, and MoGe supports calibrated cameras or optional COLMAP estimation.
- MoGe aligns depth between views and blends the reconstructed surfaces while preserving reference coverage. QI2 refinement keeps the calibrated pixel grid aligned with its depth and masks, including when adding a view to an existing scene.
- Saved scenes can be expanded from a new camera position. Compare the captured and refined frames, rebuild the scene with the additional view, and save or discard the reconstruction preview.
- Added standalone **WorldMirror V2 Model Loader** and **WorldMirror V2 3D Reconstruction** nodes. They expose BF16, INT8 ConvRot, and INT4 ConvRot weights, optional CPU offload and low-VRAM inference, camera and depth priors, sky masking, and splat controls. Reconstruction also provides depth, normals, camera data, and masks.
- Add multiple color-coded mannequins to a scene and adjust placement, scale, rotation, pose, and lighting. Each mannequin can reference a saved character, costume, emotion, and sprite, with an optional character-specific prompt. QI2 matches each color to its corresponding sprite reference during rendering.
- Added **VNCCS Lucid Dreams QI2** to the Control Center catalog for CG rendering. CG Creator supports standard and Turbo QI2 checkpoints, Viggle Turbo, and additional LoRAs. Generated CGs also save their prompt and control images alongside the result in `output/VNCCS/QI2_CG_Dataset`.
- CG jobs report progress and can be cancelled. The widget can recover the status of a submitted job, keeps previews in place while images load, and shows the newest CGs first. Confirmed CG deletion removes the entry from the gallery while preserving the saved image. Rebuilding the model for the same source variant replaces the active model, with rollback if publication fails.

## Pose Manager and Pose Libraries

- Added **VNCCS Pose Manager**, a VNCCS-specific interface backed by the installed VNCCS Utils Pose Studio. It provides a pose grid, per-pose editors, framing and reset controls, and progress feedback for character proportion analysis.
- Pose cards use live previews that refresh during edits. Picking a library pose on a card updates that pose, and exporting waits for the current captures. Pose Manager still uses the preview lighting for rendering and omits the automatic lighting descriptions from generated pose prompts.
- Added separate libraries for individual poses and complete pose sets. The single-pose picker can load a sprite pose or capture a pose from an uploaded image. Manager repositories can be added, refreshed, enabled, disabled, and removed independently of Pose Studio's repositories.
- The set library includes **Default Male Poses** and **Default Female Poses**, with 12 poses each. Users can browse and load sets, or save the current set with a name, description, prompts, and previews. Previews can use the current mannequins or sprites from a selected character and costume. Character previews are encoded once when saving the set.
- Added support for public Hugging Face pose and pose-set repositories. Downloads use a shallow Git import with Dulwich and resolve Git LFS assets at the same revision. Sprite pose files and previews are checked against their manifest checksums. `PoseSetLibrary/` holds local sets and repository data and is excluded from Git and Registry packages.

## Additional Poses

- Added **VNCCS Additional Poses** and **VNCCS Additional Poses Generator**. Pick an existing character, costume, emotion, and active sprite as the reference, then generate extra poses into that same group. The selector uses the saved character background setting.
- New sprites are appended with unique pose filenames, preserving the existing sprites and archives. Archived versions are excluded from the reference picker. The picker refreshes after generation so the new sprites are immediately available.

## Character and Clothes Wizards

- Character Creator, Character Cloner, and Clothes Designer now use ComfyUI's native `TextGenerate` node for their Qwen wizards. They reuse the installed Qwen Image 2.1 text encoder when its matching model is available, with `Qwen3.5-4B_int8_convrot.safetensors` as the fallback in ComfyUI's text encoder directory.
- Replaced the GGUF and `llama-cpp-python` wizard runtime and removed the automatic `install.py` hook. The three wizards share the fallback model download flow, file validation, and progress feedback. Cloner sends an orientation-corrected, transparency-composited reference and extracts physical character traits from the response.
- QI2 clothing prompt enhancement now carries the character's saved art style into the outfit render. The final prompt preserves identity, face, hair, body, skin, pose, and framing. Preview cache keys include the character style so a style change invalidates the previous preview.
- Existing costume and custom style edits can be saved without a matching revision from the editor. Saving a deleted item still fails, and style preview generation still checks the style revision before saving its image.

## Generator Reliability, Control Center, and Security

- Generator stages and saved image inputs now use staged PNG batches in place of serialized PyTorch tensors. The cache supports RGB and RGBA images, 16-bit grayscale masks, and lists of references with different dimensions. A failed cache write keeps the previous complete batch available.
- Background and CG generation use the shared inference lock and retain QI2 cache settings. Supported generator runs now check the selected SeedVR2 diffusion model and VAE before queueing. Gallery tiles use a shared layout that fits the available area and retains image proportions.
- Control Center hides the download slot once a Turbo adapter is installed while keeping the model card and toggle available. If a download cannot update the installed-version record, it restores the previous model file or removes the incomplete new installation.
- Character and costume creation now use privileged `POST` requests. The release security scan checks for unsafe deserialization, automatic code installation, and file-changing operations exposed through `GET` or `HEAD` routes.

# VNCCS 3.3.4 Changelog

## Control Center updates

- Control Center now checks Comfy Registry for newer downloadable versions of VNCCS and VNCCS Utils. A newer release appears once in the module badge as `VNCCS v<installed version> is outdated`. Hover over the badge to see the target version. The refresh button checks module versions again.
- Click the badge to update that module through ComfyUI-Manager. The badge queues the exact version shown in the tooltip and disables repeat clicks while the update runs. After the update succeeds, Control Center offers to restart ComfyUI.

## Node registration

- A missing `character_presets_v2.json`, `character_styles.json`, or `anima_styles.json` no longer prevents VNCCS from loading. All 16 nodes register, and the startup log identifies the missing catalog. Character Creator can still use free-form traits and style prompts saved in workflows.
- Style Preview Test keeps its default traits when a preset group is unavailable and can generate a preview without a bundled style when the style catalog is missing.

## Package size

- Resized all 868 bundled style previews from 1024 × 1024 to 720 × 720 pixels. Their combined size fell from 84.5 MB to 46.8 MB.
- The Registry ZIP excludes the root `images/` directory used for repository artwork. With the smaller previews, the package is about 56 MB. The release check now measures the ZIP built by `comfy node pack` and blocks publication if it exceeds 100 MiB.

# VNCCS 3.3.3 Changelog

## Qwen Image 2.1

- Clothes Designer and the pose generators pass each reference to the QI2 encoder at its original dimensions. Transparent pixels are composited over white and the alpha channel is removed. A separate branch uses the first reference's aspect ratio and the selected megapixel scale to size the empty sampling latent.
- All QI2 image generation uses `resolution scale` to set the encoder's `resolution`. This applies to both Clothes Designer modes, pose generation, clothing removal, Character Creator, style previews and face crops in Emotions Generator. The encoder resolution is the square root of the target pixel count rounded to the nearest multiple of 32. In Pose Generation, a manual value takes effect only when **Override encoder resolution** is enabled.
- The pose generators use the prompt from Pose Studio for each pose and append the selected background instruction once. Clothes Generator uses the pose as image 1 and the original dressed character as image 2, even when source upscaling is enabled.
- Regenerating a single pose preserves its original reference dimensions when the saved poses have different sizes.
- Character Creator returns QI2 character sheets at their decoded dimensions and checks the preview's cache key before reusing it. Style Preview Test passes the full-resolution QI2 image to its analysis step.

## Clothing and upscaling

- Clothes Designer refreshes cached previews when reference preparation, encoder resolution or latent sizing changes. It releases the preview model after a failed run and disables costume editing, deletion and preview generation while a workflow is queued or running.
- In **Clone Clothes**, the character and clothing donor previews fit within their panels when switching modes or resizing the node. The **Replace Image** button and sprite navigation stay visible.
- Flux Klein and MiniMax H3 clothing workflows align the first reference to the sampling canvas in multiples of 32 and keep secondary references at their original dimensions.
- Character, Clone and Clothes generators save each upscaler stage as a batch of PNGs in the workflow cache. Regenerating one sprite reuses the other saved images. If a batch write fails, the previous complete batch remains available.

## Control Center, previews and logs

- Control Center resolves the catalog's model or LoRA file when several versions are installed. It can fall back to the recorded installed version when the requested file is missing.
- The Character Creator, Character Cloner and Clothes Designer wizards show progress for the request that started them. Standalone previews keep their progress separate from the queued workflow. Sprite previews show a retry message when an image fails to load.
- In Character Creator and Clothes Designer previews, the bright center of the scan line reaches the bottom edge at any supported node size.
- Generation and wizard logs include the full prompts sent to the model. QI2 reference-generation logs also show encoder resolution, target megapixels and sampling dimensions.

# VNCCS 3.3.2 Changelog

This patch release fixes incomplete model installations from node cards and removes automatic green compositing of character references before pose generation.

## Model Cards and Downloads

- Anima and Qwen Image 2.1 cards in Character Creator and Emotion Studio now check the complete selection: diffusion model, text encoder, and VAE. Downloads use the selected auxiliary models from the existing catalog and generation profile.
- Incomplete installations keep the existing **Missing** card appearance and download button until every required file is installed. Download status and progress are shown in a separate dialog without changing the card layout.
- Replaced Character Creator's missing-model alerts with a dialog listing the required files and an **Install Missing Files** action. Download dialogs show progress and errors and can be closed while downloads continue.
- Bundle downloads skip installed files and protect existing files from being overwritten during installation, including concurrent downloads.
- SeedVR model cards now download the required VAE alongside the diffusion model and show **Installed** only when both files are present.
- Fixed model-card animation updates failing when a card is displayed outside a picker.

## Pose Generation

- Removed the forced green background fill from the shared pose-generation path used by Character, Clone, and Clothes Generators. The original character reference, including its alpha channel, is passed to the generation encoder.
- Added regression coverage for RGBA reference preservation and Native transparency instructions in both batch and sequential pose generation.

# VNCCS 3.3.1 Changelog

This patch release fixes Qwen runtime installation, conflicting clothes preview actions, and sprite archive preservation. The changes below are relative to `main` (`3.3.0`).

## Qwen Runtime Installation

- Added `install.py` to install the JamePeng `llama-cpp-python` fork. Removed the plain PyPI requirement, which could not resolve the required fork version on a fresh installation.
- The installer selects a published wheel matching the operating system, Python version, and CUDA version reported by the existing PyTorch. Compatible JamePeng installations are preserved.

## Clothes Designer

- Locked the Generate Clothes and Clone Clothes tabs while a preview is running or a character/costume selection is loading. Switching modes can no longer clear the busy state and queue an extra preview.
- Prevented older preview responses from resetting the button label or unlocking controls belonging to a newer preview, restored workflow, or replacement job.
- Removed the unused clothing description scanner and redundant sampling-settings wrapper. Sampling uses the same resolved settings directly; node outputs and saved workflow fields remain unchanged.

## Control Center

- Moved catalog loading for listing and adding custom LoRAs off the HTTP event loop, keeping other requests and progress updates responsive during remote catalog downloads.
- Custom LoRA additions now refresh the registry after a catalog lookup finishes, preserving duplicate-path rejection and unique names during concurrent additions.

## Sprite Storage

- Fixed archive numbering on case-insensitive filesystems. Existing lowercase archives such as `v1` are preserved when a new generation creates its next numbered archive, preventing earlier sprites from being discarded.


# VNCCS 3.3.0 Changelog

This release modernizes the active VNCCS 3.2 pipeline, expands model-aware character styling, and hardens generation, previews, storage, and sprite selection. The changes below are relative to `main` (`3.2.5`).

## Character Creator and Styles

- Character presets, style selections, and prompt settings are now stored per generation mode, so switching between Qwen Image 2.1, Anima, and Illustrious no longer carries incompatible values between profiles.
- Added a dedicated Anima library with 510 artist styles and packaged previews.
- Anima and Illustrious can blend an optional second style. Both selected styles are serialized and included in the generated prompt; QI2 continues to use its own style-reference path.
- Added a persistent **Prompt Enhancement** switch for QI2. Disabling it sends the structured character prompt directly instead of rewriting it through text generation.

## Clothes, Sprites, and Emotions

- Clothes generation now always starts from the current `Naked` sprite, falling back only to `Original`. Existing costume outputs and version archives can no longer become generation references.
- Clothes Designer previews now follow the selected costume and current editor values without replacing the generation source contract. QI2 clothes also gained their own persistent **Prompt Enhancement** switch.
- Version archives are excluded only inside sprite batches, so archive folders such as `V1` and `V2` stay out of generation while characters or costumes named `V1` remain valid.
- Regenerating a character base now retires superseded `Original` sprites into version archives instead of leaving stale originals active.
- Emotion generation resolves the current source sprites before loading models, honors the selected pose set and per-costume sprite count, excludes archived sprites, and displays source sprites while results are pending.

## Generation and Runtime Reliability

- Generator galleries now publish previews incrementally, preserve the user's selected preview, and keep completed results visible even when UI inputs change after a run has started.
- ComfyUI interruptions now stop VNCCS generation animations and busy states. The last valid preview or source image remains visible, and incomplete results are not promoted as new output.
- Hardened preview and workflow cache invalidation, model refreshes, safetensors validation, download recovery, progress restoration, and stage diagnostics.
- Viggle LoRA loading and cleanup now use ComfyUI's native model-management lifecycle instead of maintaining a separate VNCCS unload path.
- Character, costume, and style writes now use stronger locking, atomic publication, revision checks, and stale-response guards to prevent interrupted or concurrent work from overwriting newer data.

## Background Removal and Image Processing

- `Screen Matte` is now the default chroma-key method, with improved background sampling, edge cleanup, and color-spill handling.
- Fixed H3 still-frame decoding and several alpha, chroma-key, and source-image edge cases across generators.

## Interface and Workflow Experience

- Consolidated small UI and animation fixes into the shared Sakura interaction layer: consistent controls and dialogs, smoother card and wizard reveals, stable gallery placeholders, preserved focus and scroll position, and cleaner responsive layouts without accidental overflow.
- Character Creator, Character Cloner, Clothes Designer, generators, Emotion Studio, and Control Center now share more consistent loading, empty, success, error, and interruption feedback.
- Character and costume selectors plus create, delete, preview, and generation actions are locked while their workflow is busy, preventing conflicting edits during active jobs.

## Compatibility and Cleanup

- Removed retired VNCCS 3.0 nodes, workflows, migration tools, sprite and pose editors, unused web modules, old pose presets, and bundled BEN/BiRefNet implementations. Current VNCCS 3.2 workflows remain the supported workflow set.
- Removed obsolete runtime dependencies and raised the minimum `llama-cpp-python` version to `0.3.46` for the current Qwen integration.
- **Compatibility note:** migrate any remaining VNCCS 3.0 projects with an earlier VNCCS release before upgrading, because the Migration Assistant and legacy workflow nodes are no longer shipped.

# VNCCS 3.2.5 Changelog

This patch release fixes Character Creator and style preview generation failing on a freshly started ComfyUI server. The changes below are relative to `main` (`3.2.4`).

## Character Creator Preview

- Initialized ComfyUI's preview progress context before every Character Creator and style preview, preventing `PromptServer` from raising `AttributeError: 'PromptServer' object has no attribute 'last_prompt_id'` when preview generation runs before the first queued workflow.
- The fix applies to Illustrious, Anima, and Qwen Image 2.1 previews without changing saved workflows, generation settings, or output formats.

# VNCCS 3.2.4 Changelog

This patch release fixes Qwen Image 2.1 adapter selection in Character Creator V2 and restores module update notifications in Control Center. The changes below are relative to `main` (`3.2.3`).

## Character Creator V2

- QI2 Character Overhaul now resolves its installed file from the Control Center model catalog, fixing false “not installed” errors after downloading a version with a different filename. The original adapter remains supported as a compatibility fallback.
- Versioned QI2 Character Overhaul filenames are recognized in both the UI and backend and excluded from ordinary LoRA slots, preventing duplicate application.
- QI2 Viggle Turbo now honors the selected `dmd_lora_name` and uses the Control Center catalog and active installed version instead of constructing an adapter entry with the old v0.2.1 filename. Empty or outdated saved selections fall back to the current Viggle Turbo catalog entry. This applies to Creator previews and workflow generation.

## Control Center Updates

- Restored update checks for VNCCS and VNCCS Utils against published stable releases in Comfy Registry through ComfyUI-Manager. When a newer release is available, the module badge turns amber and an update banner shows the installed and available versions.
- Green module badges now require a successful version check confirming no newer stable release. Unavailable or invalid update responses show an amber **update check unavailable** status.
- Late module-status responses are ignored after the widget is removed or a newer check starts, preventing outdated results from replacing the current status.

# VNCCS 3.2.3 Changelog

This release expands Character Creator V2's style selection into a visual library with packaged previews and persistent user styles. The changes below describe the final release compared with `main` (`3.2.2`).

## Style Library

- Replaced the style dropdown with a card showing the selected style's preview, name, short description, and reference. Clicking it opens a searchable gallery across the full Creator widget, with category filtering and an adjustable card-size slider.
- Expanded the built-in catalog from 40 to 358 styles across 13 categories. Each style includes a description, reference, and generation prompt.
- Bundled 358 square 1024×1024 WebP previews with the node. Images use the cards' dark gradient as their background and quality-90 compression to reduce storage requirements.
- Refined style prompts to describe artistic rendering while preserving the supplied character details, clothing, accessories, background, pose, and framing.

## Custom Styles and Previews

- Added a custom style editor with name, short description, reference, and prompt fields. Saved styles appear in **My styles** and can be edited and reused.
- User styles are stored separately in `character_template/character_styles.user.json`; their previews use `user_*.webp` filenames in `character_template/style_previews/`. These files are excluded from Git and packaged updates so updates preserve the user's library.
- **Generate preview** saves and renders only the edited style using the current character tags and generation settings. Previews always use seed 0 and a square head-and-shoulders portrait; **Resolution scale** controls rendering quality before resizing to a maximum of 1024×1024.
- Generated previews are saved directly inside the node's preview folder and remain available after page refreshes and backend restarts. Generation reports progress and confirms the file has been saved.
- Added a **×** button to user style cards with a deletion confirmation. Deletion removes the library entry and its preview, if present; deleting the selected style restores the default selection. Built-in styles remain protected.

## Persistence and Compatibility

- Preserved legacy style identifiers and custom prompt text when loading existing workflows. Saved selections also retain style metadata and a prompt fallback for unavailable libraries.
- Style library and preview writes use validated paths and atomic file replacement. Failed writes preserve existing files, and a preview finishing after its user style has been deleted cannot recreate an orphan image.

# VNCCS 3.2.2 Changelog

This patch release adjusts Qwen Image 2.1 Viggle Turbo sampling to help reduce visible noise and grain in generated images.

## Qwen Image 2.1 Turbo

- Changed the final raw sigma node from `0.25` to `0.35`. The built-in six-step schedule is now `1.0, 0.9375, 0.875, 0.75, 0.5, 0.35`.
- The adjustment applies to Character Creator V2 previews and all other VNCCS generation paths that use the built-in Viggle Turbo schedule.

# VNCCS 3.2.1 Changelog

This patch release fixes the `inconsistent privileged request origins` error affecting VNCCS actions when a launcher or reverse proxy rewrites request origins.

## Request Compatibility

- Fixed model downloads, custom LoRA management, and character creation being blocked by conflicting `Origin` and `Referer` headers.
- Privileged VNCCS routes now validate `Origin` when present and use `Referer` only as a fallback. The backend fix also supports older UI clients without requiring a frontend transport change. Cross-site rejection, origin-to-host validation, and the existing request-header requirements remain enforced.
- Added regression coverage for rewritten headers, older clients, Referer fallback, character creation, and rejection of untrusted or invalid origins.

# VNCCS 3.2.0 Changelog

This changelog describes the final user-visible and release-level changes in version `3.2.0` compared with `main` (`3.1.2`).
The release adds Qwen Image 2.1 and MiniMax H3 generation, expands character editing, and improves transparency, clothing, emotions, storage safety, and remote ComfyUI sessions.

## Qwen Image 2.1

- Replaced QIE2511 with the `QI2` family in Control Center and the main generation pipeline. Qwen Image 2.1 is the default Control Center family and uses native ComfyUI diffusion-model loading.
- Added the Qwen Image 2.1 INT8 ConvRot diffusion model, Qwen3-VL 8B INT8 ConvRot text encoder, QI2 VAE, and VNCCS Pose Studio QI2 LoRA to the model catalog.
- Added QI2 support to Character Creator V2, pose generation, character clothing preparation, Clothes Designer, and Emotion Studio.
- Added Viggle Turbo generation at 6 steps and CFG 1, alongside standard QI2 generation at 25 steps and CFG 3. VNCCS handles the adapter and resolution-dependent sampling schedule directly; separate Viggle custom nodes are not required.
- Added QI2 cache controls in Control Center, Character Creator, and Emotion Studio, with `auto`, `gpu`, `cpu`, and `off` device choices and `default`, `int8`, and `int4` storage precision.
- QI2 reference conditioning and output resolution are handled separately, so generation follows the requested output area and reference aspect ratio.
- QI2 clothing edits and character preparation can run without the retired QIE2511 Clothes Core LoRA.

## MiniMax H3

- Added a MiniMax H3 family to Control Center, with FP8 Scaled and INT8 ConvRot diffusion models, a Qwen3-VL 32B NVFP4 text encoder, video and audio VAEs, Pose Studio LoRA, and an 8-step Turbo LoRA.
- H3 Turbo uses a 4-step sampling preset with CFG 1.
- Added H3 pose generation and Clothes Designer generation and cloning through ComfyUI's native reference-to-video nodes. VNCCS keeps the first frame as the resulting character image.
- Added H3 body preparation for Character Cloner's Naked set, using the family-specific Clothes Core LoRA, selected resolution, and standard input prompt.
- Added an optional `audio_vae` input to Control Center for custom H3 setups. Model-family identity, audio VAE, and QI2 cache settings are preserved through VNCCS pipes.
- H3 pose jobs encode, sample, and decode their pose lists in separate phases, reducing repeated model switching. Only the required first decoded frame is retained for each pose.
- H3 pose generation, character preparation, and clothing previews use standard VAE decoding instead of tiled decoding.
- H3 per-pose logs include sampling time, dimensions, and CUDA memory usage.
- Added family-specific Pose Studio LoRA selection, including recognition of H3 helper LoRAs supplied through custom catalog entries.

## Character Creator V2

- Added a persistent framing selector with `Cowboy shot` and `Full body` options, used consistently by previews and workflow generation.
- Added 40 visual style presets across Anime Meta Styles, Anime, Animation, Artistic, and Realistic groups, plus a free-form custom style field. Styles are shared between the UI and backend through a single catalog.
- Replaced Creator's legacy tag picker with curated descriptive presets for species, skin tone, body, face, hair, eyes, and distinguishing details. The new catalog includes 61 species presets and supports multiple selections for hybrids.
- Reworked the seven character-trait fields into labeled rows with editable tag chips and a `+` preset button. Manual text, Wizard results, and preset selections update the same serialized fields immediately, including edits made before focus leaves the field.
- Species presets automatically contribute their visual anatomy to prompts in Illustrious, Anima, and QI2. Explicit character traits take priority over preset defaults; custom text and existing breast-size tags remain supported.
- Preset selection recognizes legacy aliases and combined default hair tags without rewriting saved custom text. New-character hair defaults match the descriptive catalog.
- Updated Character Wizard to use the new descriptive preset vocabulary. Character Cloner retains its separate legacy tag catalog.
- Added QI2 prompt expansion through the native `TextGenerate` node. Character fields are expanded individually, original values are retained when an expansion is missing, and application-owned framing, clothing, background, and species details are preserved.
- Visual style references are appended after QI2 prompt expansion so artist names, work references, and custom style text remain intact. Prompt construction removes redundant unit weights and reinforces a single character in a single view with an expressionless base face.
- QI2 Cowboy shot instructions specify a tight crop from the complete head to the upper thighs, with knees and feet outside the image. Prompt expansion cannot replace that framing with a full-body view or derive the base expression from other character fields.
- Added a dedicated downloadable QI2 Character Overhaul LoRA control, adjustable from 0 to 1 in increments of 0.25, with a default of 0.5. It is independent of Viggle Turbo and is excluded from ordinary LoRA slots to prevent duplicate application.
- Improved repeated QI2 previews by reloading the text encoder for each request while retaining reusable diffusion-model and VAE assets.
- Workflow execution reuses a valid saved preview or selected pose without loading generation models unnecessarily. Generation failures report the failing stage, character, node, and model family with a traceback.
- Added prompt logging for preview and workflow generation, including rewritten QI2 prompts and framing.

## Character Cloner

- Reworked race, skin, body, face, hair, eyes, and detail fields into editable tag rows with `+` buttons while retaining Cloner's existing tag catalog and skin choices.
- After a successful upload batch, Cloner offers either image analysis through the existing Wizard or manual character description. The dialog explains the importance of accurate face and eye descriptions for later emotion generation.
- Uploads and analysis results are tied to the current character and selected references; late responses cannot update a different selection or a removed node.
- Cloning preserves saved costumes and unedited character metadata, refuses to overwrite unreadable configurations, and rejects metadata belonging to another character.
- Reference input is limited to 16 images and 16,777,216 pixels for both the combined source images and the assembled grid, preventing oversized allocations.

## Resolution Controls

- Added a consistent `Resolution scale` slider from 1.0 to 4.0 MP in 0.1 MP increments across Character Creator, character and clothing generators, Clothes Designer, and QI2 face generation.
- Character Creator now uses a 9:16 canvas for all generation profiles. Legacy Anima resolution presets are converted to the new area-based setting, which is saved independently for each profile.
- Pose and clothing generation preserve the source aspect ratio and align dimensions to the active model's requirements. A scale value representing 2 MP sets total image area rather than a 2048-pixel square.
- Model changes select appropriate generation defaults, including 1.5 MP for H3 pose generation and automatic H3 clothing previews, and 1.0 MP for other pose and clothing families. QI2 face generation defaults to 2.0 MP.
- Manual resolution choices are retained separately for each model family and survive switching away and back, UI refreshes, and workflow reloads. Saved workflow settings take priority over browser backups.
- Generator synchronization follows the connected Control Center or Emotion Studio, including rerouted connections, and updates serialized state before queueing. Creator's selected profile does not override the generator's connected model family.
- SeedVR model selections and other generator settings are persisted as soon as they change, without waiting for a subsequent mouse release.

## Native Transparency and Background Handling

- Added opt-in `screen_matte` chroma keying with device-resident color matting, connected-detail cleanup, zero RGB under transparent pixels, and a local corpus benchmark. Legacy methods and Balanced defaults remain available unchanged.
- Added an `Alpha` background option to Character Creator and Clothes Designer for QI2, and a `Native` background-removal mode in the generators.
- Native mode requests transparent output directly from QI2 and bypasses chroma-key removal. Alpha is preserved through clothing references, cached previews, emotion editing, and final images.
- Upscaling in Native mode processes RGB and restores the resized source alpha afterward, preserving transparency through SeedVR2 upscaling.
- Removed GAN upscaling from all generators and GAN model display/downloads from Control Center. Upscalers now offer SeedVR and Off; workflows saved with GAN selected migrate to Off.
- Switching to QI2 selects native transparency; switching to another model restores the previous compatible background choice. Manual choices remain stable while the model family is unchanged.
- Transparent references for solid-background clothing edits are composited onto the selected green or blue background. Blue background prompts explicitly request pure blue and discourage purple, gradients, and background patterns.
- SAM analysis and SAM3 detail recovery are now disabled by default. Recovery controls are hidden when Native background mode is active.
- Native and disabled background-removal paths reuse normalized image batches and show previews from saved sprite files when available, avoiding duplicate normalization and preview encoding while still publishing final outputs.

## Clothes Designer

- Added model-aware QI2 and H3 clothing previews alongside Klein9b, with output resolution included in preview caching.
- QI2 text-based outfit generation uses an image-aware edit prompt rewriter with instructions to preserve character identity, pose, framing, rendering style, and the requested background.
- Clone Clothes uses the uploaded outfit reference directly and validates its presence before generation in both the UI and backend.
- Preview caching now accounts for the clothing reference's file contents, effective prompts, resolution, QI2 cache and Turbo settings, and edit-template changes, preventing reuse of stale outfit previews.
- Preview cache identity also includes the selected model, text encoders, VAEs, loader settings, and LoRA configuration. Custom model inputs and externally replaced pipe assets regenerate previews instead of reusing an unverifiable disk cache.
- Fixed seed handling so the selected or randomized Clothes Designer seed reaches the sampler, including seed 0. Older state without a seed inherits the pipe value.
- Restored workflow state now correctly refreshes clothing generation controls, including background and resolution, when workflows load or the connected model changes.
- Added costume deletion with confirmation. It removes the costume's metadata, generated asset directories, version archives, and unshared preview cache; `Naked` and `Original` remain protected. Failed deletion restores the previous state, and cleanup failures report where temporary files remain.
- Deletion waits for pending field saves, blocks conflicting preview operations, and refreshes the serialized selection. Late Wizard or preview responses cannot restore a deleted costume or change a newer selection.
- Custom-model previews reuse an available matching Control Center pipe. If required custom inputs are unavailable, the preview reports that explicitly instead of trying to build an incomplete setup.

## Emotion Studio and Step 3

- Added a QI2 generation profile with model, text encoder, VAE, user LoRAs, Viggle Turbo, and cache settings.
- QI2 edits emotions by detecting and cropping the face, aligning the crop, generating the expression with Qwen Image 2.1, and merging it back into the exact source region with feathered edges.
- Added QI2-specific face resolution and bounding-box controls, plus an editable emotion prompt template with an `{emotion}` placeholder. The QI2 path performs a full edit pass and uses its own controls instead of FaceDetailer denoise settings.
- QI2 face crops preserve source alpha and support both standard and Viggle Turbo sampling. Illustrious and Anima continue to use the FaceDetailer path.
- Emotion previews now show final results at full resolution with alpha preserved. Intermediate raw-result tabs and their duplicate previews have been removed.
- Emotion controls and stage tabs refresh when the connected Emotion Studio profile is restored or changed, while retaining saved bounding-box settings.
- Default face bounding-box dilation and merge feather are now 50 pixels. These defaults fill only missing settings; saved explicit values remain unchanged.
- Emotion Studio reloads changed emotion definitions and source sprite contents from disk, validates character profiles before model loading, and preserves per-pose prompts and shifted seeds during regeneration.

## Wizards and Image Analysis

- Replaced the Qwen2.5-VL wizard and analysis model with `Qwen3.5-4B-Q8_0.gguf` and its matching vision projector.
- Character and Clothes Wizards use text-only, non-thinking inference and no longer require a vision projector. Character Cloner and VL Analyzer use the Qwen3.5 vision handler with thinking disabled.
- Wizard and Cloner interfaces check model readiness before inference and offer an explicit download action for missing or invalid assets. Downloads can repair invalid GGUF files.
- Added model-specific projector discovery to avoid accidentally pairing Qwen3.5 with an unrelated projector. New downloads use `models/llm/Qwen3.5-4B`.
- Wizard inference, standalone previews, and regeneration run through a shared background worker, keeping HTTP and progress handling responsive without submitting the whole workflow. Wizard stages identify their node and request so stale results can be ignored.

## Control Center and Progress

- Control Center now exposes native UNet and custom-model choices for QI2, Klein9b, and MiniMax H3. Removed obsolete GGUF settings and the ComfyUI-GGUF setup dependency from the main UI.
- Custom LoRAs are associated with the selected model family and filtered accordingly; existing generic custom entries remain shared.
- Catalog refreshes retain packaged QI2 entries when a remote catalog is older and filter retired QIE2511 assets. The standard VNCCS catalog falls back to its packaged copy when a remote refresh fails. Catalog paths resolve correctly for linked installations and do not recreate a removed installation directory.
- Updated the Klein9b Pose Studio catalog asset to `VNCCS_PoseStudioKlein9b_V2.2.safetensors`.
- Model downloads report measured transfer progress and downloaded bytes, followed by a separate installation phase. Removed simulated progress based on elapsed time and added compatibility with multiple Hugging Face Hub progress APIs.
- Download status updates preserve focused inputs, open controls, and scroll position. Model-family tabs support keyboard navigation.
- Pose generation and character preparation report encoding, sampling, and decoding progress per image. Counts reflect the actual work being performed, including individual-image regeneration.

## Remote Sessions and Progress Recovery

- Active workflow widgets use ComfyUI's API transport for requests and media URLs, preserving launcher and reverse-proxy path prefixes. Mutable VNCCS responses are not reused from browser or proxy caches.
- Privileged requests validate browser origin metadata before parsing bodies or performing expensive work. Same-origin requests remain compatible with reverse proxies that rewrite the backend Host header.
- Browser preferences, model registries, and pending dependency installations are scoped to the backend and ComfyUI user. Generator previews, cached inputs, live pipes, and progress are also isolated by workflow and node.
- Generator stage snapshots restore missed progress and previews after reconnecting or returning to the app. Superseded responses, old runs, and snapshots from a previous server instance cannot overwrite a newer execution; terminal errors remain visible.
- Single-image regeneration retains sibling previews, per-pose prompts, and the selected preview. Normal execution and regeneration sharing a cache are serialized to avoid mixing results.
- Inactive live contexts and transient workflow caches have bounded retention. Expired results request a new generator run; final character outputs and legacy caches are preserved.

## Storage Safety

- Character configurations, preview images, and cached tensors are written through temporary files before replacement. Failed writes preserve the previous files and are reported instead of appearing successful; unreadable configurations are not treated as new characters.
- Sprite batches are prepared before publication, with rollback on failure. Full runs archive previous images into version directories, while regeneration preserves unaffected current sprites and existing archives. Post-publication cleanup failures produce warnings without discarding successfully saved output.
- Character storage updates coordinate generation, costume edits, and deletion to prevent conflicting writes or restoration of deleted metadata.
- Added stricter request, costume-field, image-path, and LoRA validation. Filesystem checks reject traversal and symbolic links that escape the allowed storage roots; costume deletion also rejects aliases to protected sprite sets.

## Widget Interaction

- Widget styles, palettes, and animation names are scoped to their owning widgets, preventing layout and color collisions between Creator, Cloner, Clothes Designer, generators, Emotion Studio, Control Center, Sprite Manager, and Pose Editor. Hover rules preserve selected-control styling.
- Shared dialogs provide accessible names, keyboard focus containment, Escape handling, and focus restoration, including nested dialogs. Preset controls and help tooltips expose accessible labels and selected states.
- Character and costume loaders ignore stale metadata and preview responses, retain the previous valid selection on load failure, and clean up listeners and polling when nodes are removed.
- Middle-mouse canvas navigation handles pointer cancellation, lost capture, focus changes, and node removal without leaving a stuck drag or interfering with embedded viewers and scrollable controls.

## Runtime and Memory

- Internal generation stages perform ComfyUI's dynamic VRAM cleanup for all model families, including character previews, clothing, emotions, and SeedVR upscaling. Cleanup also runs on failure without unloading reusable model weights; Klein and QI2 release consumed pose conditioning and latents between stages.
- Package discovery can read VNCCS metadata without a complete ComfyUI runtime. Runtime registration reports import failures explicitly and handles pre-registered namespace placeholders instead of silently exposing an empty node list.
- Native ComfyUI node invocation handles `NodeOutput` results and execution-blocking errors.

## Workflows, Compatibility, and Maintenance

- Added updated 3.2 workflows for Character Creator, Character Cloner, Character Clothes, and Character Emotions. Previous 3.0 workflows are retained under `workflows/Old`.
- Added the `VNCCS Style Preview Test` output node, which generates named preview PNGs for every catalog style using Anima or QI2.
- Added regression coverage for model-family selection, QI2 and H3 generation, prompts and presets, trait editing, resolution and settings persistence, native alpha, clothing references and deletion, emotion crops, runtime cleanup, progress recovery, proxy transport, safe storage, downloads, wizard models, widget isolation, accessibility, and package loading. CI now runs the Node.js widget tests in addition to the Python suite.
- Updated package version to `3.2.0`.
- **QIE2511 workflows require migration:** select a QI2 model and its matching assets in Control Center, or use a compatible Klein9b setup. Retired QIE2511 selections produce an explicit unsupported-model error. The standalone legacy Qwen encoder remains registered for existing independent workflows.
- **Runtime requirements:** QI2 requires ComfyUI's native Qwen Image 2.1 nodes, including text generation, conditioning, and cache support. H3 requires native MiniMax H3 reference-to-video support and both video and audio VAEs. Qwen3.5 image analysis requires a `llama-cpp-python` build exposing `Qwen35ChatHandler`.
- **Character Overhaul:** QI2 Creator's default strength requires its LoRA to be installed; set the strength to 0 to generate without it. Native Alpha backgrounds are supported only by QI2.

# VNCCS 3.1.1 Changelog

This changelog describes the final user-visible and release-level changes in version `3.1.1` compared with `main` (`3.1.0`).
The release focuses on secure model delivery, Comfy Registry compliance, and safer Control Center dependency installation.

## Headline Changes

- Hardened VNCCS for Comfy Registry security requirements and added a mandatory security gate to the release workflow.
- Model downloads are now limited to public Hugging Face repository assets and no longer accept or store access tokens.
- Control Center now respects ComfyUI-Manager installation policy, including remote-server restrictions, restart handling, and automatic installation resume.
- Removed BEN2 background-removal support and its bundled implementation.
- Updated package metadata to version `3.1.1`.

## Secure Model Downloads

- Control Center, Character Cloner, SeedVR2, QwenVL, SAM3, and background-removal model downloads now use the reviewed Hugging Face download path.
- QwenVL, SAM3, SeedVR2, and bundled background-removal assets use fixed repositories and pinned revisions where defined by VNCCS.
- Downloads explicitly disable implicit Hugging Face credential discovery.
- Removed Hugging Face and Civitai token fields, token-saving endpoints, and authentication dialogs from Control Center.
- Obsolete VNCCS token-storage files are removed automatically from both current and legacy locations.
- Direct URL and Civitai downloads are no longer supported. Control Center catalog entries must provide public `hf_repo` and `hf_path` values.
- Authentication-required assets are reported as unavailable instead of asking the user to enter a key.
- Character Cloner now uses the shared validated QwenVL asset downloader instead of maintaining a separate network download implementation.
- Removed the direct `requests` dependency from the package.

## Control Center and ComfyUI-Manager

- Dependency installation now uses ComfyUI-Manager's registered package queue and supports both current and legacy Manager APIs.
- Control Center checks Manager's active `security_level`, `network_mode`, and ComfyUI listener address before requesting an installation.
- VNCCS never lowers ComfyUI-Manager's security level automatically.
- When a non-local ComfyUI server requires `network_mode = personal_cloud`, Control Center explains the security impact and requires explicit confirmation.
- If confirmed, only the Manager `network_mode` setting is changed, the previous configuration is backed up, and the file is replaced atomically.
- Pending dependency installations survive the required restart and resume automatically when Control Center reconnects.
- Restart handling works with both current and legacy Manager endpoints and reloads the page after ComfyUI becomes available again.
- Installation progress and completion are tracked through both current task events and legacy queue-status events.
- Module status now relies on the local ComfyUI backend instead of fetching version metadata directly from GitHub.

## Runtime Hardening

- Sampler, scheduler, and SeedVR attention discovery now use direct guarded imports instead of dynamic module loading.
- Removed environment-variable overrides for QwenVL, SAM3, and background-removal download sources and revisions.
- Replaced frontend callback binding patterns with explicit receiver-preserving wrappers without changing queue hooks or widget behavior.

## Release Security Gate

- Added a fail-closed source scanner covering credential handling, raw network clients, external command execution, dynamic execution/imports, unsafe URLs, privilege escalation markers, and removed BEN2 code.
- The security scan runs before the test suite in CI and CI now runs on every push, including `main`.
- Added regression tests that verify every mandatory scanner rule and detect attempts to weaken or bypass the gate.
- Security scanner files, their tests, and the CI workflow now require project-owner review through `CODEOWNERS`.

## Compatibility Notes

- Existing public Hugging Face model downloads continue to work without configuration changes.
- Private, gated, token-authenticated, direct-URL, and Civitai catalog downloads are intentionally unsupported in `3.1.1`.
- Existing Control Center dependency installation remains available, but remote or shared ComfyUI servers may require the new explicit Manager policy confirmation and restart flow.

# VNCCS 3.1.0 Changelog

This changelog describes the changes in version `3.1.0` compared with `3.0.4`.
The release adds FLUX.2 Klein 9B support, moves SeedVR2 upscaling to native ComfyUI nodes, makes Step 3 emotion generation memory-bounded, and substantially improves chroma-key cleanup and Control Center setup.

## Headline Changes

- Added FLUX.2 Klein 9B as a complete generation family with its own model, text encoder, VAE, helper LoRAs, conditioning encoder, and Control Center profile.
- Replaced the external SeedVR2 custom-node path with ComfyUI's native SeedVR2 nodes and added guided model downloads directly to Generator Settings.
- Step 3 now lets users choose which character poses receive emotions and processes large emotion jobs in memory-bounded task batches.
- Chroma Key now removes connected and enclosed screen remnants more reliably, produces cleaner edge colors, and can optionally recover foreground details with SAM3.
- Character Creator now offers three persistent Anima resolution presets up to `1024 × 2456`.
- Control Center can install missing custom-node dependencies through ComfyUI-Manager and guide the user through the required restart.

## FLUX.2 Klein 9B

- Added a `Flux Klein9b` family tab to Control Center alongside `QIE2511`.
- Added catalog entries for the FLUX.2 Klein 9B FP8 diffusion model, Qwen 3 8B text encoder, Flux 2 VAE, VNCCS Pose Studio Klein9b LoRA, and VNCCS Clothes Core Klein9b LoRA.
- Added the `VNCCS Flux Klein Encoder` node, built from native ComfyUI conditioning nodes.
- The Klein encoder accepts text plus up to three optional reference images, scales and encodes each connected reference, validates image dimensions, and creates a correctly sized Flux 2 latent.
- Character Generator and Clothes Designer now select the Klein encoder automatically when the connected pipe uses the Klein family.
- Pose generation and clothing generation now select helper LoRAs that match the active model family instead of reusing an incompatible QIE2511 LoRA.
- Clothes Designer can trace the connected Control Center through intermediate pipe nodes and keeps its Clothes Core LoRA synchronized when the active family changes.
- Control Center stores model type, selected model, sampling parameters, and helper assets separately for each family, so switching families no longer overwrites the other family's setup.
- `CUSTOM` mode now resolves its context model from the active family: GGUF for QIE2511 and UNET for Klein9b.

## Native SeedVR2 Upscaling

- SeedVR2 now runs through the native `SeedVR2Preprocess`, `SeedVR2Conditioning`, and `SeedVR2PostProcessing` nodes included in current ComfyUI releases.
- The old custom SeedVR loader and video-upscaler nodes are no longer required by VNCCS.
- Generator Settings now shows native SeedVR2 model cards with installed, missing, downloading, and error states.
- Added one-click downloads for the official 3B, 7B, and 7B Sharp FP16 or mixed FP8/FP16 models from the pinned SeedVR2 repository revision.
- The required SeedVR2 VAE is downloaded automatically when it is not installed.
- Existing settings that reference legacy `seedvr2_ema_*` or GGUF models automatically migrate to the recommended `seedvr2_3b_fp8_e4m3fn.safetensors` model.
- SeedVR output sizing is now explicit: `target short edge` controls the shorter dimension, while `maximum edge` caps the longer dimension without changing the aspect ratio. A maximum edge of `0` disables the cap.
- Each source image is upscaled independently instead of being interpreted as a video-frame batch.
- Progress now advances per image, and previews can be appended incrementally during long runs.
- Native node availability is checked before queueing. When ComfyUI is too old, the UI identifies the missing nodes and asks the user to update and restart ComfyUI.

## Emotion Studio and Step 3

- Added a `Generate poses` selector to Emotion Studio with individual pose toggles, `SELECT ALL`, and `CLEAR ALL` actions.
- Pose selection is serialized in the workflow and restored when the workflow is reopened.
- The confirmation dialog now reports the selected emotion, costume, and pose counts together with the resulting image total.
- Only selected source poses are loaded and expanded into emotion tasks; clearing every pose blocks the queue with a clear validation message.
- Emotion tasks are now processed in small batches selected from available VRAM, system RAM, source resolution, and task count.
- Added an advanced `task_batch_size` setting. `0` chooses a safe size automatically, while manual values are capped when they exceed the detected memory budget.
- Full-resolution source sprites are loaded lazily per task instead of being decoded and duplicated for every selected emotion in advance.
- Raw results and masks are cached per item, completed output files are reused when possible, and successful cache files are preserved during later batches or regeneration.
- Generator previews are reduced in size and emitted incrementally, while full-resolution sprites continue to be saved to the character directory.
- Full-resolution output tensors are retained only when the corresponding `IMAGE` output is connected. The bundled Step 3 workflow therefore stays within the active task window instead of accumulating the entire run in memory.
- CPU and GPU caches are released between task batches, substantially reducing out-of-memory failures on large costume, pose, and emotion combinations.
- Changing the pose or emotion task list invalidates incompatible stage cache data without discarding unrelated saved character output.

## Chroma Key and SAM3 Detail Recovery

- Retuned the `soft`, `balanced`, `strong`, `aggressive`, and `maximum` cleanup presets for a safer tolerance scale and cleaner silhouettes.
- Added connected-component cleanup for screen-colored fringes and broad residual background patches connected to the image border.
- Enclosed regions that are confidently classified as background can now be removed without erasing similarly colored opaque foreground details.
- Edge decontamination now replaces screen-contaminated RGB with nearby trusted foreground colors, reducing green, blue, or red halos around hair, clothing, and outlines.
- `Despill Strength` now controls all edge color correction consistently; setting it to zero no longer leaves hidden decontamination active.
- Improved matte cleanup, foreground recovery, edge choke, and color-bleed behavior while preserving the original image dimensions and output modes.
- Added an optional `Use SAM3 Recovery Mask` input to `VNCCS Chroma Key`.
- SAM3 recovery now evaluates individual detected objects, keeps only masks with sufficient overlap with the existing foreground, and restores their interior details without manufacturing a new contour.
- SAM3 mask outputs with varying ranks, wrapper axes, object counts, or spatial resolutions are normalized automatically.
- Batch recovery runs one image at a time while keeping the model loaded, avoiding third-party tensor-stack failures when images have different detection counts.
- If SAM3 is missing, incompatible, or fails during recovery, VNCCS falls back to normal chroma keying instead of failing the generation.
- Easy SAM3 recovery is marked unsupported on macOS because its current dependencies require decord and Triton; normal chroma keying remains available there.

## Character Creator

- Added Anima resolution presets to Generator Settings:
  - `Normal`: `640 × 1536`.
  - `High`: `856 × 2048`.
  - `Maximum`: `1024 × 2456`.
- The selected Anima resolution is saved in the mode profile and restored when switching between Anima and Illustrious.
- Missing or invalid legacy resolution values safely fall back to `Normal`.
- The higher presets clearly warn that they require more VRAM and generation time.
- Automatic race, body, and skin-color hint detection now follows the documented English input vocabulary consistently.

## Control Center and Setup

- Missing dependencies can now be installed individually or with `Install all` through ComfyUI-Manager and Comfy Registry.
- Control Center supports both current and legacy ComfyUI-Manager queue APIs and reports Manager rejection or installation errors in the UI.
- Successful installations are tracked until completion, after which Control Center shows a restart-required dialog with `Later` and `Restart server` actions.
- Dependency detection now checks ComfyUI's active node registry and all configured custom-node roots instead of assuming a single installation directory.
- Platform compatibility warnings are displayed separately from missing or partially loaded dependencies.
- Model downloads now respect ComfyUI's configured folder paths for diffusion models, text encoders, VAEs, and LoRAs.
- Downloads are staged beside their final destination, validated, and installed with an atomic replacement to avoid cross-volume moves and partially visible model files.
- Download request and worker errors are surfaced in both the Control Center interface and server log.
- Mutable Control Center data such as user configuration, custom LoRA records, and installed-version records is now stored under the ComfyUI user directory when available. Existing portable-install files remain readable for compatibility.
- Family-specific assets are filtered by the active QIE2511 or Klein9b tab, while global utility assets remain shared.

## Compatibility and Maintenance

- Package metadata has been updated from `3.0.4` to `3.1.0`.
- Existing QIE2511 workflows remain the default and legacy Control Center model selections are migrated into the QIE2511 family state.
- Character Cloner's missing-source-image validation is now consistently shown in English in both the backend and UI.
- Added regression coverage for Klein conditioning, model-family state, native SeedVR sizing and downloads, Step 3 batching and pose filtering, Anima resolutions, dependency installation, and the new chroma-key recovery paths.

# VNCCS 3.0.4 Changelog

This changelog describes the changes in version `3.0.4` compared with `3.0.3`.
This release restores the missing Face Detailer denoise control in VNCCS Emotions Generator.

## Headline Changes

- The `Face Detailer Denoise` slider is visible in the Emotions Generator interface again.
- Denoise is stored as a local emotion-generation setting and is passed directly to FaceDetailer.
- The slider once again shows weak, optimal, and excessive strength zones for the active generation model.
- New Emotions Generator nodes and the bundled Step 3 workflow use a default denoise value of `0.55`.

## Emotions Generator

- Restored the dedicated `Emotion Strength` panel that was accidentally removed in `3.0.3`.
- Changing the slider now updates the serialized `face_denoise` setting instead of relying on the connected pipe value.
- Existing workflows without `face_denoise` remain compatible and receive the default value automatically.

# VNCCS 3.0.3 Changelog

This changelog describes the changes in version `3.0.3` compared with `3.0.2`.
The release focuses on complete generator configuration, safer emotion background cleanup, and more precise SAM3 detail recovery.

## Headline Changes

- Character Creator, Character Cloner, Clothes Generator, and Emotions Generator now provide a dedicated `Generator Settings` modal for their internal processing controls.
- Generator settings can be restored with `Load Defaults` and are written only after the user confirms them with `Apply`.
- Emotion generation now preserves the original sprite outside the FaceDetailer region instead of chroma-keying the complete image.
- SAM3 detail recovery now evaluates individual detected objects and rejects background objects before restoring image details.
- The bundled Step 3 Character Emotions workflow now uses the updated FaceDetailer defaults.

# VNCCS 3.0.2 Changelog

This changelog describes the changes in version `3.0.2` compared with `3.0.1`.
The release focuses on Clothes Designer preview execution, Control Center catalog freshness, and SAM3 batch stability.

## Headline Changes

- Clothes Designer previews now work with the `CUSTOM` Control Center configuration by executing the connected workflow branch, so externally supplied `MODEL`, `CLIP`, and `VAE` inputs are used correctly.
- Clothes Designer is now a valid ComfyUI partial-execution target, fixing the `Prompt has no outputs` error when generating a custom preview.
- SAM3 detail recovery now processes image batches one image at a time, fixing tensor-stack failures when different images produce different numbers of detections.
- The bundled Control Center catalog has been updated to the current model list and is automatically refreshed after a newer catalog is loaded from Hugging Face.

## Clothes Designer

- `Generate Preview` in `CUSTOM` mode now queues only the graph required to execute the connected Clothes Designer node instead of calling the standalone preview endpoint.
- Custom previews now use the model stack and settings supplied through the connected Control Center pipe.
- Preview generation waits for the `vnccs.preview.updated` event before refreshing the displayed image.
- Execution errors, interruptions, and preview timeouts are now reported by the Clothes Designer UI.
- Clothes Designer is now marked as an output node so ComfyUI accepts it as the destination of partial graph execution.

## Control Center and Model Catalog

- Updated the packaged `control_center.json` to match the current remote catalog.
- A successfully downloaded Control Center catalog is now written back to the packaged fallback file, preventing an older bundled catalog from reappearing after model updates or remote access failures.
- Packaged catalog updates use a lock and atomic file replacement so concurrent reads cannot observe a partially written JSON file.
- The packaged file is left untouched when the downloaded catalog has not changed, and synchronization failures no longer prevent Control Center from using the downloaded data.

## Chroma Key and SAM3 Recovery

- SAM3 recovery segmentation now runs separately for every image in a batch.
- This avoids `torch.stack` failures in Easy SAM3 when detection-box counts or shapes differ between batch items.
- The SAM3 model is loaded once, retained between images, and released after the final image in the batch.
- Recovered masks are normalized per image and concatenated back into the original batch order.

## Reliability and Maintenance

- Added regression coverage for atomic packaged-catalog synchronization and remote catalog refresh.
- Added checks that the bundled catalog selects Clothes Core `0.3.7` and no longer exposes the obsolete Emotion Core entry.
- Added frontend contract coverage for custom partial preview execution.
- Added a regression check that Clothes Designer remains a valid output target.
- Added batch recovery coverage that reproduces the variable-detection SAM3 failure.
- Updated test environment model-path stubs for the current Control Center behavior.
- Updated package version metadata from `3.0.1` to `3.0.2`.

# VNCCS 3.0.1 Changelog

This changelog describes the user-visible changes in version `3.0.1` compared with `3.0.0`.
It focuses on workflow behavior and UI changes, not internal refactors.

## Headline Changes

- SeedVR upscaling now exposes a color-correction selector in the generator UI.
- Emotion Studio and Character Creator V2 now use the same seed behavior as Clothes Designer: `seed = 0` can stay fixed, and randomization happens on queue only when random mode is enabled.
- Illustrious turbo mode now works consistently across Emotion Studio, Character Creator V2, and Control Center: enabling turbo sets `steps = 4` and `cfg = 1`, disabling it restores the previous values.
- Emotion Studio no longer uses a separate prompt-style selector in the widget header; prompt style is now derived automatically from the selected generation model.
- Control Center now shows Turbo LoRA as an inline selector in the `MODEL` section instead of a separate `Turbo Model` card.

## Character Generator

- Added a SeedVR color-correction selector with multiple modes such as `lab`, `adain`, `wavelet`, and `none`.
- Added help text so users can more easily switch away from `lab` when a GPU produces unwanted color shifts.

## Emotion Studio

- Removed the old top-left prompt-style selector from the widget.
- Prompt style is now chosen automatically from the selected generation mode: `Anima` mode uses the Anima prompt path, while `Illustrious` mode uses the SDXL-style prompt path.
- The seed field is now shared between Anima and Illustrious profiles so both modes show and use the same seed.
- Random seed mode now generates a new seed only when the workflow is queued, instead of rewriting the seed immediately in the UI.
- The Illustrious turbo toggle now stores the previous `steps/cfg`, switches to `4 / 1` while enabled, and restores the saved values when disabled.
- The LoRA section now stays available for both generation modes and updates its header and card set to match the active mode.

## Character Creator V2

- Seed handling now matches Clothes Designer semantics more closely.
- Default generation seed values are now initialized to `0` in fixed mode instead of being auto-randomized.
- Backend seed resolution now respects `seed_mode`, which keeps preview generation, pipe generation, and sampler execution consistent.
- The Illustrious turbo toggle now behaves like the other updated widgets: it saves previous `steps/cfg`, applies `4 / 1` while active, and restores the earlier values when turned off.

## Control Center

- `CUSTOM` pass-through mode now expects external `MODEL`, `CLIP`, and `VAE` inputs together, instead of showing the normal internal CLIP/VAE asset cards.
- Turbo LoRA has been moved into the `MODEL` block as a flat inline selector under the model and parameter area.
- The old standalone `Turbo Model` section has been removed.
- Turbo is no longer force-enabled just because `steps/cfg` happen to be `4 / 1`.
- Toggling Turbo LoRA on now saves the current `steps/cfg` and applies `4 / 1`; toggling it off restores the saved values.
- Hovering the Turbo LoRA selector no longer makes the toggle visually jump.
- Dependency/setup status can now show warning states more clearly instead of treating every non-OK condition as a hard failure.

# VNCCS 3.0.0 Changelog

This changelog describes the user-visible changes in the current branch compared with `main`.
It focuses on workflow and system behavior, not on internal code changes.

## Headline Changes

- VNCCS has moved from a collection of separate sheet-based workflows to a guided end-to-end character production pipeline.
- Models and required workflow assets can now be downloaded and checked from VNCCS Control Center instead of being installed manually step by step.
- The new pipeline is no longer locked to the old fixed 12-pose character sheet format.
- Characters are now produced and managed as individual sprites, so pose count, sprite count, and sprite dimensions can vary by workflow and by character.
- Individual generated images can be regenerated without restarting the whole workflow.

## New Workflow Structure

- VNCCS 3.0 introduces a smaller and clearer workflow set:
  - Character Creator for new characters.
  - Character Cloner for characters based on an existing image.
  - Character Clothes for outfit sets.
  - Character Emotions for expression sets.
- The old multi-step sheet workflow has been replaced by workflows that are closer to the actual creative process: create or clone a character, choose poses, generate sprites, add clothes, then add emotions.
- The old final sprite-extraction step is no longer a normal part of the flow because sprites are created directly.
- The old LoRA dataset generation workflow is no longer part of the main 3.0 production path.
- Workflow setup is less manual: the new UI widgets expose the choices users actually need instead of requiring them to edit many nodes directly.

## Control Center

- VNCCS Control Center is now the central place for preparing a workflow before generation.
- Users can choose a generation setup that matches their hardware and let Control Center download the required assets.
- Control Center shows whether required assets are already installed or missing.
- Control Center also helps detect incomplete setup, missing helper components, and authentication/token issues before the user starts a long generation.
- Generation settings such as quality, speed, optional style add-ons, and repeatability are now gathered into one shared workflow control area.
- This reduces the need to manually wire or edit many separate model and setting nodes in every workflow.

## Pose Studio

- VNCCS 3.0 workflows now use Pose Studio as the main pose authoring tool.
- Users can choose how many poses they need instead of being restricted to a fixed 12-pose sheet.
- The rest of the workflow now receives exactly the poses the user selected, which lets the pipeline work with any pose count.
- Users can create custom poses, adjust body proportions, age, height, body type, camera framing, and character proportions before generation.
- A reference image can be imported to extract or match a pose, making it easier to reproduce an existing stance.
- Pose Studio is used consistently across character creation, cloning, and clothing generation, so the same pose logic can carry through the whole project.

## Character Creation

- Character Creator V2 replaces the old first-step character setup with a more complete character design panel.
- Users can create a new character, select the generation style, and define the character from structured fields instead of editing raw prompts across the workflow.
- Tag builders are available for common character attributes, reducing prompt setup friction.
- Character Wizard can turn a natural-language character idea into structured character settings.
- The NSFW/base-clothing choice is now part of the character creation workflow instead of being handled as an afterthought.
- Generate Preview lets users test the character look before launching the full multi-pose generation.
- Preview generation can be repeated while editing tags, style, or character details, which makes iteration much faster.
- Existing generated sprites can be previewed from the creator UI, so users can quickly inspect the current character state.

## Character Cloning

- A dedicated Character Cloner workflow has been added for creating a VNCCS character from an existing image.
- Users can start from an image generated elsewhere, a downloaded character image, a screenshot, or their own art.
- The cloner can analyze the source image and help produce captions/tags instead of forcing the user to describe everything manually.
- Cloned characters use the same Pose Studio flow as newly created characters, so they can be converted into the same flexible sprite set.
- Users can optionally generate separate undressed/base sprites for cloned characters, which makes later outfit generation easier.
- Background color selection is now part of the clone workflow, helping avoid cleanup problems when the character has colors similar to the background.

## Clothing Workflow

- Character Clothes is now a dedicated workflow centered on Clothes Designer.
- Users can create as many outfit sets as they need for a character.
- Clothing is described through structured areas such as main clothes, headwear, face accessories, shoes, and extra details.
- Clothes Wizard can turn a simple clothing idea into a detailed outfit description.
- Clothes can now be cloned from a reference image, including an image of another character wearing the outfit.
- Generate Preview lets users check an outfit on the character before running the full pose set.
- Outfit details such as headwear and face accessories are carried forward so they can be respected later during emotion generation.
- The workflow can use an existing character sprite as the visual source for outfit generation, making clothing creation more consistent with the character's actual look.

## Emotion Workflow

- Emotion generation has moved into a dedicated Emotion Studio workflow.
- Users choose the character, the costumes to process, and the emotions to generate from a visual emotion library.
- Multiple costumes can be selected for emotion generation in one workflow.
- Custom emotions can be added when the built-in list does not contain the needed expression.
- Emotion generation works from the character's existing sprites instead of from a fixed sheet.
- Users can test a small subset of costumes and emotions first, then scale up once the settings look right.
- Face Detailer Denoise is exposed as an important creative control: lower values preserve the character more, higher values push the expression harder.
- Emotion prompts now take costume details into account, which helps preserve glasses, masks, hats, and other visible accessories.
- Emotion preview assets have been refreshed and moved to a lighter image format for the new visual selector.

## Sprite-Based Character Format

- Characters are now stored and used as individual transparent sprites rather than one large character sheet.
- Sprites are organized by character, costume, and emotion.
- New sprites can have different dimensions; the system normalizes canvases where needed instead of assuming every image comes from the same sheet layout.
- Generation can continue with whatever pose set the user selected, which is what makes arbitrary pose counts possible.
- Generated sprite outputs are easier to inspect, replace, and reuse outside VNCCS.
- Existing results are preserved through versioning when new output replaces an older set.
- Sprite loading and previewing now use the current sprite set directly, making the new format the default behavior across the workflow.

## Regeneration and Iteration

- VNCCS 3.0 adds regeneration for individual failed images.
- Users can regenerate a single sprite instead of rerunning the full character, clothing, or emotion workflow.
- Users can also restart generation from the part of the process that needs fixing, keeping earlier successful work intact.
- Regeneration is available from the generator UI with progress feedback.
- The workflow automatically updates the affected result after regeneration, so the user can keep iterating from the same screen.
- This is especially important for long runs with many poses, many outfits, or many emotions, where a single bad image used to waste the whole batch.

## Background Removal and Cleanup

- Background cleanup is now integrated into the main generators instead of being a separate manual concern.
- Users can choose cleanup strength presets depending on how aggressive the background removal should be.
- Detail recovery can be enabled when background removal damages important character details.
- This helps preserve eye color, clothing edges, hair details, and accessories that are close to the background color.
- Upscaling can be selected, changed, or disabled from the generator settings.
- The workflow gives stage previews and progress information so users can see where a generation currently is.
