import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";
import { createWidgetContext } from "./widget_context.mjs";

const source = name => readFileSync(new URL(`../web/${name}.js`, import.meta.url), "utf8");
const between = (text, start, end) => {
    const offset = text.indexOf(start);
    const limit = text.indexOf(end, offset);
    assert.ok(offset >= 0 && limit > offset, start);
    return text.slice(offset, limit);
};
const guards = between(source("vnccs_common"), "export function registerCleanup", "// ── DOM Widget Width Sync")
    .replaceAll("export ", "");
const creator = source("vnccs_character_creator_v2");
// The profile restore lives beside the character load path, so that is the unit under test.
const restoreBlock = between(creator, "const beginCharacterRequest = createRequestGuard(node);",
    "let currentInitializationSelection");

const MODE_DEFAULTS = {
    illustrious: { aesthetics: "masterpiece, best quality", negative_prompt: "bad quality", style: "none" },
    anima: { aesthetics: "anime", negative_prompt: "bad quality", style: "none" },
    qi2: { aesthetics: "", negative_prompt: "bad quality", style: "none" },
    "ideogram4.6": { aesthetics: "", negative_prompt: "bad quality", style: "none" },
};

const setup = () => {
    const state = {
        character_info: {
            name: "Base 2", aesthetics: "masterpiece", negative_prompt: "authored negative",
            style: "none", custom_style: "", style_prompt: "authored style prompt", style_label: "None",
            style_description: "", style_reference: "", secondary_style: null,
        },
        gen_settings: {
            generation_mode: "qi2",
            diffusion_model_name: "qwen_image_2.1_turbo_int8_convrot.safetensors",
            steps: 8, cfg: 1.0, seed: 0,
            mode_settings: { qi2: { diffusion_model_name: "qwen_image_2.1_turbo_int8_convrot.safetensors" } },
        },
    };
    const applied = [];
    const context = createWidgetContext({
        node: {}, state, console,
        MODE_SETTING_KEYS: { illustrious: [], anima: [], qi2: [], "ideogram4.6": [] },
        MODE_PROMPT_DEFAULTS: MODE_DEFAULTS,
        STYLE_PROMPT_KEYS: JSON.parse(creator.match(/const STYLE_PROMPT_KEYS = (\[[^\n]+\]);/)[1]),
        cloneSettingsValue: value => JSON.parse(JSON.stringify(value)),
        applyGenerationProfile: mode => applied.push(mode),
        applyPromptModeToFields() {},
        syncGenerationControls() {},
        refreshGenerationModeUI() {},
        syncBackgroundForGenerationMode() {},
    });
    vm.runInContext(`${guards}\n${restoreBlock}\nglobalThis.applyStored = applyStoredGenerationSettings;`, context);
    return { state, applied, apply: stored => context.applyStored(stored) };
};

const storedProfile = () => ({
    generation_mode: "illustrious",
    mode_settings: {
        illustrious: { ckpt_name: "Illustrious/ILFlatMix.safetensors", steps: 20, cfg: 8.0, seed: 8518246223909,
            lora_stack: [{ name: "IL/character.safetensors", strength: 0.8 }] },
        qi2: { diffusion_model_name: "qwen_image_2.1_turbo_int8_convrot.safetensors", steps: 8, cfg: 1.0 },
    },
});

test("a stored profile switches the node to the character's own mode and model", () => {
    const h = setup();
    assert.equal(h.apply(storedProfile()), true);
    assert.equal(h.state.gen_settings.generation_mode, "illustrious");
    assert.deepEqual(h.applied, ["illustrious"]);
    const profile = h.state.gen_settings.mode_settings.illustrious;
    assert.equal(profile.ckpt_name, "Illustrious/ILFlatMix.safetensors");
    assert.equal(profile.seed, 8518246223909);
    assert.equal(profile.steps, 20);
    assert.equal(profile.cfg, 8.0);
    assert.deepEqual(profile.lora_stack, [{ name: "IL/character.safetensors", strength: 0.8 }]);
});

test("restoring does not overwrite the character's authored prompt fields", () => {
    const h = setup();
    h.apply(storedProfile());
    assert.equal(h.state.character_info.aesthetics, "masterpiece");
    assert.equal(h.state.character_info.negative_prompt, "authored negative");
    assert.equal(h.state.character_info.style_prompt, "authored style prompt");
});

test("every stored mode is kept, so switching tabs later stays faithful", () => {
    const h = setup();
    h.apply(storedProfile());
    assert.equal(h.state.gen_settings.mode_settings.qi2.diffusion_model_name,
        "qwen_image_2.1_turbo_int8_convrot.safetensors");
});

test("characters without a profile are left alone", () => {
    for (const value of [null, undefined, {}, { generation_mode: "not-a-mode" }, "broken"]) {
        const h = setup();
        assert.equal(h.apply(value), false);
        assert.equal(h.state.gen_settings.generation_mode, "qi2");
        assert.deepEqual(h.applied, []);
    }
});
