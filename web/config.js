// App-specific configuration. Everything else in web/ is shared with WARD.
// Parameter defaults are read from the Python dataclass at start-up, so the
// CLI and the web app can never disagree about them.
export default {
  id: "mellan",
  name: "MELLAN",
  tagline: "Copperplate portrait engraving",
  pyFile: "copperplate_engraving.py",
  pyModule: "copperplate_engraving",
  pyParams: "EngravingParams",
  pyRender: "engrave_portrait",
  outputSuffix: "copperplate",
  busyText: "Engraving…",
  params: [
    { key: "line_period", label: "Line spacing", min: 4, max: 14, step: 0.5, unit: "px",
      help: "Higher is bolder, lower is finer, banknote-like" },
    { key: "warp_strength", label: "Relief warp", min: 0, max: 40, step: 1, unit: "px",
      help: "How strongly lines bend over the face" },
    { key: "shadow_lift", label: "Shadow lift", min: 0, max: 1, step: 0.05,
      help: "Opens up dark cheeks and clothing" },
    { key: "crosshatch_threshold", label: "Cross-hatch from", min: 0.2, max: 0.85, step: 0.01,
      help: "Darkness where diamond cross-hatching starts" },
    { key: "vignette", label: "Oval vignette", type: "toggle" },
    { key: "deep_shadow_threshold", label: "Deep-shadow hatch from", min: 0.4, max: 0.9, step: 0.01,
      advanced: true, help: "Darkness where the third screen starts" },
    { key: "primary_angle", label: "Line angle", min: -45, max: 45, step: 1, unit: "°", advanced: true },
    { key: "bg_angle", label: "Background angle", min: -90, max: 90, step: 1, unit: "°", advanced: true },
    { key: "burin_noise", label: "Burin wobble", min: 0, max: 4, step: 0.1, unit: "px", advanced: true },
    { key: "work_dim", label: "Resolution", min: 800, max: 2400, step: 100, unit: "px", advanced: true,
      help: "Longest edge of the output" },
    { key: "seed", label: "Seed", min: 0, max: 99, step: 1, advanced: true },
  ],
};
