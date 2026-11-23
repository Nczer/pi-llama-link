/**
 * sampling.ts: value validation, level exposure/clamping (mirroring pi),
 * merge order, and the modelOverrides editor. No file or network access.
 */
import { describe, it, expect } from "vitest";
import {
  SAMPLING_KEYS,
  serverSamplingDefaults,
  parseSamplingValue,
  exposedLevels,
  clampLevel,
  type Level,
  effectiveLevel,
  effectiveSampling,
  readOverride,
  composeOverride,
  setSampling,
  carriesSampling,
  isOverride,
  keyProvenance,
  formatKeyItem,
  formatTargetItem,
  formatSampling,
  samplingStatusLine,
  switchNote,
  num,
  type Tuning,
} from "../sampling";

describe("serverSamplingDefaults", () => {
  it("cherry-picks the tuned keys out of /props params", () => {
    expect(
      serverSamplingDefaults({
        default_generation_settings: { params: { temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05, seed: 42, samplers: ["greedy"] } },
      }),
    ).toEqual({ temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05 });
  });
  it("normalizes the float32 artifacts /props emits (0.95f → 0.949999988079071)", () => {
    expect(
      serverSamplingDefaults({
        default_generation_settings: { params: { temperature: 1, top_p: 0.949999988079071, top_k: 20, min_p: 0.05000000074505806 } },
      }),
    ).toEqual({ temperature: 1, top_p: 0.95, top_k: 20, min_p: 0.05 });
  });
  it("missing / non-numeric params → undefined", () => {
    expect(serverSamplingDefaults(undefined)).toBeUndefined();
    expect(serverSamplingDefaults({ default_generation_settings: {} })).toBeUndefined();
    expect(serverSamplingDefaults({ default_generation_settings: { params: { seed: 1 } } })).toBeUndefined();
  });
});

describe("parseSamplingValue", () => {
  it("accepts in-range values, including 0 where it is meaningful", () => {
    expect(parseSamplingValue("temperature", "0")).toEqual({ value: 0 });
    expect(parseSamplingValue("temperature", " 1.2 ")).toEqual({ value: 1.2 });
    expect(parseSamplingValue("top_p", "1")).toEqual({ value: 1 });
    expect(parseSamplingValue("top_k", "0")).toEqual({ value: 0 });
    expect(parseSamplingValue("min_p", "0")).toEqual({ value: 0 });
  });
  it("rejects out-of-range, non-numeric and fractional top_k", () => {
    expect(parseSamplingValue("temperature", "-0.2").error).toContain("greedy");
    expect(parseSamplingValue("top_p", "0").error).toContain("no truncation");
    expect(parseSamplingValue("top_p", "1.5").error).toContain("top_p");
    expect(parseSamplingValue("top_k", "2.5").error).toContain("whole number");
    expect(parseSamplingValue("top_k", "-1").error).toContain("whole number");
    expect(parseSamplingValue("min_p", "2").error).toContain("min_p");
    expect(parseSamplingValue("min_p", "abc").error).toContain("expected a number");
    expect(parseSamplingValue("temperature", "NaN").error).toContain("expected a number");
    expect(parseSamplingValue("temperature", "").error).toContain("expected a number");
  });
  it("every key validates with a key-appropriate value", () => {
    expect(parseSamplingValue("temperature", "0.5").value).toBe(0.5);
    expect(parseSamplingValue("top_p", "0.5").value).toBe(0.5);
    expect(parseSamplingValue("top_k", "5").value).toBe(5);
    expect(parseSamplingValue("min_p", "0.5").value).toBe(0.5);
  });
});

// pi's own rule (models.ts): no reasoning → ["off"]; xhigh/max need an explicit
// thinkingLevelMap entry; null removes a level.
const fullModel = { reasoning: true, thinkingLevelMap: { xhigh: "xhigh", max: "max" } };
const reasoningModel = { reasoning: true };
const flatModel = { reasoning: false };

describe("exposedLevels", () => {
  it("non-reasoning model → off only", () => expect(exposedLevels(flatModel)).toEqual(["off"]));
  it("reasoning without a map → no xhigh/max", () =>
    expect(exposedLevels(reasoningModel)).toEqual(["off", "minimal", "low", "medium", "high"]));
  it("map with null entries removes levels", () =>
    expect(exposedLevels({ reasoning: true, thinkingLevelMap: { minimal: null, low: null, max: "max" } })).toEqual([
      "off", "medium", "high", "max",
    ]));
  it("full map → all seven levels", () =>
    expect(exposedLevels(fullModel)).toEqual(["off", "minimal", "low", "medium", "high", "xhigh", "max"]));
});

describe("clampLevel", () => {
  it("climbs first, then descends (pi's search order)", () => {
    const supported: Level[] = ["off", "low", "high"];
    expect(clampLevel("medium", supported)).toBe("high");
    expect(clampLevel("max", supported)).toBe("high");
    expect(clampLevel("minimal", supported)).toBe("low");
    expect(clampLevel("high", supported)).toBe("high");
  });
  it("unknown level → first supported", () => {
    expect(clampLevel("ultra" as any, ["low", "high"])).toBe("low");
    expect(clampLevel("high", [])).toBe("off");
  });
});

describe("effectiveLevel", () => {
  const settings = {
    defaultThinkingLevel: "medium",
    modelThinkingLevels: { "local-1/m1": "xhigh", "local-1/m2": "max" },
  };
  it("per-model default wins over the global one", () => {
    expect(effectiveLevel(fullModel, "local-1", "m1", settings, "low")).toEqual({
      level: "xhigh",
      source: "per-model default",
    });
  });
  it("global default, then the current session level", () => {
    expect(effectiveLevel(fullModel, "local-1", "nope", settings, "low").source).toBe("global default");
    expect(effectiveLevel(fullModel, "local-1", "nope", {}, "low")).toEqual({
      level: "low",
      source: "current session",
    });
  });
  it("reports the level pi actually runs when settings ask for an unexposed one", () => {
    // m2 asks for "max", the model does not expose it → pi clamps down to high
    expect(effectiveLevel(reasoningModel, "local-1", "m2", settings, "low")).toEqual({
      level: "high",
      source: "per-model default",
      clampedFrom: "max",
    });
    // non-reasoning model: everything collapses to "off"
    expect(effectiveLevel(flatModel, "local-1", "m1", settings, "low").level).toBe("off");
  });
});

describe("effectiveSampling", () => {
  const server = { temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05 };
  const tuning: Tuning = {
    samplingParams: { temperature: 1.0, top_p: 0.9 },
    samplingParamsByThinkingLevel: { off: { temperature: 0.2 } },
  };
  it("server < flat < level (pi's merge order)", () => {
    expect(effectiveSampling(undefined, tuning, server, "high")).toEqual({
      temperature: 1.0, top_p: 0.9, top_k: 40, min_p: 0.05,
    });
    expect(effectiveSampling(undefined, tuning, server, "off")).toEqual({
      temperature: 0.2, top_p: 0.9, top_k: 40, min_p: 0.05,
    });
  });
  it("a hand-written modelOverrides entry wins over the baked tuning", () => {
    expect(effectiveSampling({ samplingParams: { top_p: 0.5 } }, tuning, server, "high")).toEqual({
      temperature: 1.0, top_p: 0.5, top_k: 40, min_p: 0.05,
    });
  });
  it("nothing configured → the server's own values", () => {
    expect(effectiveSampling(undefined, undefined, server, "low")).toEqual(server);
    expect(effectiveSampling(undefined, undefined, undefined, "low")).toEqual({});
  });
});

describe("setSampling", () => {
  const base = (): { id: string; sampling: { temperature: number }; tuning?: Record<string, unknown> } =>
    ({ id: "m1", sampling: { temperature: 0.8 } });

  it("writes a flat value into entry.tuning", () => {
    const e = base();
    expect(setSampling(e, "all", "top_k", 20)).toBe(true);
    expect(e.tuning).toEqual({ samplingParams: { top_k: 20 } });
    expect(e.sampling).toEqual({ temperature: 0.8 }); // the server-defaults baseline is untouched
  });
  it("creates the tuning block when the entry has none", () => {
    const e: any = { id: "m1" };
    setSampling(e, "high", "min_p", 0.1);
    expect(e.tuning).toEqual({ samplingParamsByThinkingLevel: { high: { min_p: 0.1 } } });
  });
  it("clearing a level key prunes the empty level and then the container", () => {
    const e = base();
    setSampling(e, "off", "temperature", 0.2);
    expect(e.tuning).toEqual({ samplingParamsByThinkingLevel: { off: { temperature: 0.2 } } });
    setSampling(e, "off", "temperature", undefined);
    expect(e.tuning).toBeUndefined();
  });
  it("a tuning left with nothing is deleted, sibling keys are kept", () => {
    const e: any = { id: "m1", thinking: { levels: ["low"] }, tuning: { samplingParams: { temperature: 1 } } };
    setSampling(e, "all", "temperature", undefined);
    expect(e).toEqual({ id: "m1", thinking: { levels: ["low"] } });
  });
  it("reports no change when the value is already there (no needless write)", () => {
    const e = base();
    (e as any).tuning = { samplingParams: { top_k: 20 } };
    const snapshot = JSON.parse(JSON.stringify(e));
    expect(setSampling(e, "all", "top_k", 20)).toBe(false);
    expect(JSON.stringify(e)).toBe(JSON.stringify(snapshot));
  });
  it("reports no change when there is nothing to clear", () => {
    const e = base();
    const snapshot = JSON.parse(JSON.stringify(e));
    expect(setSampling(e, "high", "top_k", undefined)).toBe(false);
    expect(JSON.stringify(e)).toBe(JSON.stringify(snapshot));
  });
  it("sibling keys (thinking, contextWindow, the display baseline) are never touched", () => {
    const e: any = { id: "m1", contextWindow: 4096, sampling: { top_k: 40 }, tuning: { samplingParams: { top_k: 20 } } };
    setSampling(e, "all", "top_k", undefined);
    expect(e).toEqual({ id: "m1", contextWindow: 4096, sampling: { top_k: 40 } });
  });
});

describe("composeOverride", () => {
  const tuning: Tuning = {
    samplingParams: { temperature: 1, top_p: 0.9 },
    samplingParamsByThinkingLevel: { off: { temperature: 0.2, top_k: 40 } },
  };
  it("the hand-written override wins per key, per level, on top of the tuning", () => {
    expect(composeOverride({
      samplingParams: { top_p: 0.8 },
      samplingParamsByThinkingLevel: { off: { temperature: 0.4 } },
    }, tuning)).toEqual({
      samplingParams: { temperature: 1, top_p: 0.8 },
      samplingParamsByThinkingLevel: { off: { temperature: 0.4, top_k: 40 } },
    });
  });
  it("empty on both sides → empty object (pruned)", () => {
    expect(composeOverride(undefined, undefined)).toEqual({});
    expect(composeOverride({ samplingParams: {} }, { samplingParamsByThinkingLevel: { off: {} } })).toEqual({});
  });
  it("nothing on one side → the other passes through", () => {
    expect(composeOverride(undefined, { samplingParams: { top_k: 20 } })).toEqual({ samplingParams: { top_k: 20 } });
  });
});

describe("provenance labels", () => {
  const override: Tuning = {
    samplingParams: { temperature: 0.7, top_p: 0.9 },
    samplingParamsByThinkingLevel: { high: { temperature: 0.2 } },
  };
  const tuning: Tuning = {
    samplingParams: { top_k: 20 },
    samplingParamsByThinkingLevel: { low: { top_p: 0.5 } },
  };
  const server = { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05 };

  it("keyProvenance names the layer a value comes from (override > tuning > server)", () => {
    expect(keyProvenance(override, tuning, server, "high", "temperature")).toEqual({ source: "override", value: 0.2 });
    expect(keyProvenance(override, tuning, server, "low", "top_p")).toEqual({ source: "override-global", value: 0.9 });
    // no override → the tuning layers
    expect(keyProvenance(undefined, tuning, server, "low", "top_p")).toEqual({ source: "level", value: 0.5 });
    expect(keyProvenance(undefined, tuning, server, "high", "top_k")).toEqual({ source: "global", value: 20 });
    expect(keyProvenance(undefined, tuning, server, "high", "min_p")).toEqual({ source: "server", value: 0.05 });
    expect(keyProvenance(undefined, undefined, undefined, "low", "min_p")).toEqual({ source: "unset" });
    // the global target never reports a level's own value
    expect(keyProvenance(override, tuning, server, "all", "temperature")).toEqual({ source: "override-global", value: 0.7 });
    expect(keyProvenance(undefined, tuning, server, "all", "top_p")).toEqual({ source: "server", value: 0.95 });
  });

  it("isOverride marks the two hand-written-override sources only", () => {
    expect(isOverride("override")).toBe(true);
    expect(isOverride("override-global")).toBe(true);
    expect(isOverride("level")).toBe(false);
    expect(isOverride("global")).toBe(false);
    expect(isOverride("server")).toBe(false);
    expect(isOverride("unset")).toBe(false);
  });

  it("a level that inherits says so instead of repeating the number as its own", () => {
    expect(formatKeyItem("high", "temperature", keyProvenance(override, tuning, server, "high", "temperature")))
      .toBe("temperature = 0.20 (override, this level)");
    expect(formatKeyItem("low", "top_p", keyProvenance(override, tuning, server, "low", "top_p")))
      .toBe("top_p = 0.90 (override, all levels)");
    expect(formatKeyItem("low", "top_p", keyProvenance(undefined, tuning, server, "low", "top_p")))
      .toBe("top_p = 0.50 (this level)");
    expect(formatKeyItem("high", "top_k", keyProvenance(undefined, tuning, server, "high", "top_k")))
      .toBe("top_k = 20 (same as global)");
    expect(formatKeyItem("high", "min_p", keyProvenance(undefined, tuning, server, "high", "min_p")))
      .toBe("min_p = 0.05 (server)");
    expect(formatKeyItem("low", "min_p", keyProvenance(undefined, undefined, undefined, "low", "min_p")))
      .toBe("min_p — unset");
    // inside the global list the same value is labelled global, not "same as global"
    expect(formatKeyItem("all", "top_k", keyProvenance(undefined, tuning, server, "all", "top_k")))
      .toBe("top_k = 20 (global)");
  });

  it("target items show what each target contributes, not the merged result", () => {
    expect(formatTargetItem("all", override)).toBe("all levels (global) — set: temp 0.70 · top_p 0.90");
    expect(formatTargetItem("high", override)).toBe("high — own: temp 0.20");
    expect(formatTargetItem("low", override)).toBe("low — same as global");
    expect(formatTargetItem("all", undefined)).toBe("all levels (global) — nothing set");
  });
});

describe("readOverride / carriesSampling", () => {
  it("readOverride returns both containers (missing → undefined fields)", () => {
    const config = { providers: { "local-1": { modelOverrides: { m1: { samplingParams: { top_k: 20 } } } } } };
    expect(readOverride(config, "local-1", "m1")).toEqual({ samplingParams: { top_k: 20 }, samplingParamsByThinkingLevel: undefined });
    expect(readOverride(config, "local-1", "nope")).toBeUndefined();
    expect(readOverride({}, "local-1", "m1")).toBeUndefined();
  });
  it("carriesSampling", () => {
    expect(carriesSampling({ samplingParamsByThinkingLevel: { off: {} } })).toBe(true);
    expect(carriesSampling({ contextWindow: 1 })).toBe(false);
    expect(carriesSampling(undefined)).toBe(false);
  });
});

describe("formatting", () => {
  it("num: integers stay plain, decimals get 2 places", () => {
    expect(num(40)).toBe("40");
    expect(num(0.8)).toBe("0.80");
    expect(num(1)).toBe("1");
  });
  it("formatSampling: fixed key order, llama-link short labels", () => {
    expect(formatSampling({ min_p: 0.05, top_k: 40, temperature: 0.8 })).toBe("temp 0.80 · top_k 40 · min_p 0.05");
    expect(formatSampling({})).toBe("");
  });
  it("samplingStatusLine names the source of the values (takes the composed tuning)", () => {
    const server = { temperature: 0.8, top_k: 40 };
    expect(samplingStatusLine({}, server, "off"))
      .toBe("Sampling [off]: temp 0.80 · top_k 40 (server defaults)");
    expect(samplingStatusLine({ samplingParams: { top_k: 20 } }, server, "off"))
      .toBe("Sampling [off]: temp 0.80 · top_k 20");
    expect(samplingStatusLine({ samplingParamsByThinkingLevel: { high: { min_p: 0.1 } } }, server, "high"))
      .toBe("Sampling [high]: temp 0.80 · top_k 40 · min_p 0.10");
    expect(samplingStatusLine({}, undefined, "low"))
      .toBe("Sampling [low]: server values unknown (the model has not answered /props yet)");
  });
  it("switchNote flags when the running level is not the settings value", () => {
    // same level, no clamping: nothing to note
    expect(switchNote("xhigh", "xhigh", "current session")).toBeUndefined();
    // running level differs from the stored default a (re)selection would apply
    expect(switchNote("xhigh", "low", "per-model default")).toBe("model default low");
    expect(switchNote("xhigh", "low", "global default")).toBe("default low");
    // running level is a clamped settings value
    expect(switchNote("high", "high", "per-model default", "xhigh")).toBe("← xhigh");
    expect(switchNote("low", "high", "per-model default", "xhigh")).toBe("model default high");
  });
  it("samplingStatusLine resolves values at the live level and notes switch divergence", () => {
    const server = { temperature: 0.8 };
    expect(samplingStatusLine({}, server, "xhigh"))
      .toBe("Sampling [xhigh]: temp 0.80 (server defaults)");
    // running at xhigh, but the stored per-model default a (re)selection would apply is low
    expect(samplingStatusLine({}, server, "xhigh", switchNote("xhigh", "low", "per-model default")))
      .toBe("Sampling [xhigh · model default low]: temp 0.80 (server defaults)");
    // running level is a clamped settings value
    expect(samplingStatusLine({}, server, "high", switchNote("high", "high", "current session", "xhigh")))
      .toBe("Sampling [high ← xhigh]: temp 0.80 (server defaults)");
  });
});
