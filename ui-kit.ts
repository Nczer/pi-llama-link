// ── pi extension UI kit ─────────────────────────────────────────────────────
//
// The single authoring source for the shared look of the surfaces extensions
// draw: boxed overlays, notify one-liners, the footer status row. The README
// beside this file is the spec for what goes where, in which role, with which
// glyph — read it before adding a surface, and do not restate it in comments.
//
// VENDORED COPIES. `npm run sync:kit` copies this file to every extension as
// <ext>/ui-kit.ts, and a test in every extension fails if its copy stops
// matching this file byte for byte. Vendoring keeps a git-published extension
// (pi-halter, pi-llama-link) installable on its own. Edit HERE, never a copy:
// the sync overwrites it.

import type { ExtensionContext, Theme, ThemeColor } from "@earendil-works/pi-coding-agent";
import { matchesKey, truncateToWidth, visibleWidth } from "@earendil-works/pi-tui";

// ── Geometry (README: Geometry & overflow) ──────────────────────────────────

/** One geometry for every overlay. */
export const OVERLAY_OPTIONS = {
  anchor: "center",
  width: "80%",
  minWidth: 60,
  maxHeight: "90%",
} as const;

const ELLIPSIS = "\u2026"; // … — BMP, width 1
const COLUMN_GAP = 2;
const FLEX_MIN = 10; // a flexible column narrower than this means the table does not fit

/** Columns available to content inside a box of `width` terminal columns. */
export function contentWidth(width: number): number {
  return Math.max(1, width - 2) - 1; // side borders, then the row's leading space
}

/** Mirror pi's percentage clamp (`parseSizeValue`) for the box's own windowing. */
function maxRowsFor(termRows: number): number {
  const pct = Number.parseFloat(OVERLAY_OPTIONS.maxHeight);
  if (!Number.isFinite(pct) || termRows <= 0) return 0; // rows unknown -> no self-windowing
  return Math.max(1, Math.floor((termRows * pct) / 100));
}

// ── Pre-emption self-close ──────────────────────────────────────────────────
// A focused overlay renders on every TUI pass, but keyboard input routes to the
// FOCUSED component — so when another UI (an ask/halter prompt, a native
// selector, …) takes focus, the overlay would stay visible while being
// impossible to dismiss. Render-time check: visible but no longer focused ->
// close ourselves so the prompt underneath is reachable. getFocusedComponent()
// is a TUI class method that is NOT on the public interface; if a future pi
// removes it the check is skipped and plain Esc/q close remains.
export function makePreemptClose(tui: any, self: unknown, done: () => void): boolean {
  const getFocused = tui?.getFocusedComponent;
  if (typeof getFocused !== "function") return false;
  if (getFocused.call(tui) !== self) {
    done();
    return true; // pre-empted — the caller renders nothing this frame
  }
  return false;
}

// ── Text primitives ─────────────────────────────────────────────────────────

/** Thousands separator — stores run to five digits and columns read better
 *  grouped. Locale-free on purpose (no locale-dependent separators). */
export function n(value: number): string {
  return value.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/**
 * Word-wrap a themed line to `max` visible cells. Style-preserving: callers
 * colour the line first and wrap it after, so a naive fold leaves the line's
 * opening SGR on row 1 and its reset at the end — every continuation row falls
 * back to the terminal's default foreground and a `dim` line goes visibly
 * lighter mid-sentence. `carryStyle` moves the open codes across the break.
 * Safe with ANSI: split points are spaces and SGR sequences contain none, so a
 * break can only land before a visible char. A word wider than the box is
 * hard-broken, never dropped.
 */
export function wrapToWidth(line: string, max: number): string[] {
  if (max <= 0) return [line];
  const pieces: string[] = [];
  let current = "";
  const flush = () => {
    if (current !== "") {
      pieces.push(current);
      current = "";
    }
  };
  for (const word of line.split(" ")) {
    let candidate = word;
    const sgrAt = /\u001b\[[0-9;]*m/y;
    while (visibleWidth(candidate) > max) {
      let head = "";
      let i = 0;
      while (i < candidate.length) {
        sgrAt.lastIndex = i;
        const m = sgrAt.exec(candidate);
        if (m) {
          head += m[0];
          i += m[0].length;
          continue;
        }
        const cp = candidate.codePointAt(i)!;
        const ch = String.fromCodePoint(cp);
        // Always advance by at least one visible code point so a width-2 glyph
        // at max === 1 never produces an empty head and an infinite loop.
        if (visibleWidth(head) > 0 && visibleWidth(head + ch) > max) break;
        head += ch;
        i += ch.length;
      }
      flush();
      pieces.push(head);
      candidate = candidate.slice(i);
    }
    if (current === "") {
      current = candidate;
    } else if (visibleWidth(`${current} ${candidate}`) <= max) {
      current += ` ${candidate}`;
    } else {
      flush();
      current = candidate;
    }
  }
  flush();
  return carryStyle(pieces.length ? pieces : [""]);
}

/**
 * Give every row the style the line was in when the row before it ended:
 * re-open the codes still open at the break, close them at the end of the row.
 * Closing matters on its own — the shell pads a row and draws its border after
 * it, and an unclosed code would colour the padding and the frame too. State is
 * tracked, not blanket-applied: text that was never styled stays unstyled. Rows
 * with no SGR come back untouched.
 */
const RESET = "\u001b[0m";

/** The SGR codes still open at the end of `text` (a full reset — `0m`, `m` —
 *  clears them). Concatenated in order, so they can be replayed verbatim. */
function openSgr(text: string): string {
  let fg = "";
  let bg = "";
  let intensity = "";
  let other: string[] = [];
  for (const m of text.matchAll(/\u001b\[([0-9;]*)m/g)) {
    const raw = m[1] ?? "";
    const parts = raw === "" ? [0] : raw.split(";").map((s) => (s === "" ? 0 : Number(s)));
    for (let i = 0; i < parts.length; i++) {
      const code = parts[i]!;
      if (code === 0) {
        fg = "";
        bg = "";
        intensity = "";
        other = [];
      } else if (code === 39) {
        fg = "";
      } else if (code === 49) {
        bg = "";
      } else if (code === 22) {
        intensity = "";
      } else if (code === 1 || code === 2) {
        intensity = `\u001b[${code}m`;
      } else if ((code >= 30 && code <= 37) || (code >= 90 && code <= 97)) {
        fg = `\u001b[${code}m`;
      } else if ((code >= 40 && code <= 47) || (code >= 100 && code <= 107)) {
        bg = `\u001b[${code}m`;
      } else if (code === 38 || code === 48) {
        const mode = parts[i + 1];
        if (mode === 5 && i + 2 < parts.length) {
          const seq = `\u001b[${code};5;${parts[i + 2]}m`;
          if (code === 38) fg = seq;
          else bg = seq;
          i += 2;
        } else if (mode === 2 && i + 4 < parts.length) {
          const seq = `\u001b[${code};2;${parts[i + 2]};${parts[i + 3]};${parts[i + 4]}m`;
          if (code === 38) fg = seq;
          else bg = seq;
          i += 4;
        }
      } else if (code === 23 || code === 24 || code === 27 || code === 29) {
        const openCode = code === 23 ? 3 : code === 24 ? 4 : code === 27 ? 7 : 9;
        other = other.filter((seq) => seq !== `\u001b[${openCode}m`);
      } else {
        other.push(`\u001b[${code}m`);
      }
    }
  }
  return intensity + fg + bg + other.join("");
}

function carryStyle(rows: string[]): string[] {
  if (rows.length < 2) return rows;
  const out: string[] = [];
  let open = "";
  for (const row of rows) {
    const styled = open + row;
    open = openSgr(styled);
    out.push(open ? styled + RESET : styled);
  }
  return out;
}

/** A stat line (`Turns: 75 \u2502 Cost: \u2026`): pre-styled parts joined by a dim
 *  separator, wrapping AT the separator — never mid-part, so no fact is cut. */
export function statLine(theme: Theme, parts: string[], width: number, separator = "  \u2502  "): string[] {
  const sep = theme.fg("dim", separator);
  const out: string[] = [];
  let line = "";
  for (const part of parts) {
    const candidate = line === "" ? part : `${line}${sep}${part}`;
    if (line !== "" && visibleWidth(candidate) > width) {
      out.push(line);
      line = part;
    } else {
      line = candidate;
    }
  }
  if (line !== "") out.push(line);
  return out;
}

// ── State colour (README: Colour register) ──────────────────────────────────

export interface PressureThresholds {
  calmPct?: number; // below -> success
  warnPct?: number; // at/above -> warning
  overPct?: number; // at/above -> error
}

/** Usage percentage -> the theme role that states it. Never decorative. */
export function pressureRole(pct: number, { calmPct = 60, warnPct = 90, overPct = 100 }: PressureThresholds = {}): ThemeColor {
  if (pct >= overPct) return "error";
  if (pct >= warnPct) return "warning";
  if (pct >= calmPct) return "accent";
  return "success";
}

/** A fill bar as styled ANSI: structure (`[ ]`, the unfilled track) dim, the
 *  filled part the state colour. `width` is the whole cell, brackets included —
 *  give it the table's live flex width. */
export function bar(theme: Theme, pct: number, width: number, thresholds: PressureThresholds = {}): string {
  const track = width - 2; // the brackets
  if (track < 1) return ""; // no room for a bar: render nothing rather than a lie
  const safePct = Number.isFinite(pct) ? Math.max(0, pct) : 0;
  // A store with content must not read empty: on a short track any non-zero
  // usage gets at least one filled cell.
  const filled = Math.max(safePct > 0 ? 1 : 0, Math.min(track, Math.round((safePct / 100) * track)));
  return (
    theme.fg("dim", "[") +
    theme.fg(pressureRole(safePct, thresholds), "\u2588".repeat(filled)) +
    theme.fg("dim", "\u2591".repeat(track - filled) + "]")
  );
}

// ── Tables (README: Width policy) ───────────────────────────────────────────

export interface Column {
  header?: string;
  align?: "left" | "right";
  /** Absorbs the leftover width and truncates instead of overflowing. */
  flex?: boolean;
  /** Dropped first when the fixed columns leave too little for the flex
   *  column: lower priority goes first, ties go right-to-left. */
  drop?: number;
  /** Floor for the flex column's width. */
  min?: number;
}

export interface CellSpec {
  text: string;
  /** Theme role applied to the text; omit for primary data (terminal default). */
  role?: ThemeColor;
  bold?: boolean;
  /** The text already carries its styles (`bar()`); no role is applied. */
  styled?: boolean;
}

/** A cell: plain text (primary data), a spec, or a function of the live width
 *  of the column it lands in — that is how a bar gets its length. */
export type Cell = string | CellSpec | ((flexWidth: number) => Cell);

export interface TableSpec {
  columns: Column[];
  rows: Cell[][];
  /** Note when expendable columns had to be dropped; `null` to suppress. */
  note?: (droppedHeaders: string[]) => string | null;
}

export interface TableLayout {
  keep: number[];
  widths: Map<number, number>;
  dropped: string[];
}

function cellTextOf(cell: Cell): string {
  if (typeof cell === "function") return "";
  return typeof cell === "string" ? cell : cell.text;
}

function paintCell(theme: Theme, cell: Cell, flexWidth: number): string {
  if (typeof cell === "function") return paintCell(theme, cell(flexWidth), flexWidth);
  if (typeof cell === "string") return cell;
  let out = cell.text;
  if (!cell.styled && cell.role) out = theme.fg(cell.role, out);
  if (cell.bold) out = theme.bold(out);
  return out;
}

/** Resolve column widths from the data + the live width, dropping expendable
 *  columns from the right until the flexible column has room. Pure. */
export function layoutTable(spec: TableSpec, width: number): TableLayout {
  const cols = spec.columns;
  let keep = cols.map((_c, i) => i);
  const dropped: string[] = [];

  const natural = (i: number): number => {
    let w = visibleWidth(cols[i].header ?? "");
    for (const row of spec.rows) w = Math.max(w, visibleWidth(cellTextOf(row[i] ?? "")));
    return w;
  };

  for (;;) {
    const widths = new Map<number, number>();
    const flexes: number[] = [];
    let fixedTotal = 0;
    for (const i of keep) {
      if (cols[i].flex) {
        flexes.push(i);
        continue;
      }
      const w = natural(i);
      widths.set(i, w);
      fixedTotal += w;
    }
    const slack = width - fixedTotal - COLUMN_GAP * Math.max(0, keep.length - 1);
    const each = flexes.length ? Math.floor(slack / flexes.length) : 0;
    const minFlex = flexes.reduce((m, i) => Math.max(m, cols[i]!.min ?? FLEX_MIN), 0);
    const fits = flexes.length ? each >= minFlex : slack >= 0;
    if (fits) {
      for (const i of flexes) widths.set(i, Math.max(1, each));
      return { keep, widths, dropped };
    }

    const victimIdx = keep.reduce(
      (best, i, k) => {
        if (cols[i].drop === undefined) return best;
        if (best < 0) return k;
        const bestDrop = cols[keep[best]!]!.drop!;
        const drop = cols[i].drop!;
        if (drop !== bestDrop) return drop < bestDrop ? k : best;
        return k > best ? k : best; // tie: rightmost first
      },
      -1,
    );
    if (victimIdx < 0) {
      // Nothing expendable left: accept it and hard-truncate the emitted line.
      for (const i of flexes) widths.set(i, Math.max(1, each));
      return { keep, widths, dropped };
    }
    const victim = keep[victimIdx]!;
    keep.splice(victimIdx, 1);
    dropped.push(cols[victim]!.header ?? `column ${victim + 1}`); // reported in the order they went
  }
}

/** Render a table to lines: a dim column header, then the rows, then the
 *  dropped-columns note. Exported for callers that want the table outside the
 *  overlay shell (a raw block). */
export function renderTable(theme: Theme, spec: TableSpec, width: number): string[] {
  const { keep, widths, dropped } = layoutTable(spec, width);

  const place = (parts: (string | undefined)[], aligns: ("left" | "right")[]): string => {
    let out = "";
    parts.forEach((part, k) => {
      const w = widths.get(keep[k]!) ?? 0;
      const text = part ?? "";
      const pad = " ".repeat(Math.max(0, w - visibleWidth(text)));
      if (k) out += " ".repeat(COLUMN_GAP);
      out += aligns[k] === "right" ? pad + text : text + pad;
    });
    return truncateToWidth(out, width, ELLIPSIS, false);
  };

  const aligns = keep.map((i) => spec.columns[i]!.align ?? "left");
  const lines: string[] = [];
  if (spec.columns.some((c) => c.header)) {
    lines.push(
      place(
        keep.map((i) => {
          const w = widths.get(i) ?? 0;
          const h = spec.columns[i]!.header ?? "";
          return h ? theme.fg("dim", truncateToWidth(h, w, ELLIPSIS, false)) : "";
        }),
        aligns,
      ),
    );
  }
  for (const row of spec.rows) {
    lines.push(
      place(
        keep.map((i) => {
          const isFlex = !!spec.columns[i]!.flex;
          const w = widths.get(i) ?? 0;
          const painted = paintCell(theme, row[i] ?? "", isFlex ? w : 0);
          return isFlex ? truncateToWidth(painted, w, ELLIPSIS, true) : painted;
        }),
        aligns,
      ),
    );
  }
  if (dropped.length) {
    const note = (spec.note ?? ((d: string[]) => `not shown at this width: ${d.join(", ")}`))(dropped);
    if (note) lines.push(theme.fg("dim", note));
  }
  return lines;
}

// ── Overlay blocks ──────────────────────────────────────────────────────────

export type Block =
  | { kind: "lines"; lines: string[] }
  | { kind: "table"; spec: TableSpec }
  | { kind: "section"; header: string; body: Block[] }
  | { kind: "raw"; render: (contentWidth: number) => string[] };

/** Pre-styled prose — the kit wraps it, never cuts it. */
export const lines = (...items: string[]): Block => ({ kind: "lines", lines: items });
export const table = (spec: TableSpec): Block => ({ kind: "table", spec });
/** accent-bold header, then its own blocks (no hairline between them). */
export const section = (header: string, ...body: Block[]): Block => ({ kind: "section", header, body });
/** Escape hatch for bespoke content (a grid); the kit hands it the live width. */
export const raw = (render: (contentWidth: number) => string[]): Block => ({ kind: "raw", render });

export interface OverlaySpec {
  /** Command name, no glyph. Kit styles it accent + bold. */
  title: string;
  /** The one number the command exists for. Kit styles it muted. */
  headline: string;
  /** How to read the numbers. Kit styles it dim. */
  caveat?: string;
  /** Top-level blocks are separated by hairlines. */
  body: Block[];
  /** What the columns mean. Kit styles it dim. */
  key?: string;
}

// ── showOverlay ─────────────────────────────────────────────────────────────

interface ScrollState {
  offset: number;
  page: number;
  total: number;
}

function renderBlocks(theme: Theme, blocks: Block[], width: number): string[] {
  const out: string[] = [];
  const push = (block: Block): void => {
    switch (block.kind) {
      case "lines":
        out.push(...block.lines);
        return;
      case "table":
        out.push(...renderTable(theme, block.spec, width));
        return;
      case "section":
        out.push(theme.bold(theme.fg("accent", block.header)));
        for (const inner of block.body) push(inner);
        return;
      case "raw":
        out.push(...block.render(width));
        return;
    }
  };
  blocks.forEach((block, k) => {
    if (k) out.push(HAIRLINE);
    push(block);
  });
  return out;
}

const HAIRLINE = "---"; // resolved to a dim rule by the frame, like a marker

/** Compose the box: pinned chrome, windowed body. `state` carries the scroll. */
function frame(theme: Theme, spec: OverlaySpec, width: number, termRows: number, state: ScrollState): string[] {
  const innerW = Math.max(1, width - 2);
  const cw = innerW - 1;
  const pad = (s: string) => s + " ".repeat(Math.max(0, innerW - visibleWidth(s)));
  const vbar = theme.fg("border", "\u2502"); // │
  const row = (content: string) => vbar + pad(` ${content}`) + vbar;
  const rule = () => vbar + theme.fg("dim", "\u2500".repeat(innerW)) + vbar;

  const rawBodyRows = renderBlocks(theme, spec.body, cw);
  // Expand over-wide body rows BEFORE windowing so `page` counts actual
  // rendered terminal rows and `out.length` never exceeds `maxRows`.
  const bodyRows: string[] = [];
  for (const line of rawBodyRows) {
    if (line === HAIRLINE || line === "" || visibleWidth(line) <= cw) {
      bodyRows.push(line);
    } else {
      bodyRows.push(...wrapToWidth(line, cw));
    }
  }
  const maxRows = maxRowsFor(termRows);

  // Chrome with the optional lines on, then trimmed. The box must never outgrow
  // the cap: pi clips an over-long overlay from the top, which takes the title
  // with it — the exact failure this shell exists to prevent. Losing the caveat
  // and then the key line is the honest cost of a short terminal.
  const chrome = (withCaveat: boolean, withKey: boolean) => {
    const headLines: string[] = [
      theme.fg("border", `\u256D${"\u2500".repeat(innerW)}\u256E`), // ╭─╮
      row(theme.bold(theme.fg("accent", truncateToWidth(spec.title, cw, ELLIPSIS)))),
      row(""),
    ];
    for (const piece of wrapToWidth(theme.fg("muted", spec.headline), cw)) headLines.push(row(piece));
    if (withCaveat && spec.caveat) {
      for (const piece of wrapToWidth(theme.fg("dim", spec.caveat), cw)) headLines.push(row(piece));
    }
    headLines.push(rule());
    const footLines: string[] = [];
    if (withKey && spec.key) {
      if (bodyRows.length) footLines.push(row(""));
      for (const piece of wrapToWidth(theme.fg("dim", spec.key), cw)) footLines.push(row(piece));
    }
    footLines.push(rule());
    return { head: headLines, foot: footLines };
  };

  let page = bodyRows.length; // no cap given: the body is shown whole
  let pick = chrome(true, true);
  if (maxRows > 0) {
    for (const [withCaveat, withKey] of [[true, true], [false, true], [false, false]] as const) {
      pick = chrome(withCaveat, withKey);
      page = maxRows - (pick.head.length + pick.foot.length + 2); // + close line + bottom border
      if (page >= 1) break;
    }
  }
  const { head, foot } = pick;

  const effectivePage = Math.max(0, page);
  const maxOffset = Math.max(0, bodyRows.length - effectivePage);
  state.page = effectivePage;
  state.total = bodyRows.length;
  state.offset = Math.min(Math.max(0, state.offset), maxOffset);

  // The close line is what the user reads when the box cannot show the body, so
  // it is built to fit rather than truncated: truncateToWidth keeps the HEAD,
  // which would cut exactly the actionable tail — the "too short" explanation
  // and the `rows a–b of M · ↑↓` position. Degrade by dropping the key
  // instruction first, then the pager suffix, and truncate only as a last
  // resort (a terminal this narrow cannot show either way).
  const tooShort = maxRows > 0 && bodyRows.length > 0 && page < 1;
  const pager = `rows ${state.offset + 1}\u2013${state.offset + effectivePage} of ${bodyRows.length} \u00b7 \u2191\u2193 PgUp/PgDn`;
  let close = tooShort
    ? "Esc or q to close \u00b7 the terminal is too short for this content"
    : maxOffset
      ? `Esc or q to close \u00b7 ${pager}`
      : "Esc or q to close";
  if (visibleWidth(close) > cw) {
    if (tooShort) close = "the terminal is too short for this content";
    else if (maxOffset) {
      const position = `rows ${state.offset + 1}\u2013${state.offset + effectivePage} of ${bodyRows.length}`;
      close = visibleWidth(pager) <= cw ? pager : position;
    } else close = "";
  }
  if (close) foot.push(row(theme.fg("dim", truncateToWidth(close, cw, ELLIPSIS))));
  foot.push(theme.fg("border", `\u2570${"\u2500".repeat(innerW)}\u256F`)); // ╰─╯

  const out = [...head];
  for (let i = state.offset; i < Math.min(bodyRows.length, state.offset + effectivePage); i++) {
    const line = bodyRows[i]!;
    if (line === HAIRLINE) {
      out.push(rule());
      continue;
    }
    out.push(row(line));
  }
  out.push(...foot);
  return out;
}

/**
 * The box the overlay draws, as lines. Exported for extension suites: box
 * integrity (every line the same visible width, chrome pinned) is the thing a
 * hand-rolled box used to get wrong, and it should be assertable without a TUI.
 * `termRows` 0 means "the terminal is as tall as needed" — no windowing.
 */
export function renderOverlay(theme: Theme, spec: OverlaySpec, width: number, termRows = 0): string[] {
  return frame(theme, spec, width, termRows, { offset: 0, page: 0, total: 0 });
}

/**
 * Draw `spec` in the standard box. The kit owns the shell (anatomy 1/2/6 and
 * the section hairlines); the caller supplies content in the register. The box
 * windows its own body — pi clips an over-long overlay from the top, which
 * would take the title with it — so scrolling lives here.
 */
export async function showOverlay(ctx: ExtensionContext, spec: OverlaySpec): Promise<void> {
  if (!ctx.hasUI) return;
  const state: ScrollState = { offset: 0, page: 0, total: 0 };
  await ctx.ui.custom<void>(
    (tui, theme, _keybindings, done) => {
      const overlay = {
        handleInput(data: string) {
          if (matchesKey(data, "escape") || matchesKey(data, "q")) {
            done(undefined);
            return;
          }
          let next: number | null = null;
          if (matchesKey(data, "up")) next = state.offset - 1;
          else if (matchesKey(data, "down")) next = state.offset + 1;
          else if (matchesKey(data, "pageUp")) next = state.offset - state.page;
          else if (matchesKey(data, "pageDown")) next = state.offset + state.page;
          else if (matchesKey(data, "home")) next = 0;
          else if (matchesKey(data, "end")) next = state.total;
          if (next === null) return;
          state.offset = next;
          tui.requestRender();
        },
        render(width: number): string[] {
          if (makePreemptClose(tui, overlay, () => done(undefined))) return [];
          return frame(theme, spec, width, (tui as any)?.terminal?.rows ?? 0, state);
        },
        invalidate() {},
      };
      return overlay;
    },
    { overlay: true, overlayOptions: OVERLAY_OPTIONS },
  );
}

// ── Notify (README: Notify) ─────────────────────────────────────────────────

export type NotifyLevel = "info" | "warning" | "error";

export interface NotifyOpts {
  text: string;
  level?: NotifyLevel;
  /** Who is speaking: required when the line was not asked for, omitted for a
   *  confirmation of the command the user just typed. */
  scope?: string;
}

/** One-line notification. pi colours by level and keeps no attribution, so the
 *  scope prefix is the only way an unasked-for line names its author. The kit
 *  never hand-colours the text. */
export function notify(ctx: ExtensionContext, { text, level = "info", scope }: NotifyOpts): void {
  ctx.ui.notify(scope ? `${scope}: ${text}` : text, level);
}

// ── Footer status row (README: Footer status row) ──────────────────────────

/** Reading time for an event-shaped status; 0 keeps the line until cleared. */
export const STATUS_TTL_MS = 10_000;

/** One line, whitespace collapsed, ANSI intact — pi's own rule for the shared
 *  row. The kit applies it on the way in; the bar owner applies it again to
 *  statuses written straight through `ctx.ui.setStatus`. */
export function sanitizeStatus(text: string): string {
  return text.replace(/[\r\n\t]/g, " ").replace(/ +/g, " ").trim();
}

/** The dot a producer opens its status with. The bar owner (pi-footer) pairs it
 *  with stripStatusPrefix(): it drops the dot and joins items with its own
 *  separator. Emit and parse live in one file so the two ends cannot drift. */
export function statusPrefix(theme: Pick<Theme, "fg">): string {
  return theme.fg("dim", "\u00b7 ");
}

/** Status-key prefix for compact badges that pi-footer places on the bottom
 *  right next to the model name (e.g. `dspa • Qwen4-35B • high`). On pi's
 *  built-in footer without pi-footer, the key is hidden and the styled text
 *  falls back cleanly to the extension-status line. */
export const FOOTER_RIGHT_PREFIX = "right:";

/** Build the status key for a bottom-right footer badge. */
export function footerRightKey(id: string): string {
  return `${FOOTER_RIGHT_PREFIX}${id}`;
}

/** Whether a status key targets pi-footer's bottom-right model slot. */
export function isFooterRightKey(key: string): boolean {
  return key.startsWith(FOOTER_RIGHT_PREFIX);
}

/** Index just past the ANSI fg-codes starting at `from` (if any). */
function skipAnsi(text: string, from: number): number {
  let j = from;
  while (text.startsWith("\u001b[", j)) {
    const m = /^\u001b\[[0-9;]*m/.exec(text.slice(j));
    if (!m) break;
    j += m[0].length;
  }
  return j;
}

/** Drop a status's leading dot, theme-agnostically, without stranding the
 *  content's colour. WHERE the dot wrapper's closing reset sits is what decides
 *  the content's styling: closed right after the dot puts the content OUTSIDE
 *  the wrapper (drop the opening codes); unclosed, the wrapper EXTENDS over the
 *  content (keep them, or it renders default-fg with a dangling reset). Only a
 *  literal full reset is consumed, never another code. */
const SGR_RESET_AT = /\u001b\[(?:0*|22|39)m/y;

function consumeResetAt(text: string, from: number): number {
  SGR_RESET_AT.lastIndex = from;
  const m = SGR_RESET_AT.exec(text);
  return m ? from + m[0].length : -1;
}

export function stripStatusPrefix(text: string): string {
  const j0 = skipAnsi(text, 0);
  if (text[j0] !== "\u00b7") return text;
  const opening = text.slice(0, j0);
  let j = j0 + 1;
  let resetConsumed = false;
  const afterDot = consumeResetAt(text, j);
  if (afterDot !== -1) { j = afterDot; resetConsumed = true; }
  j = skipAnsi(text, j);
  if (text[j] === " ") j += 1;
  const afterSpace = consumeResetAt(text, j);
  if (afterSpace !== -1) { j = afterSpace; resetConsumed = true; }
  return (resetConsumed ? "" : opening) + text.slice(j);
}
/** The shared footer row drops its own tail, so a status stays short. */
export const STATUS_MAX_CELLS = 60;

export interface StatusOpts {
  ttlMs?: number;
  tone?: ThemeColor;
  maxCells?: number;
  /** Name the parts this extension shows, in precedence order: the first slot
   *  declared owns the row while it is up. Slots set without being declared land
   *  last — a status line must never crash the host over a typo. */
  slots?: string[];
}

export interface StatusRowHandle {
  /** `slot` names one part of this extension's status; the slot declared first
   *  has precedence when several are up. `null` takes the part down. */
  set(ctx: ExtensionContext | undefined, slot: string, text: string | null, opts?: StatusOpts): void;
  /** Session boundary: cancel the clocks and drop the texts WITHOUT painting —
   *  pi clears extension statuses itself when it replaces a session. */
  clear(): void;
}

/** A ctx can be dead: pi invalidates it on newSession/fork/switchSession/
 *  reload and every accessor throws, which inside a bare timer callback becomes
 *  an uncaughtException. pi exposes no liveness flag, and `render` is the only
 *  touch point, so the probe lives there and the setters stay free of it. */
function liveUI(ctx: ExtensionContext | undefined) {
  try {
    return ctx?.hasUI ? ctx.ui : undefined;
  } catch {
    return undefined;
  }
}

type Timer = ReturnType<typeof setTimeout>;

interface StatusPart {
  text: string | null;
  timer: Timer | null;
  tone?: ThemeColor;
  maxCells?: number;
}

/**
 * Own one footer status key: parts with per-part clocks, precedence by declared
 * slot order, width budget, tone rule, TTL, liveness probe. The extension keeps
 * its own state machine and never calls setStatus itself.
 */
export function statusRow(key: string, defaults: StatusOpts = {}): StatusRowHandle {
  const parts = new Map<string, StatusPart>();
  for (const slot of defaults.slots ?? []) parts.set(slot, { text: null, timer: null });
  let lastCtx: ExtensionContext | undefined;

  const paint = (ctx: ExtensionContext | undefined): void => {
    const ui = liveUI(ctx);
    if (!ui) return;
    try {
      const theme = ui.theme;
      for (const part of parts.values()) {
        if (part.text === null) continue;
        const tone = part.tone ?? defaults.tone ?? "dim";
        const budget = part.maxCells ?? defaults.maxCells ?? STATUS_MAX_CELLS;
        const text = truncateToWidth(part.text, budget, ELLIPSIS, false);
        // pi-footer drops this dot with stripStatusPrefix() when it joins the row.
        ui.setStatus(key, `${statusPrefix(theme)}${theme.fg(tone, text)}`);
        return;
      }
      ui.setStatus(key, undefined);
    } catch {
      /* ctx was invalidated between liveUI() and setStatus() */
    }
  };

  return {
    set(ctx, slot, text, opts) {
      if (ctx) lastCtx = ctx;
      const part: StatusPart = parts.get(slot) ?? { text: null, timer: null };
      if (part.timer) clearTimeout(part.timer);
      part.timer = null;
      const clean = text === null ? null : sanitizeStatus(text) || null;
      part.text = clean;
      part.tone = opts?.tone;
      part.maxCells = opts?.maxCells;
      parts.set(slot, part); // an existing key keeps its precedence position
      if (clean !== null) {
        const ttl = opts?.ttlMs ?? defaults.ttlMs ?? STATUS_TTL_MS;
        if (ttl > 0) {
          part.timer = setTimeout(() => {
            part.timer = null;
            part.text = null;
            paint(ctx ?? lastCtx);
          }, ttl);
          part.timer.unref?.(); // a status line must not keep a quitting process alive
        }
      }
      paint(ctx ?? lastCtx);
    },
    clear() {
      for (const part of parts.values()) {
        if (part.timer) clearTimeout(part.timer);
        part.timer = null;
        part.text = null;
      }
      lastCtx = undefined;
    },
  };
}
