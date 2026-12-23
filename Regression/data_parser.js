// Turns whatever format someone pasted/saved into clean { headers, columns }
// data ready for the regression program.
//
// Handles three input shapes:
//   1. Desmos-style lists, e.g.  \left[1,2,3\right]  (one per line, first = X, second = Y, ...),
//      or the same with plain brackets: population = [1, 2, 3]
//   2. A table with a header row: "time,value" then "1,10.2" etc. (comma, tab, or space separated)
//   3. A table with no header row (falls back to generic names x1, x2, ...)

// Desmos range shorthand. Two forms:
//   1. "16...75" (just start...end) meaning the whole integer sequence
//      16,17,18,...,75 (counts down if the second number is smaller).
//   2. "2026,2025.9167...1991.55" (start,secondTerm...end) where the GAP
//      between the first two terms sets the step -- e.g. monthly dates
//      counting down by 1/12 each time, not by 1. Some people write
//      "16,...75" (comma right before the dots) for form 1 -- treated the
//      same as "16...75" before matching.
//
// NUM below matches decimals, not just integers -- an earlier version
// only matched \d+ (no decimal point), which on a form-2 range like
// "2026,2025.9167...1991.55" grabbed just the digit runs touching "..."
// (9167 and 1991, ignoring the decimal points entirely) and expanded THAT
// as if it were its own integer range -- generating a 7000+ entry garbage
// countdown from 9167 to 1991 spliced into the middle of real year data
// (confirmed directly on a real "congress poll" dataset: 413 of its 415
// X values came out as that corrupted countdown, with only the first two,
// 2026 and 2025.9167, being the real years anyone entered).
function expandRanges(listContent) {
  // Commas on either side of the dots are optional: "16,...75", "16...,75" and "1,...,41" all mean the same as "16...75".
  const normalized = listContent.replace(/,\s*\.\.\./g, '...').replace(/\.\.\.\s*,/g, '...');
  const NUM = '-?\\d+(?:\\.\\d+)?';
  const rangeRe = new RegExp(`(?:(${NUM})\\s*,\\s*)?(${NUM})\\s*\\.\\.\\.\\s*(${NUM})`, 'g');
  return normalized.replace(rangeRe, (fullMatch, startStr, secondStr, endStr) => {
    const second = parseFloat(secondStr);
    const end = parseFloat(endStr);
    let start, step;
    if (startStr !== undefined) {
      // Form 2: the step is the gap between the first two terms, not
      // always +/-1 -- a list can count by any amount.
      start = parseFloat(startStr);
      step = second - start;
      if (step === 0) return fullMatch; // zero step can't be expanded -- leave the text as-is rather than loop forever
    } else {
      // Form 1: no second term to infer a step from, so this always meant
      // plain +/-1 integer counting.
      start = second;
      step = start <= end ? 1 : -1;
    }
    const count = Math.round((end - start) / step);
    if (!Number.isFinite(count) || count < 0 || count > 1000000) return fullMatch; // not a sane range -- leave it alone rather than generate something absurd
    const seq = [];
    for (let i = 0; i <= count; i++) seq.push(start + i * step);
    return seq.join(',');
  });
}

// Turns \frac{A}{B} into ((A)/(B)) so it can go through the plain-arithmetic
// evaluator below. Handles nested fractions by repeating until none are left.
function convertFractions(s) {
  let prev;
  do {
    prev = s;
    s = s.replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, '(($1)/($2))');
  } while (s !== prev);
  return s;
}

// Desmos LaTeX carries spacing commands (\ , \, , \; , \quad) that people's
// copy/pasted sums sometimes keep, e.g. "271.3\ +13.2". Strip them — they're
// just whitespace, not part of the number.
function stripLatexSpacing(s) {
  return s.replace(/\\(quad|qquad|[ ,;])/g, ' ');
}

// "\left(" / "\right)" are just LaTeX's auto-sized parens — same meaning as
// plain "(" / ")", but our evaluator only recognizes the plain form.
function stripLatexParens(s) {
  return s.replace(/\\left\(/g, '(').replace(/\\right\)/g, ')');
}

// Desmos allows implicit multiplication like ".5(3.25+3.2)" (no "*"
// needed) — JS doesn't, so insert the "*" wherever a number or ")" is
// immediately followed by "(".
function insertImplicitMultiplication(s) {
  return s.replace(/([\d)])\s*\(/g, '$1*(');
}

// Runs a token through every LaTeX-to-arithmetic cleanup step, then
// evaluates it as a plain expression. Only digits/+-*/()./spaces are ever
// allowed through to Function(), so nothing else — no matter what odd LaTeX
// survives cleanup — can execute. Returns NaN if it isn't a valid expression.
function evaluateScalarExpression(raw) {
  let s = stripLatexParens(raw);
  s = convertFractions(s);
  s = insertImplicitMultiplication(s);
  s = stripLatexSpacing(s).trim();
  if (!s) return NaN;
  if (/^[-+*/().\d\s]+$/.test(s)) {
    try {
      const val = Function(`"use strict"; return (${s});`)();
      if (Number.isFinite(val)) return val;
    } catch (e) { /* not a valid expression, fall through */ }
  }
  return NaN;
}

// A list entry can be a plain number, or a small arithmetic expression
// Desmos evaluates on the fly (e.g. "100-72", a fraction, or "100-72\ ").
function evaluateNumberToken(raw) {
  const trimmed = raw.trim();
  if (!trimmed) return NaN;
  if (/^-?[\d.]+(e-?\d+)?$/i.test(trimmed)) return parseFloat(trimmed);
  // Evaluate the *untrimmed* string — trimming first could eat a trailing
  // LaTeX-spacing backslash's space and leave a bare, unmatched backslash.
  return evaluateScalarExpression(raw);
}

function normalizeLabel(label) {
  return label ? label.replace(/[{}]/g, '').toLowerCase() : null;
}

// A list can reference another list's length instead of a literal count,
// e.g. "1...\operatorname{count}\left(y_1\right)" (Desmos's way of writing
// "1 through however many Y values there are"). `labels` gives each list's
// assigned variable name where one was written (e.g. "y_1=\left[...\right]"),
// parallel to rawContents — used to match the count() reference to the
// *specific* list it names, since a block can hold more than 2 lists (an
// unrelated extra list shouldn't be mistaken for the referenced one). Falls
// back to the first resolvable sibling list only when no name matches.
function resolveCountReferences(rawContents, labels) {
  const hasCountRef = c => /\\operatorname\{count\}|count\s*\(/i.test(c);
  const countRefName = c => {
    const m = c.match(/\\operatorname\{count\}\\left\(([\s\S]*?)\\right\)/i) || c.match(/count\s*\(([^)]*)\)/i);
    return m ? normalizeLabel(m[1].trim()) : null;
  };

  const lengths = rawContents.map(content => {
    if (hasCountRef(content)) return null;
    const expanded = expandRanges(content);
    const nums = expanded.split(',').map(evaluateNumberToken).filter(n => Number.isFinite(n));
    return nums.length || null;
  });

  const fallbackLength = lengths.find(l => l !== null);

  return rawContents.map((content, i) => {
    if (!hasCountRef(content)) return content;

    const wantedName = countRefName(content);
    let resolvedLength = fallbackLength;
    if (wantedName) {
      const namedIndex = labels.findIndex((label, j) => normalizeLabel(label) === wantedName && lengths[j] !== null);
      if (namedIndex !== -1) resolvedLength = lengths[namedIndex];
    }
    if (resolvedLength === undefined) return content;

    return content
      .replace(/\\operatorname\{count\}\\left\([\s\S]*?\\right\)/gi, String(resolvedLength))
      .replace(/count\s*\([^)]*\)/gi, String(resolvedLength));
  });
}

// A whole list can have an operation applied to it right after the closing
// bracket, e.g. "\left[...\right]-x_1" (subtract another list, element by
// element) or "\left[...\right]\cdot \frac{1}{3.3}" (scale every value by a
// number). `suffix` is whatever text follows the bracket on the same line.
function applyListSuffix(nums, suffix, i, lists, labels) {
  const s = (suffix || '').trim();
  if (!s) return nums;

  // Element-wise +/- another named list, e.g. "-x_1" or "+ y_2".
  let m = s.match(/^([+-])\s*([a-zA-Z]_?\{?\d*\}?)\s*$/);
  if (m) {
    const wantedName = normalizeLabel(m[2]);
    let otherIdx = labels.findIndex((label, j) => j !== i && normalizeLabel(label) === wantedName);
    // Fall back to the positional x/y convention (first list = x, second =
    // y) when the referenced list was never explicitly labeled.
    if (otherIdx === -1) {
      if (wantedName.startsWith('x') && i !== 0) otherIdx = 0;
      else if (wantedName.startsWith('y') && i !== 1 && lists.length > 1) otherIdx = 1;
    }
    if (otherIdx !== -1 && lists[otherIdx]) {
      const other = lists[otherIdx];
      const sign = m[1] === '-' ? -1 : 1;
      const len = Math.min(nums.length, other.length);
      return nums.slice(0, len).map((v, k) => v + sign * other[k]);
    }
  }

  // Scalar multiply/divide, e.g. "\cdot \frac{1}{3.3}", "* 2", "/ 4".
  m = s.match(/^(?:\\cdot|\*)\s*(.+)$/) || s.match(/^\/\s*(.+)$/);
  if (m) {
    const scalar = evaluateScalarExpression(m[1]);
    if (Number.isFinite(scalar)) {
      const isDivide = s.startsWith('/');
      return nums.map(v => (isDivide ? v / scalar : v * scalar));
    }
  }

  // Scalar add/subtract a plain number, e.g. "+ 5", "- 2.3".
  m = s.match(/^([+-])\s*(.+)$/);
  if (m) {
    const scalar = evaluateScalarExpression(m[2]);
    if (Number.isFinite(scalar)) {
      const sign = m[1] === '-' ? -1 : 1;
      return nums.map(v => v + sign * scalar);
    }
  }

  return nums; // unrecognized suffix — leave the list as-is
}

// A plain-bracket list line, e.g. "population = [6000000, 5600000, ...]" or just
// "[1, 2, 3]" -- same data as the Desmos \left[...\right] form, minus the LaTeX.
// Matched only at the START of a line so a CSV row is never mistaken for one.
const PLAIN_LIST_LINE = /^\s*(?:[A-Za-z_][\w]*\s*=\s*)?\[[^\]]*\]/;
function isListLine(line) { return line.includes('\\left[') || PLAIN_LIST_LINE.test(line); }

function parseDesmosLists(text) {
  // Capture an optional "name=" right before each list, e.g. "y_1=\left[...\right]"
  // or "x_{1}=\left[...\right]" — used to resolve count(y_1)-style references below.
  // Text with no \left[ lists at all falls back to plain [ ... ] lists (see
  // PLAIN_LIST_LINE). Plain names like "population" or "year" are NOT kept as
  // labels unless they look like x/y/x_1 -- a name that merely starts with "y"
  // (year, yield) must not be mistaken for the Y list; position decides then.
  const plain = !text.includes('\\left[');
  const re = plain
    ? /(?:^|\n)[ \t]*(?:([A-Za-z_]\w*)\s*=\s*)?\[([^\]]*)\]/g
    : /(?:([a-zA-Z]_?\{?\d*\}?)\s*=\s*)?\\left\[([^\]]*)\\right\]/g;
  const rawContents = [];
  const labels = [];
  const suffixes = [];
  let m;
  while ((m = re.exec(text)) !== null) {
    labels.push(m[1] && (!plain || /^[xy]_?\{?\d*\}?$/i.test(m[1])) ? m[1] : null);
    rawContents.push(m[2]);
    suffixes.push(text.slice(re.lastIndex).split('\n')[0]);
  }

  const resolved = resolveCountReferences(rawContents, labels);

  let lists = resolved.map(content => {
    const expanded = expandRanges(content);
    return expanded.split(',').map(evaluateNumberToken).filter(n => Number.isFinite(n));
  });

  lists = lists.map((nums, i) => applyListSuffix(nums, suffixes[i], i, lists, labels));

  // Keep only non-empty lists, dropping the matching label alongside each
  // dropped list so the two arrays stay lined up by index.
  const keptLists = [];
  const keptLabels = [];
  lists.forEach((nums, i) => {
    if (nums.length) { keptLists.push(nums); keptLabels.push(labels[i]); }
  });

  return { lists: keptLists, labels: keptLabels };
}

function splitLine(line) {
  const delim = line.includes(',') ? ',' : line.includes('\t') ? '\t' : /\s+/;
  return line.split(delim).map(v => v.trim()).filter(v => v.length);
}

function looksNumeric(v) {
  return v.length > 0 && Number.isFinite(parseFloat(v)) && /^-?[\d.]+(e-?\d+)?$/i.test(v);
}

// Dates as X. An ISO date column (2020-01-31, 2020/01/31, optionally with a time like 2020-01-31 14:30)
// becomes "days since the earliest date", so uneven gaps (weekends, missing months) keep their real
// spacing. Only year-first formats are read: 01/02/2020 can't be told apart from 02/01/2020.
const ISO_DATE = /^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?)?(?:Z|[+-]\d{2}:?\d{2})?$/;
function parseDateToDays(v) {
  const m = ISO_DATE.exec(v);
  if (!m) return NaN;
  const [y, mo, d, h = 0, mi = 0, se = 0] = m.slice(1).map(q => (q === undefined ? 0 : Number(q)));
  if (mo < 1 || mo > 12 || d < 1 || d > 31 || h > 23 || mi > 59 || se > 59) return NaN;
  const t = Date.UTC(y, mo - 1, d, h, mi, se);
  const back = new Date(t);
  if (back.getUTCMonth() !== mo - 1) return NaN; // 2020-02-31 and similar
  return t / 86400000;
}

function parseTable(text) {
  const lines = text.trim().split(/\r?\n/).filter(l => l.trim().length);
  if (!lines.length) return null;

  const firstRow = splitLine(lines[0]);
  const firstRowIsHeader = firstRow.some(v => !looksNumeric(v));

  let headers, dataLines;
  if (firstRowIsHeader) {
    headers = firstRow;
    dataLines = lines.slice(1);
  } else {
    headers = firstRow.map((_, i) => `x${i + 1}`);
    dataLines = lines;
  }

  const rows = dataLines.map(splitLine).filter(r => r.length === headers.length);
  if (!rows.length) return null;

  // A real-world CSV (e.g. one downloaded straight off Kaggle) routinely
  // mixes numeric columns with text ones — dates, addresses, categories
  // like "Male"/"Bachelors". Rejecting the whole table over a single
  // non-numeric column would make most real CSVs unusable here; instead,
  // just drop the columns that aren't fully numeric and keep the rest —
  // exactly the columns a regression could actually use anyway.
  //
  // Column numeric-ness is checked with looksNumeric on the raw strings,
  // NOT parseFloat(v) + Number.isFinite — parseFloat silently truncates at
  // the first non-numeric character ("2014-05-02" -> 2014), which would
  // let a date/ID-like column sneak through as if it were real numeric
  // data, quietly corrupting whatever it gets used for. looksNumeric
  // requires the ENTIRE string to be a number.
  //
  // A column only needs to be MOSTLY numeric to be kept, not 100% — a
  // real dataset (e.g. a variogram output with a handful of "nan" bins
  // where a distance bucket had too few pairs) can have a stray bad value
  // or two in an otherwise perfectly good numeric column. Requiring every
  // single value would nuke the whole column over a few holes; instead,
  // keep any column that's at least 90% numeric, and let the few bad
  // values become NaN (the row-level filtering every caller already does —
  // e.g. regression.html's Number.isFinite check — quietly skips just
  // those specific rows for whatever uses that column, same as it already
  // does for a blank/malformed cell in an otherwise fine row).
  const NUMERIC_COLUMN_THRESHOLD = 0.9;
  const numericIdx = headers
    .map((h, i) => i)
    .filter(i => rows.filter(r => looksNumeric(r[i])).length / rows.length >= NUMERIC_COLUMN_THRESHOLD);

  const dateIdx = headers
    .map((h, i) => i)
    .filter(i => !numericIdx.includes(i) && rows.filter(r => Number.isFinite(parseDateToDays(r[i]))).length / rows.length >= NUMERIC_COLUMN_THRESHOLD);
  const keepIdx = [...numericIdx, ...dateIdx].sort((a, b) => a - b);
  if (keepIdx.length < 2) return null;

  const headersOut = keepIdx.map(i => {
    if (!dateIdx.includes(i)) return headers[i];
    const days = rows.map(r => parseDateToDays(r[i])).filter(Number.isFinite);
    return `${headers[i]} (days since ${new Date(Math.min(...days) * 86400000).toISOString().slice(0, 10)})`;
  });
  const columnsOut = keepIdx.map(i => {
    if (!dateIdx.includes(i)) return rows.map(r => (looksNumeric(r[i]) ? parseFloat(r[i]) : NaN));
    const days = rows.map(r => parseDateToDays(r[i]));
    const origin = Math.floor(Math.min(...days.filter(Number.isFinite)));
    return days.map(d => (Number.isFinite(d) ? d - origin : NaN));
  });

  return { headers: headersOut, columns: columnsOut };
}

// Some saved files carry a leading row-number column (e.g. "1\t<list>"),
// left over from copy/pasting a Desmos list. Strip it — but only on lines
// that actually contain a Desmos list, so a plain CSV row like "1,-23112"
// (a legitimate integer X value) is never mistaken for an index prefix.
function stripLeadingIndexColumn(text) {
  return text
    .split(/\r?\n/)
    .map(line => (line.includes('\\left[') ? line.replace(/^\d+\s*[\t,]\s*/, '') : line))
    .join('\n');
}

// A block can start with a plain title/label line, with no blank line
// separating it from the data below (e.g. "Experiment 1" then "time,value").
// Detect that by comparing the title candidate's field count against the
// next real data line's field count, using whatever delimiter that data
// line uses — a genuine header/data row will match; a title won't.
function extractTitle(block) {
  const lines = block.split(/\r?\n/);
  if (lines.length < 2) return { title: null, body: block };
  const first = lines[0].trim();
  if (!first || isListLine(first)) return { title: null, body: block };

  const nextLine = lines.slice(1).find(l => l.trim().length);
  if (!nextLine) return { title: null, body: block };

  if (isListLine(nextLine)) {
    return { title: first, body: lines.slice(1).join('\n') };
  }

  const delim = nextLine.includes(',') ? ',' : nextLine.includes('\t') ? '\t' : /\s+/;
  const firstFields = splitLine(first).length ? first.split(delim).map(v => v.trim()).filter(v => v.length) : [];
  const nextFields = nextLine.split(delim).map(v => v.trim()).filter(v => v.length);

  if (firstFields.length !== nextFields.length) {
    return { title: first, body: lines.slice(1).join('\n') };
  }
  return { title: null, body: block };
}

function parseInput(rawBlock) {
  const { title, body } = extractTitle(rawBlock);
  const text = stripLeadingIndexColumn(body);

  const { lists: desmosLists, labels: desmosLabels } = parseDesmosLists(text);
  if (desmosLists.length >= 2) {
    // Prefer the actually-labeled x_N/y_N pair over plain position, so an
    // unrelated extra list in the same block (a stray middle list, say)
    // can't get mistaken for X or Y — and can't shrink them by truncation.
    const xIdx = desmosLabels.findIndex(l => normalizeLabel(l) && normalizeLabel(l).startsWith('x'));
    const yIdx = desmosLabels.findIndex(l => normalizeLabel(l) && normalizeLabel(l).startsWith('y'));
    const primaryX = xIdx !== -1 ? xIdx : 0;
    const primaryY = yIdx !== -1 && yIdx !== primaryX ? yIdx : (primaryX === 1 ? 0 : 1);

    const order = [primaryX, primaryY, ...desmosLists.map((_, i) => i).filter(i => i !== primaryX && i !== primaryY)];
    const orderedLists = order.map(i => desmosLists[i]);

    // The X/Y pair drives the row count; any other list in the block just
    // rides along truncated to match, since it isn't used in the fit.
    const pairLen = Math.min(orderedLists[0].length, orderedLists[1].length);
    const columns = orderedLists.map(l => l.slice(0, pairLen));
    const headers = columns.map((_, i) => (i === 0 ? 'x' : i === 1 ? 'y' : `list${i + 1}`));
    return { headers, columns, source: 'desmos-lists', title };
  }

  const table = parseTable(text);
  if (table) return { ...table, source: 'table', title };

  throw new Error('Could not recognize the data format. Expected a CSV/table, Desmos-style \\left[...\\right] lists, or plain name = [...] lists.');
}

// A file can hold several unrelated groups of lists, separated by one or
// more blank lines. Each group is parsed independently (its own X/Y/etc.
// lists), so unrelated datasets never get mixed together.
function parseGroups(rawText) {
  const blocks = rawText
    .split(/\r?\n\s*\r?\n/)
    .map(b => b.trim())
    .filter(b => b.length);

  if (!blocks.length) throw new Error('No data found.');

  const groups = [];
  const errors = [];
  blocks.forEach((block, i) => {
    try {
      groups.push(parseInput(block));
    } catch (e) {
      errors.push(`Group ${i + 1}: ${e.message}`);
    }
  });

  if (!groups.length) throw new Error(errors.join('\n'));
  return { groups, errors };
}

const DataParser = { parseInput, parseGroups, parseDateToDays };
if (typeof module !== 'undefined' && module.exports) {
  module.exports = DataParser;
} else {
  window.DataParser = DataParser;
}
