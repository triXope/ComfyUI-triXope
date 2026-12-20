// The H3 Screenwriter's live-preview formatting, shared by the Screenwriter
// node's preview widget and the Film Auteur Studio's Write tab so the two
// previews can never drift apart: the same line detection, 55-line letter
// pages and page styling.

const DEFAULT_EMPTY_TEXT =
  "Type into raw_script above to render formatted screenplay live...";

const PAGE_STYLE = `<style>
    .screenplay-pages{display:flex;flex-direction:column;align-items:center;gap:16px;background:#303030;padding:12px 0;}
    .screenplay-page{position:relative;box-sizing:border-box;width:8.5in;height:11in;min-height:11in;padding:1in 1in 1in 1.5in;background:#fff;color:#111;overflow:hidden;box-shadow:0 2px 12px #0008;font:12pt/11.75pt 'Courier Prime','Courier New',Courier,monospace;}
    .screenplay-page-number{position:absolute;top:.5in;right:1in;font:12pt/12pt 'Courier Prime','Courier New',Courier,monospace;}
    .screenplay-page-content{margin:0;font:inherit;line-height:11.75pt;white-space:pre-wrap;overflow-wrap:anywhere;}
    @media print{.screenplay-pages{display:block;padding:0;background:#fff}.screenplay-page{margin:0;box-shadow:none;page-break-after:always;break-after:page}.screenplay-page:last-child{page-break-after:auto;break-after:auto}}
    @page{size:letter;margin:0}
  </style>`;

const escapeHtml = (text) =>
  String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

// A screenplay that is already laid out keeps its own lines. The structured
// renderer below trims each line and re-indents it, which is right for raw text
// but would remove the file's blank lines, indentation and block spacing.
function screenplayVerbatimHtml(rawText) {
  const lines = String(rawText).replace(/\r\n?/g, "\n").split("\n");
  const pages = [];
  let pageLines = [];
  let pageLineCount = 0;
  const flushPage = () => {
    if (pageLines.length) pages.push(pageLines);
    pageLines = [];
    pageLineCount = 0;
  };

  for (const line of lines) {
    // A line longer than the letter page's text width wraps; count its visual
    // lines so it cannot overflow the fixed page height.
    const count = Math.max(1, Math.ceil(line.length / 60));
    if (pageLineCount && pageLineCount + count > 55) flushPage();
    pageLines.push(line);
    pageLineCount += count;
    if (pageLineCount >= 55) flushPage();
  }
  flushPage();

  const pageMarkup = pages.map((page, index) =>
    `<section class="screenplay-page"><div class="screenplay-page-number">${index + 1}.</div><pre class="screenplay-page-content">${escapeHtml(page.join("\n"))}</pre></section>`
  ).join("");
  return `${PAGE_STYLE}<div class="screenplay-pages">${pageMarkup}</div>`;
}

export function screenplayPreviewHtml(
  rawText,
  emptyText = DEFAULT_EMPTY_TEXT,
  options = {},
) {
  if (!rawText || !rawText.trim()) {
    return `<span style="color: #666;">${emptyText}</span>`;
  }
  if (options?.preserveFormatting) {
    return screenplayVerbatimHtml(rawText);
  }

  const lines = String(rawText).split("\n");
  const pages = [];
  let pageLines = [];
  let pageLineCount = 0;
  let inCharacterContext = false;
  const sceneHeadingRe = /^(INT\.|EXT\.|INT\/EXT\.|EXT\/INT\.|INT\.\/EXT\.|EST\.)/i;
  const transitionRe = /^(FADE IN:|FADE OUT\.|CUT TO:|DISSOLVE TO:|SMASH CUT TO:|FADE TO BLACK\.)/i;
  const parentheticalRe = /^\(.*\)$/;
  const flushPage = () => {
    if (pageLines.length) pages.push(pageLines);
    pageLines = [];
    pageLineCount = 0;
  };
  const appendPreviewLine = (markup, visualLines = 1) => {
    const count = Math.max(1, visualLines);
    if (pageLineCount && pageLineCount + count > 55) flushPage();
    pageLines.push(markup);
    pageLineCount += count;
    if (pageLineCount >= 55) flushPage();
  };
  const wrappedLineCount = (line, width, indent = 0) =>
    Math.max(1, Math.ceil((line.length + indent) / width));

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) {
      inCharacterContext = false;
      appendPreviewLine('<div style="height:11.75pt;"></div>');
      continue;
    }

    const escapedLine = escapeHtml(line);
    if (sceneHeadingRe.test(line)) {
      inCharacterContext = false;
      appendPreviewLine(`<div style="font-weight:bold;text-transform:uppercase;margin-bottom:11.75pt;">${escapedLine.toUpperCase()}</div>`, wrappedLineCount(line, 60) + 1);
    } else if (transitionRe.test(line) || (line === line.toUpperCase() && line.endsWith(':'))) {
      inCharacterContext = false;
      appendPreviewLine(`<div style="text-align:right;margin:11.75pt 0;">${escapedLine.toUpperCase()}</div>`, wrappedLineCount(line, 60, 52) + 1);
    } else if (line === line.toUpperCase() && line.length < 40 && !line.endsWith('.')) {
      inCharacterContext = true;
      appendPreviewLine(`<div style="margin-left:38%;margin-top:11.75pt;">${escapedLine}</div>`, wrappedLineCount(line, 60, 28) + 1);
    } else if (parentheticalRe.test(line)) {
      appendPreviewLine(`<div style="margin-left:28%;max-width:45%;">${escapedLine}</div>`, wrappedLineCount(line, 30, 20));
    } else if (inCharacterContext) {
      appendPreviewLine(`<div style="margin-left:20%;max-width:55%;margin-bottom:11.75pt;">${escapedLine}</div>`, wrappedLineCount(line, 36, 14) + 1);
    } else {
      inCharacterContext = false;
      appendPreviewLine(`<div>${escapedLine}</div>`, wrappedLineCount(line, 60));
    }
  }
  flushPage();

  const pageMarkup = pages.map((page, index) =>
    `<section class="screenplay-page"><div class="screenplay-page-number">${index + 1}.</div><div class="screenplay-page-content">${page.join("")}</div></section>`
  ).join("");
  return `${PAGE_STYLE}<div class="screenplay-pages">${pageMarkup}</div>`;
}
