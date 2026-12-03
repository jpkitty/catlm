import { Marked, type Tokens } from "marked";
import hljs from "highlight.js/lib/core";

// Selective grammar registration to keep bundle size & memory minimal.
import bash from "highlight.js/lib/languages/bash";
import c from "highlight.js/lib/languages/c";
import cpp from "highlight.js/lib/languages/cpp";
import css from "highlight.js/lib/languages/css";
import diff from "highlight.js/lib/languages/diff";
import go from "highlight.js/lib/languages/go";
import javascript from "highlight.js/lib/languages/javascript";
import json from "highlight.js/lib/languages/json";
import markdown from "highlight.js/lib/languages/markdown";
import python from "highlight.js/lib/languages/python";
import rust from "highlight.js/lib/languages/rust";
import sql from "highlight.js/lib/languages/sql";
import typescript from "highlight.js/lib/languages/typescript";
import xml from "highlight.js/lib/languages/xml";
import yaml from "highlight.js/lib/languages/yaml";

hljs.registerLanguage("bash", bash);
hljs.registerLanguage("sh", bash);
hljs.registerLanguage("shell", bash);
hljs.registerLanguage("c", c);
hljs.registerLanguage("cpp", cpp);
hljs.registerLanguage("cxx", cpp);
hljs.registerLanguage("css", css);
hljs.registerLanguage("diff", diff);
hljs.registerLanguage("go", go);
hljs.registerLanguage("javascript", javascript);
hljs.registerLanguage("js", javascript);
hljs.registerLanguage("json", json);
hljs.registerLanguage("markdown", markdown);
hljs.registerLanguage("md", markdown);
hljs.registerLanguage("python", python);
hljs.registerLanguage("py", python);
hljs.registerLanguage("rust", rust);
hljs.registerLanguage("rs", rust);
hljs.registerLanguage("sql", sql);
hljs.registerLanguage("typescript", typescript);
hljs.registerLanguage("ts", typescript);
hljs.registerLanguage("xml", xml);
hljs.registerLanguage("html", xml);
hljs.registerLanguage("yaml", yaml);
hljs.registerLanguage("yml", yaml);

export interface SplitMarkdownResult {
  /** Completed top-level blocks that will never change while streaming continues. */
  frozen: string[];
  /** Currently streaming tail block (including any unclosed fenced code block). */
  active: string;
}

export function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function sanitizeHref(href: string | null | undefined): string | null {
  if (!href) return null;
  const trimmed = href.trim();
  if (/^(https?:|mailto:|#)/i.test(trimmed)) {
    return trimmed;
  }
  return null;
}

const markedInstance = new Marked({
  gfm: true,
  breaks: true,
  renderer: {
    // Escape raw HTML emitted by LLMs to prevent XSS in the WebView.
    html(token: Tokens.HTML | Tokens.Tag): string {
      return escapeHtml(token.raw);
    },

    link(token: Tokens.Link): string {
      const text = this.parser.parseInline(token.tokens);
      const safe = sanitizeHref(token.href);
      if (!safe) {
        return text;
      }
      const titleAttr = token.title ? ` title="${escapeHtml(token.title)}"` : "";
      return `<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer"${titleAttr}>${text}</a>`;
    },

    code(token: Tokens.Code): string {
      const rawLang = (token.lang ?? "").trim().split(/\s+/)[0]?.toLowerCase() ?? "";
      let highlighted: string;
      let displayLang = rawLang || "text";

      if (rawLang && hljs.getLanguage(rawLang)) {
        try {
          highlighted = hljs.highlight(token.text, {
            language: rawLang,
            ignoreIllegals: true,
          }).value;
        } catch {
          highlighted = escapeHtml(token.text);
        }
      } else {
        highlighted = escapeHtml(token.text);
      }

      const safeLang = escapeHtml(displayLang);
      return (
        `<div class="code-block">` +
        `<div class="code-block-header">` +
        `<span class="code-block-lang">${safeLang}</span>` +
        `<button type="button" class="code-copy-btn" data-copy-code="true" aria-label="Copy code">Copy</button>` +
        `</div>` +
        `<pre class="code-block-pre"><code class="hljs language-${safeLang}">${highlighted}</code></pre>` +
        `</div>`
      );
    },
  },
});

const FENCE_OPEN_RE = /^\s{0,3}(`{3,}|~{3,})/;

/**
 * Splits a streaming Markdown document into immutable `frozen` blocks and a trailing `active` block.
 *
 * Tracks fenced code blocks (` ``` ` / `~~~`) so an unclosed fence stays inside `active`
 * and is never split mid-block. Once a blank line separates top-level blocks outside a fence,
 * earlier blocks are frozen for O(1) incremental rendering during token streaming.
 */
export function splitMarkdownBlocks(source: string): SplitMarkdownResult {
  if (!source) {
    return { frozen: [], active: "" };
  }

  const normalized = source.replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");

  const blocks: string[] = [];
  let currentLines: string[] = [];
  let openFenceChar: string | null = null;
  let openFenceLen = 0;

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];

    if (openFenceChar === null) {
      const openMatch = FENCE_OPEN_RE.exec(line);
      if (openMatch) {
        openFenceChar = openMatch[1][0];
        openFenceLen = openMatch[1].length;
        currentLines.push(line);
        continue;
      }

      if (line.trim() === "") {
        if (currentLines.length > 0) {
          blocks.push(currentLines.join("\n"));
          currentLines = [];
        }
        continue;
      }

      currentLines.push(line);
    } else {
      currentLines.push(line);
      const trimmed = line.trim();
      if (
        trimmed.length >= openFenceLen &&
        trimmed.startsWith(openFenceChar.repeat(openFenceLen)) &&
        [...trimmed].every((ch) => ch === openFenceChar)
      ) {
        openFenceChar = null;
        openFenceLen = 0;
      }
    }
  }

  const trailing = currentLines.join("\n");

  // If the document ends with a blank line (trailing is empty), keep the last completed
  // block in `frozen` and `active` empty; otherwise the last block is still actively growing.
  if (trailing.length === 0) {
    return { frozen: blocks, active: "" };
  }

  return {
    frozen: blocks,
    active: trailing,
  };
}

/**
 * Renders a single Markdown block to sanitized HTML with selective syntax highlighting.
 */
export function renderMarkdownBlock(markdown: string): string {
  if (!markdown) return "";
  const rendered = markedInstance.parse(markdown, { async: false });
  return typeof rendered === "string" ? rendered : "";
}
