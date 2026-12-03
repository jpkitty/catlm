import { describe, expect, it } from "vitest";
import { renderMarkdownBlock, splitMarkdownBlocks } from "./markdown";

describe("splitMarkdownBlocks", () => {
  it("freezes completed top-level blocks and keeps trailing paragraph active", () => {
    const src = "First paragraph.\n\nSecond paragraph.\n\nStreaming tail";
    const result = splitMarkdownBlocks(src);

    expect(result.frozen).toEqual(["First paragraph.", "Second paragraph."]);
    expect(result.active).toBe("Streaming tail");
  });

  it("keeps unclosed fenced code blocks intact inside active even across blank lines", () => {
    const src = "Intro\n\n```rust\nfn main() {\n\n    println!(\"meow\");";
    const result = splitMarkdownBlocks(src);

    expect(result.frozen).toEqual(["Intro"]);
    expect(result.active).toBe('```rust\nfn main() {\n\n    println!("meow");');
  });

  it("freezes a closed fenced code block once a subsequent block starts", () => {
    const src = "```ts\nconst x = 1;\n```\n\nAfter code";
    const result = splitMarkdownBlocks(src);

    expect(result.frozen).toEqual(["```ts\nconst x = 1;\n```"]);
    expect(result.active).toBe("After code");
  });

  it("normalizes CRLF line endings cleanly", () => {
    const result = splitMarkdownBlocks("A\r\n\r\nB");
    expect(result.frozen).toEqual(["A"]);
    expect(result.active).toBe("B");
  });
});

describe("renderMarkdownBlock", () => {
  it("highlights supported languages and includes copy-code button", () => {
    const html = renderMarkdownBlock("```rust\nfn purr() -> u32 { 42 }\n```");

    expect(html).toContain('class="code-block"');
    expect(html).toContain('data-copy-code="true"');
    expect(html).toContain("language-rust");
    expect(html).toContain("hljs-keyword");
  });

  it("escapes raw HTML tags to prevent XSS", () => {
    const html = renderMarkdownBlock('<script>alert("xss")</script>');

    expect(html).not.toContain("<script>");
    expect(html).toContain("&lt;script&gt;");
  });

  it("strips dangerous javascript: links while allowing https: links", () => {
    const bad = renderMarkdownBlock("[click](javascript:alert(1))");
    expect(bad).not.toContain("javascript:");
    expect(bad).toContain("click");

    const good = renderMarkdownBlock("[CatLM](https://example.com)");
    expect(good).toContain('href="https://example.com"');
    expect(good).toContain('rel="noopener noreferrer"');
  });
});
