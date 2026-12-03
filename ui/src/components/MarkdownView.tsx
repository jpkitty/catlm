import { Index, Show, createMemo, type JSX } from "solid-js";
import { renderMarkdownBlock, splitMarkdownBlocks } from "../lib/markdown";

interface MarkdownBlockProps {
  source: string;
}

function MarkdownBlock(props: MarkdownBlockProps): JSX.Element {
  const html = createMemo(() => renderMarkdownBlock(props.source));
  return <div class="md-block" innerHTML={html()} />;
}

interface MarkdownViewProps {
  content: string;
  streaming?: boolean;
}

/**
 * Incremental frozen-block Markdown renderer.
 *
 * When streaming, completed top-level blocks are rendered via `<Index>` so SolidJS
 * retains existing DOM nodes and only re-parses the trailing `active` block (O(1) per frame).
 */
export function MarkdownView(props: MarkdownViewProps): JSX.Element {
  const blocks = createMemo(() => splitMarkdownBlocks(props.content));

  return (
    <div class="md-content">
      <Index each={blocks().frozen}>
        {(block) => <MarkdownBlock source={block()} />}
      </Index>
      <Show when={blocks().active.length > 0}>
        <MarkdownBlock source={blocks().active} />
      </Show>
    </div>
  );
}
