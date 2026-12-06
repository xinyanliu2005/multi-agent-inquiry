import { memo, useMemo } from "react";
import { renderMarkdown } from "../lib/markdown";

/** A reply, rendered from untrusted Markdown (see lib/markdown.ts for what's allowed). */
export const Markdown = memo(function Markdown({ text, live = false }: { text: string; live?: boolean }) {
  const html = useMemo(() => renderMarkdown(text), [text]);
  return <div className={live ? "md live" : "md"} dangerouslySetInnerHTML={{ __html: html }} />;
});
