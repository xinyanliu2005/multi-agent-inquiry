// Replies are Markdown written by a model, so they are untrusted. marked turns Markdown
// syntax into tags; raw HTML in the text is escaped (never passed through), images become
// plain links, and only http(s) and mailto links survive, opening in a new tab. No DOM
// sanitizer is needed because no HTML from the text ever reaches the output as markup.
import { Marked, type Tokens } from "marked";

const escape = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

function safeHref(href: string): string | null {
  try {
    const u = new URL(href, globalThis.location?.origin ?? "https://invalid.example");
    return ["http:", "https:", "mailto:"].includes(u.protocol) ? u.href : null;
  } catch {
    return null;
  }
}

const md = new Marked({ gfm: true, breaks: true, async: false });
md.use({
  renderer: {
    html({ text }: Tokens.HTML | Tokens.Tag) {
      return escape(text);
    },
    link({ href, title, tokens }: Tokens.Link) {
      const inner = this.parser.parseInline(tokens);
      const safe = safeHref(href);
      if (!safe) return inner;
      const t = title ? ` title="${escape(title)}"` : "";
      return `<a href="${escape(safe)}"${t} target="_blank" rel="noopener noreferrer">${inner}</a>`;
    },
    image({ href, text }: Tokens.Image) {
      const safe = safeHref(href);
      return safe ? `<a href="${escape(safe)}" target="_blank" rel="noopener noreferrer">${escape(text || safe)}</a>` : escape(text);
    },
  },
});

export function renderMarkdown(text: string): string {
  return md.parse(text) as string;
}
