# Escape `&`, `<` and `>` in `HTMLFormatter` output

This repository is swift-markdown. Its `HTMLFormatter` (module `Markdown`, file
`Sources/Markdown/Walker/Walkers/HTMLFormatter.swift`) renders a parsed document as HTML; the usual entry
point is `HTMLFormatter.format(_ inputString: String, options: HTMLFormatterOptions = []) -> String`.

Today the formatter copies the literal content of text, inline code and code blocks straight into the HTML.
A document whose content contains `<`, `>` or `&` therefore produces broken markup. For example the
Markdown text `&lt;key&gt;` (which the parser decodes into the characters `<key>`) is rendered as
`<p><key></p>`, and the inline code span `` `<key>` `` is rendered as `<p><code><key></code></p>`.

Change the formatter so that it HTML-escapes the content of:

- text nodes (`Text`),
- inline code (`InlineCode`),
- code blocks (`CodeBlock`, fenced or indented).

Escaping replaces `&` with `&amp;`, `<` with `&lt;` and `>` with `&gt;`, and nothing else: quotes and every
other character stay as they are, and `&` must be replaced first so that the new entities are not escaped
twice. Raw HTML in the document (`InlineHTML`, `HTMLBlock`) must still be emitted unchanged, and all other
output (element names, attributes, the language class on code blocks, newlines) stays exactly as it is.

Expected results with `HTMLFormatter.format`:

- `&lt;key&gt;` gives `<p>&lt;key&gt;</p>` followed by a newline;
- `` `<key>` `` gives `<p><code>&lt;key&gt;</code></p>` followed by a newline;
- a fenced code block whose only line is `<key>` gives `<pre><code>&lt;key&gt;` + newline + `</code></pre>`
  followed by a newline.

Keep the change inside the library sources; do not change the public API.
