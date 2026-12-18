# Skill Commands

An Obsidian plugin with two features.

- **Skill commands.** Each Markdown file in a skills folder becomes a command named
  `AI: <file name>`. Running it sends the selected text, the skill file's instructions and
  the note's name to an LLM, and replaces the selection with the reply.
- **Find Links.** `AI: Find Links` embeds the notes of the vault on the device with MiniLM
  (`Xenova/all-MiniLM-L6-v2` through Transformers.js) and writes links to the most similar
  notes in a `## Related` section at the end of the open note.

This repository also holds the evaluation from my MSc thesis at the University of Helsinki,
*Augmenting Note Taking with Local Link Suggestions and LLM Commands*: a synthetic benchmark
vault and a comparison of MiniLM, BM25 and their reciprocal rank fusion
(see [`evaluation/`](evaluation/README.md)).

## Install

Requires Node.js.

```bash
npm install
npm run build
```

Copy `main.js` and `manifest.json` into `<vault>/.obsidian/plugins/skill-commands/`, then
enable **Skill Commands** under Settings → Community plugins.

## Skill commands

Put Markdown files in the skills folder (default `AI-Skills`). Each file's content is the
instruction for its command. New files are picked up when the plugin is reloaded.

The reply must be JSON with two fields, `explanation` and `final_output`, and is checked
against this schema with Zod. Only `final_output` is inserted. If the reply is not valid,
nothing is inserted.

Requests go to Groq, or to any OpenAI-compatible endpoint set in **API Base URL**, such as a
local Ollama server. An API key is required in both cases.

## Find Links

The note body is embedded without its front matter and without its Related section. Files in
the skills folder are not indexed. Embeddings are full precision (fp32); the runtime check in
[`evaluation/runtime_equivalence/`](evaluation/runtime_equivalence/README.md) shows why.

Vectors are cached in `vector-cache.json` in the plugin folder, keyed by path and
modification time, so only new or changed notes are embedded again. The cache is discarded
if the model or precision changes.

## Settings

| setting | default |
|---|---|
| Groq API Key | empty |
| API Base URL | empty (Groq) |
| Model | `openai/gpt-oss-20b` |
| Skills Folder | `AI-Skills` |
| Find Links: number of links (top-K) | 5 |
| Find Links: similarity threshold | 0 (off) |

## Limitations

- Find Links rewrites everything from the first `## Related` heading to the end of the note.
- First use needs a network connection: the model is downloaded from the Hugging Face Hub and
  the WebAssembly runtime from jsDelivr.
- Notes are cut at 512 word-pieces and the rest is ignored. Notes are not split into chunks.
- Skill commands send the selected text and the note's name to the configured endpoint.
- Desktop only.

## License

MIT
