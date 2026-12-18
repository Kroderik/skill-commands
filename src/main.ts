import { App, Editor, MarkdownView, Plugin, Notice, PluginSettingTab, Setting, TFolder, TFile } from 'obsidian';
import Groq from 'groq-sdk';
import { z } from 'zod';

// Every skill reply must match this schema. Only final_output is written to the note.
const UniversalSchema = z.object({
	explanation: z.string().describe("Your step-by-step logic for fulfilling the request."),
	final_output: z.string().describe("The exact final text or code to insert into the user's note. No conversational filler.")
});

interface SkillCommandsSettings {
	groqApiKey: string;
	apiBaseUrl: string;
	model: string;
	skillsFolder: string;
	topK: number;
	similarityThreshold: number;
}

const DEFAULT_SETTINGS: SkillCommandsSettings = {
	groqApiKey: '',
	apiBaseUrl: '',
	model: 'openai/gpt-oss-20b',
	skillsFolder: 'AI-Skills',
	topK: 5,
	similarityThreshold: 0
}

const RELATED_HEADING = /\n*##\s+Related\b/;
const RELATED_BLOCK = /\n*##\s+Related\b[\s\S]*/;

const CACHE_FILE = 'vector-cache.json';

// Full precision (fp32): the default int8 weights changed the top 5 for 36% of queries
// compared with the evaluated setup (evaluation/runtime_equivalence/).
const MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
const MODEL_QUANTIZED = false;

// A cache written with a different model or precision is discarded on load.
const CACHE_FINGERPRINT = `${MODEL_ID}::quantized=${MODEL_QUANTIZED}`;

type CachedVector = { mtime: number; vector: Float32Array };

// Returns null (start with an empty cache) if the file is unreadable or its fingerprint differs.
export function parseCacheFile(raw: string, expectedFingerprint: string): Record<string, CachedVector> | null {
	let parsed: any;
	try {
		parsed = JSON.parse(raw);
	} catch {
		return null;
	}
	if (!parsed || parsed.fingerprint !== expectedFingerprint || typeof parsed.entries !== 'object' || parsed.entries === null) {
		return null;
	}
	const result: Record<string, CachedVector> = {};
	for (const [p, entry] of Object.entries(parsed.entries as Record<string, { mtime: number; vector: number[] }>)) {
		if (entry && typeof entry.mtime === 'number' && Array.isArray(entry.vector)) {
			result[p] = { mtime: entry.mtime, vector: new Float32Array(entry.vector) };
		}
	}
	return result;
}

export function serializeCacheFile(entries: Map<string, CachedVector>, fingerprint: string): string {
	const obj: Record<string, { mtime: number; vector: number[] }> = {};
	for (const [p, entry] of entries) {
		obj[p] = { mtime: entry.mtime, vector: Array.from(entry.vector) };
	}
	return JSON.stringify({ fingerprint, entries: obj });
}

export default class SkillCommandsPlugin extends Plugin {
	settings: SkillCommandsSettings;

	extractor: any = null;
	vectorCache: Map<string, CachedVector> = new Map();

	async onload() {
		console.log('Loading Skill Commands');
		await this.loadSettings();
		this.addSettingTab(new SkillCommandsSettingTab(this.app, this));

		this.addCommand({
			id: 'ai-find-links',
			name: 'AI: Find Links',
			editorCallback: async (editor: Editor) => {
				await this.findLinks(editor);
			}
		});

		this.app.workspace.onLayoutReady(() => {
			this.loadSkillsAndCreateCommands();
		});
	}

	async loadSkillsAndCreateCommands() {
		const folderPath = this.settings.skillsFolder;
		const folder = this.app.vault.getAbstractFileByPath(folderPath);

		if (!(folder instanceof TFolder)) {
			console.warn(`[Skill Commands] Skills folder not found at: ${folderPath}`);
			return;
		}

		for (const file of folder.children) {
			if (file instanceof TFile && file.extension === 'md') {
				
				const commandName = `AI: ${file.basename}`;
				const commandId = `ai-skill-${file.basename.toLowerCase().replace(/\s+/g, '-')}`;

				this.addCommand({
					id: commandId,
					name: commandName,
					editorCallback: async (editor: Editor, view: MarkdownView) => {
						await this.executeAICommand(editor, file);
					}
				});
				
				console.log(`Registered command: ${commandName}`);
			}
		}
	}

	async executeAICommand(editor: Editor, skillFile: TFile) {
		const selectedText = editor.getSelection();
		if (!selectedText) {
			new Notice('Please highlight your prompt first.');
			return;
		}

		if (!this.settings.groqApiKey) {
			new Notice('Please set your Groq API Key in settings.');
			return;
		}

		new Notice(`Running ${skillFile.basename}...`);

		try {
			const skillContext = await this.app.vault.read(skillFile);
			
			const activeFile = this.app.workspace.getActiveFile();
			const fileName = activeFile ? activeFile.basename : "Unknown";

			const systemPrompt = `You are a strict Obsidian assistant.
You must respond ONLY with a valid JSON object matching EXACTLY this schema:
{
  "explanation": "Your step-by-step logic.",
  "final_output": "The exact final text or code."
}

CRITICAL RULES:
1. Do not include any markdown formatting outside of the JSON object.
2. Provide the raw, unescaped markdown or code block directly inside the "final_output" value.

CURRENT CONTEXT:
- The user is currently writing inside a note named: "[[${fileName}]]"

SKILL INSTRUCTIONS:
${skillContext}`;

			const baseURL = (this.settings.apiBaseUrl ?? '').trim();
			const groq = new Groq({
				apiKey: this.settings.groqApiKey,
				dangerouslyAllowBrowser: true,
				...(baseURL ? { baseURL } : {})
			});

			const chatCompletion = baseURL
				? await groq.chat.completions.create({
					messages: [
						{ role: "system", content: systemPrompt },
						{ role: "user", content: selectedText }
					],
					model: this.settings.model,
					response_format: { type: "json_object" },
				}, { path: '/chat/completions' })
				: await groq.chat.completions.create({
					messages: [
						{ role: "system", content: systemPrompt },
						{ role: "user", content: selectedText }
					],
					model: this.settings.model,
					response_format: { type: "json_object" },
				});

			const aiResponse = chatCompletion.choices[0]?.message?.content;
			if (!aiResponse) throw new Error("Empty response from Groq");

			const parsedJson = JSON.parse(aiResponse);
			const validatedData = UniversalSchema.parse(parsedJson);

			editor.replaceSelection(`\n${validatedData.final_output}\n`);

		} catch (error) {
			console.error("AI Generation Error:", error);
			new Notice('Failed to execute command. Check Developer Console.');
		}
	}

	// Loads the MiniLM pipeline once per session.
	async getExtractor(): Promise<any> {
		if (this.extractor) return this.extractor;

		// Hide Electron's Node process during the import so Transformers.js uses its
		// browser/WASM backend.
		const originalProcess = (window as any).process;
		(window as any).process = undefined;
		const { pipeline, env } = await import('@xenova/transformers');
		(window as any).process = originalProcess;

		// Load the WASM runtime from the CDN and the model from the Hugging Face Hub.
		env.backends.onnx.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/";
		env.backends.onnx.wasm.numThreads = 1;
		env.allowLocalModels = false;
		env.allowRemoteModels = true;
		env.useBrowserCache = true;

		this.extractor = await pipeline('feature-extraction', MODEL_ID, { quantized: MODEL_QUANTIZED });
		return this.extractor;
	}

	stripFrontmatter(text: string): string {
		return text.replace(/^﻿?---\r?\n[\s\S]*?\r?\n---\r?\n/, '').trim();
	}

	// Removes the Related section so earlier links do not affect the embedding.
	stripRelatedSection(text: string): string {
		return text.replace(RELATED_BLOCK, '');
	}

	// Mean-pooled, unit-length 384-dimensional vector; null for empty text.
	async embedText(text: string): Promise<Float32Array | null> {
		if (!text || !text.trim()) return null;
		const extractor = await this.getExtractor();
		const output = await extractor(text, { pooling: 'mean', normalize: true });
		return Float32Array.from(output.data);
	}

	cachePath(): string | null {
		const dir = this.manifest.dir;
		return dir ? `${dir}/${CACHE_FILE}` : null;
	}

	async loadCache(): Promise<void> {
		const path = this.cachePath();
		if (!path) return;
		try {
			const raw = await this.app.vault.adapter.read(path);
			const entries = parseCacheFile(raw, CACHE_FINGERPRINT);
			if (!entries) {
				console.log(`[Find Links] Cache fingerprint mismatch (expected "${CACHE_FINGERPRINT}") or unreadable cache -- discarding and re-embedding from scratch.`);
				this.vectorCache.clear();
				return;
			}
			for (const [p, entry] of Object.entries(entries)) {
				this.vectorCache.set(p, entry);
			}
			console.log(`[Find Links] Loaded ${this.vectorCache.size} cached embeddings from disk.`);
		} catch (e) {
			this.vectorCache.clear();
		}
	}

	async saveCache(): Promise<void> {
		const path = this.cachePath();
		if (!path) return;
		try {
			await this.app.vault.adapter.write(path, serializeCacheFile(this.vectorCache, CACHE_FINGERPRINT));
		} catch (e) {
			console.error('[Find Links] Failed to save vector cache:', e);
		}
	}

	// Updates the cache: drops deleted notes and embeds only new or modified ones.
	async embedVault(): Promise<void> {
		if (this.vectorCache.size === 0) {
			await this.loadCache();
		}

		const skillsPrefix = this.settings.skillsFolder + '/';
		const files = this.app.vault.getMarkdownFiles()
			.filter(f => !f.path.startsWith(skillsPrefix));
		const validPaths = new Set(files.map(f => f.path));

		new Notice(`Indexing ${files.length} notes...`);
		const start = performance.now();
		let dirty = false;

		let deleted = 0;
		for (const path of Array.from(this.vectorCache.keys())) {
			if (!validPaths.has(path)) {
				this.vectorCache.delete(path);
				deleted++;
				dirty = true;
			}
		}

		let embedded = 0;
		let skipped = 0;
		for (const file of files) {
			const cached = this.vectorCache.get(file.path);
			if (cached && file.stat.mtime <= cached.mtime) {
				skipped++;
				continue;
			}
			const body = this.stripRelatedSection(this.stripFrontmatter(await this.app.vault.cachedRead(file)));
			const vec = await this.embedText(body);
			if (vec) {
				this.vectorCache.set(file.path, { mtime: file.stat.mtime, vector: vec });
				embedded++;
				dirty = true;
			} else if (cached) {
				this.vectorCache.delete(file.path);
				dirty = true;
			}
		}

		if (dirty) {
			await this.saveCache();
		}

		const ms = Math.round(performance.now() - start);
		console.log(`[Find Links] Embedded ${embedded}, Skipped ${skipped}, Deleted ${deleted} in ${ms} ms. ${dirty ? 'Cache saved.' : 'Cache unchanged.'}`);
		new Notice(`Indexed: ${embedded} new/updated, ${skipped} cached, ${deleted} removed (${ms} ms).`);
	}

	// Equals cosine similarity, since the vectors have unit length.
	dot(a: Float32Array, b: Float32Array): number {
		let sum = 0;
		const n = Math.min(a.length, b.length);
		for (let i = 0; i < n; i++) {
			sum += (a[i] ?? 0) * (b[i] ?? 0);
		}
		return sum;
	}

	async findLinks(editor: Editor): Promise<void> {
		const active = this.app.workspace.getActiveFile();
		if (!active) {
			new Notice('No active note to find links for.');
			return;
		}

		try {
			await this.embedVault();
			// The open note is embedded from the editor, so unsaved edits count.
			const queryText = this.stripRelatedSection(this.stripFrontmatter(editor.getValue()));
			const queryVec = await this.embedText(queryText);
			if (!queryVec) {
				new Notice('Active note is empty — nothing to match.');
				return;
			}

			const scored: { path: string; score: number }[] = [];
			for (const [path, entry] of this.vectorCache) {
				if (path === active.path) continue;
				scored.push({ path, score: this.dot(queryVec, entry.vector) });
			}
			scored.sort((a, b) => b.score - a.score);

			const picked = scored
				.filter(s => s.score >= this.settings.similarityThreshold)
				.slice(0, Math.max(0, this.settings.topK));

			if (picked.length === 0) {
				const cleared = this.clearRelatedSection(editor);
				new Notice(cleared
					? 'No related notes above the threshold — cleared the previous ## Related section.'
					: 'No related notes found above the threshold.');
				return;
			}

			const names = picked
				.map(s => this.app.vault.getAbstractFileByPath(s.path))
				.filter((f): f is TFile => f instanceof TFile)
				.map(f => f.basename);

			this.writeRelatedSection(editor, names);
			console.log('[Find Links] Top matches:', picked.map(s => `${s.score.toFixed(3)}  ${s.path}`));
			new Notice(`Linked ${names.length} related note${names.length === 1 ? '' : 's'}.`);

		} catch (error) {
			console.error('[Find Links] error:', error);
			new Notice('Find Links failed. Check Developer Console.');
		}
	}

	// Replaces everything from an existing Related heading to the end of the note,
	// or appends a new section.
	writeRelatedSection(editor: Editor, names: string[]): void {
		const section = `## Related\n${names.map(n => `- [[${n}]]`).join('\n')}\n`;
		const content = editor.getValue();

		const match = content.match(RELATED_HEADING);
		if (match && match.index !== undefined) {
			const lead = match.index > 0 ? '\n\n' : '';
			const from = editor.offsetToPos(match.index);
			const to = editor.offsetToPos(content.length);
			editor.replaceRange(`${lead}${section}`, from, to);
		} else {
			const sep = content.endsWith('\n') ? '\n' : '\n\n';
			const to = editor.offsetToPos(content.length);
			editor.replaceRange(`${sep}${section}`, to);
		}
	}

	clearRelatedSection(editor: Editor): boolean {
		const content = editor.getValue();
		const match = content.match(RELATED_HEADING);
		if (match && match.index !== undefined) {
			editor.replaceRange('', editor.offsetToPos(match.index), editor.offsetToPos(content.length));
			return true;
		}
		return false;
	}

	async loadSettings() {
		this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
	}

	async saveSettings() {
		await this.saveData(this.settings);
	}
}

class SkillCommandsSettingTab extends PluginSettingTab {
	plugin: SkillCommandsPlugin;

	constructor(app: App, plugin: SkillCommandsPlugin) {
		super(app, plugin);
		this.plugin = plugin;
	}

	display(): void {
		const {containerEl} = this;
		containerEl.empty();

		new Setting(containerEl)
			.setName('Groq API Key')
			.setDesc('Enter your Groq API key here.')
			.addText(text => text
				.setPlaceholder('gsk_...')
				.setValue(this.plugin.settings.groqApiKey)
				.onChange(async (value) => {
					this.plugin.settings.groqApiKey = value;
					await this.plugin.saveSettings();
				}));

		new Setting(containerEl)
			.setName('API Base URL')
			.setDesc('Optional. Point the plugin at an OpenAI-compatible endpoint, e.g. http://localhost:11434/v1 for a local Ollama server. Leave empty to use Groq.')
			.addText(text => text
				.setPlaceholder('Leave empty for Groq')
				.setValue(this.plugin.settings.apiBaseUrl)
				.onChange(async (value) => {
					this.plugin.settings.apiBaseUrl = value;
					await this.plugin.saveSettings();
				}));

		new Setting(containerEl)
			.setName('Model')
			.setDesc('Which model to use. Must match the provider — e.g. openai/gpt-oss-20b for Groq, or qwen3:14b for a local Ollama server.')
			.addText(text => text
				.setPlaceholder('openai/gpt-oss-20b')
				.setValue(this.plugin.settings.model)
				.onChange(async (value) => {
					this.plugin.settings.model = value;
					await this.plugin.saveSettings();
				}));

		new Setting(containerEl)
			.setName('Skills Folder')
			.setDesc('The folder in your vault where your .md skill files are stored.')
			.addText(text => text
				.setPlaceholder('AI-Skills')
				.setValue(this.plugin.settings.skillsFolder)
				.onChange(async (value) => {
					this.plugin.settings.skillsFolder = value;
					await this.plugin.saveSettings();
				}));

		new Setting(containerEl)
			.setName('Find Links: number of links (top-K)')
			.setDesc('How many related notes AI: Find Links appends under the ## Related heading.')
			.addText(text => text
				.setPlaceholder('5')
				.setValue(String(this.plugin.settings.topK))
				.onChange(async (value) => {
					const n = parseInt(value, 10);
					this.plugin.settings.topK = Number.isFinite(n) && n > 0 ? n : DEFAULT_SETTINGS.topK;
					await this.plugin.saveSettings();
				}));

		new Setting(containerEl)
			.setName('Find Links: similarity threshold')
			.setDesc('Only link notes with cosine similarity ≥ this value (0–1). Set to 0 to disable the filter.')
			.addText(text => text
				.setPlaceholder('0')
				.setValue(String(this.plugin.settings.similarityThreshold))
				.onChange(async (value) => {
					const n = parseFloat(value);
					this.plugin.settings.similarityThreshold = Number.isFinite(n) ? n : 0;
					await this.plugin.saveSettings();
				}));
	}
}