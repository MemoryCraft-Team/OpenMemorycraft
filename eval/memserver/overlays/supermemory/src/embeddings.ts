import OpenAI from "openai";

let client: OpenAI;

// Local override: point at any OpenAI-compatible embeddings endpoint (e.g.
// Ollama at http://host.docker.internal:11434/v1). Ollama doesn't accept the
// `dimensions` param, so set EMBEDDING_SEND_DIMENSIONS=false to omit it.
const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL || "qwen/qwen3-embedding-8b";
const EMBEDDING_DIMENSIONS = parseInt(process.env.EMBEDDING_DIMENSIONS || "1536", 10);
const SEND_DIMENSIONS = process.env.EMBEDDING_SEND_DIMENSIONS !== "false";

function getClient(): OpenAI {
  if (!client) {
    client = new OpenAI({
      apiKey: process.env.EMBEDDING_API_KEY || process.env.NOVITA_API_KEY || "local",
      baseURL: process.env.EMBEDDING_BASE_URL || "https://api.novita.ai/openai",
    });
  }
  return client;
}

function buildParams(input: string | string[]) {
  // encoding_format:"float" is REQUIRED for Ollama: the openai SDK defaults to
  // "base64" and mis-decodes Ollama's response (768-dim came back as 192).
  const p: any = { model: EMBEDDING_MODEL, input, encoding_format: "float" };
  if (SEND_DIMENSIONS) p.dimensions = EMBEDDING_DIMENSIONS;
  return p;
}

export async function generateEmbedding(text: string): Promise<number[]> {
  const response = await getClient().embeddings.create(buildParams(text.slice(0, 8000)));
  return response.data[0].embedding;
}

export async function generateEmbeddings(texts: string[]): Promise<number[][]> {
  const response = await getClient().embeddings.create(
    buildParams(texts.map((t) => t.slice(0, 8000)))
  );
  return response.data.map((d) => d.embedding);
}
