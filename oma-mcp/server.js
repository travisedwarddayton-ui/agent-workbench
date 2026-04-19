// Workbench OMA-MCP: exposes open-multi-agent's team orchestration
// and single-agent runners as MCP tools over SSE, wired to local Qwen3.6.
import express from 'express';
import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';
import { OpenMultiAgent } from '@jackchen_me/open-multi-agent';

const PORT = Number(process.env.OMA_MCP_PORT || 8766);
const HOST = process.env.OMA_MCP_HOST || '0.0.0.0';
const WORKDIR = process.env.OMA_WORKDIR || '/workspace';
const DEFAULT_MODEL = process.env.OMA_DEFAULT_MODEL || 'qwen3.6-35b-a3b';

// Point OMA at our local llama.cpp OpenAI-compat endpoint
process.env.OPENAI_API_KEY = process.env.OPENAI_API_KEY || 'sk-local-workbench';
process.env.OPENAI_BASE_URL = process.env.OPENAI_API_BASE || 'http://127.0.0.1:8080/v1';

try { process.chdir(WORKDIR); }
catch (e) { console.error(`[oma-mcp] cannot chdir to ${WORKDIR}: ${e.message}`); }

const log = (...a) => console.log('[oma-mcp]', ...a);

const DEFAULT_TEAM = [
  {
    name: 'architect',
    model: DEFAULT_MODEL,
    systemPrompt: 'You design clean file structures, APIs, and data models. Output concise, testable specs.',
    tools: ['file_write'],
  },
  {
    name: 'developer',
    model: DEFAULT_MODEL,
    systemPrompt: 'You implement code against a spec. Prefer small, composable modules. Run tests when possible.',
    tools: ['bash', 'file_read', 'file_write', 'file_edit'],
  },
  {
    name: 'reviewer',
    model: DEFAULT_MODEL,
    systemPrompt: 'You review code for correctness, security, and readability. Flag issues and propose diffs.',
    tools: ['file_read', 'grep'],
  },
];

// ── tool registry ─────────────────────────────────────────────────────
const TOOLS = [
  {
    name: 'run_team',
    description:
      'Decompose a natural-language goal into a task DAG and execute in parallel across a default 3-agent team (architect, developer, reviewer). ' +
      'All agents use local Qwen3.6 via llama.cpp. Work happens under /workspace. Returns {success, output, tokens}.',
    inputSchema: {
      type: 'object',
      properties: {
        goal: { type: 'string', description: 'What to accomplish, in plain English.' },
        team_name: { type: 'string', description: 'Identifier for this team run.', default: 'workbench-team' },
      },
      required: ['goal'],
    },
  },
  {
    name: 'run_agent',
    description:
      'Run a single OMA agent on a prompt. Cheaper than run_team; use when the work is focused and does not need task decomposition.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string' },
        system_prompt: { type: 'string' },
        prompt: { type: 'string' },
        tools: {
          type: 'array',
          items: { type: 'string' },
          description: 'OMA built-ins: file_read, file_write, file_edit, bash, grep',
          default: [],
        },
      },
      required: ['name', 'system_prompt', 'prompt'],
    },
  },
  {
    name: 'health',
    description: 'Verify OMA is reachable and the local LLM responds.',
    inputSchema: { type: 'object', properties: {} },
  },
];

// Factory: each SSE session gets its own Server (SDK allows one transport per Server).
function createServer() {
  const server = new Server(
    { name: 'workbench-oma', version: '1.0.0' },
    { capabilities: { tools: {} } },
  );

  server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: TOOLS }));

  server.setRequestHandler(CallToolRequestSchema, async (request) => {
    const { name, arguments: args } = request.params;
    log('call', name, Object.keys(args || {}));

    try {
    if (name === 'health') {
      const r = await fetch(`${process.env.OPENAI_BASE_URL}/models`);
      return {
        content: [{
          type: 'text',
          text: JSON.stringify({
            ok: r.ok,
            status: r.status,
            default_model: DEFAULT_MODEL,
            workdir: WORKDIR,
            base_url: process.env.OPENAI_BASE_URL,
          }, null, 2),
        }],
      };
    }

    if (name === 'run_team') {
      const orchestrator = new OpenMultiAgent({
        defaultModel: DEFAULT_MODEL,
        onProgress: (ev) => log('progress', ev.type, ev.agent ?? ev.task ?? ''),
      });
      const teamName = args.team_name || 'workbench-team';
      const team = orchestrator.createTeam(teamName, {
        name: teamName,
        agents: DEFAULT_TEAM,
        sharedMemory: true,
      });
      const result = await orchestrator.runTeam(team, args.goal);
      return {
        content: [{
          type: 'text',
          text: JSON.stringify({
            success: result.success,
            output: result.output ?? null,
            tokens: result.totalTokenUsage ?? null,
          }, null, 2),
        }],
      };
    }

    if (name === 'run_agent') {
      const orchestrator = new OpenMultiAgent({ defaultModel: DEFAULT_MODEL });
      const agentCfg = {
        name: args.name,
        model: DEFAULT_MODEL,
        systemPrompt: args.system_prompt,
        tools: args.tools ?? [],
      };
      const result = await orchestrator.runAgent(agentCfg, args.prompt);
      return {
        content: [{
          type: 'text',
          text: JSON.stringify({
            success: result.success ?? true,
            output: result.output ?? result.response ?? result,
            tokens: result.totalTokenUsage ?? null,
          }, null, 2),
        }],
      };
    }

      return { content: [{ type: 'text', text: `unknown tool: ${name}` }], isError: true };
    } catch (err) {
      log('error', err.message);
      return {
        content: [{ type: 'text', text: `error: ${err.message}\n${err.stack || ''}` }],
        isError: true,
      };
    }
  });

  return server;
}

// ── SSE transport via Express ─────────────────────────────────────────
const app = express();
const transports = new Map();

app.get('/sse', async (req, res) => {
  const transport = new SSEServerTransport('/messages', res);
  transports.set(transport.sessionId, transport);
  res.on('close', () => transports.delete(transport.sessionId));
  const server = createServer();
  await server.connect(transport);
  log('sse client connected', transport.sessionId.slice(0, 8));
});

app.post('/messages', async (req, res) => {
  const sid = req.query.sessionId;
  const transport = transports.get(sid);
  if (!transport) {
    res.status(404).json({ error: 'no transport for sessionId' });
    return;
  }
  await transport.handlePostMessage(req, res);
});

app.get('/healthz', (_req, res) => {
  res.json({ ok: true, sessions: transports.size, model: DEFAULT_MODEL, workdir: WORKDIR });
});

app.listen(PORT, HOST, () => {
  log(`listening on http://${HOST}:${PORT}/sse  (workdir=${WORKDIR}, model=${DEFAULT_MODEL})`);
});
