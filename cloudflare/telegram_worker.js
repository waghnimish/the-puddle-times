/**
 * Cloudflare Worker (free tier) — Telegram Webhook & 5:47 PM IST Cron Trigger
 * Dispatches `.github/workflows/daily_digest.yml` via GitHub workflow_dispatch.
 *
 * Cron schedule is version-controlled in `cloudflare/wrangler.toml`:
 *   crons = ["17 12 * * *"]   (12:17 UTC == 5:47 PM IST daily)
 *
 * Worker Environment Secrets / Vars:
 *   TELEGRAM_BOT_TOKEN
 *   TELEGRAM_CHAT_ID
 *   TELEGRAM_WEBHOOK_SECRET   (optional, recommended)
 *   GITHUB_PAT                (fine-grained PAT with Actions: Read & Write on the repo)
 *   GITHUB_REPO               (e.g. "waghnimish/the-puddle-times")
 */
const WORKFLOW_FILE = "daily_digest.yml";
const COMMAND_STAGE_MAP = {
  "/run": "stage1",
  "/rerun": "stage1",
  "/start": "stage1",
  "/stage1": "stage1",
  "/gate1": "gate1",
  "/stage2": "stage2",
  "/gate2": "gate2",
  "/stage3": "stage3",
  "/rerender": "stage3",
  "/gate3": "gate3",
  "/stage4": "stage4",
  "/publish": "stage4",
};

const HELP_TEXT = [
  "🌊 The Puddle Times — Pipeline Controls",
  "• /run or /stage1 — Fresh run from Stage 1",
  "• /gate1 — Resume at Gate 1 (story selection)",
  "• /stage2 — Resume at Stage 2 (research & script)",
  "• /gate2 — Resume at Gate 2 (script review)",
  "• /stage3 or /rerender — Resume audio & video build",
  "• /gate3 — Resume at Gate 3 (video preview)",
  "• /stage4 or /publish — Resume publishing",
].join("\n");

function getRepo(env) {
  return env.GITHUB_REPO || "waghnimish/the-puddle-times";
}

function ghHeaders(pat) {
  return {
    Authorization: `Bearer ${pat}`,
    Accept: "application/vnd.github+json",
    "User-Agent": "the-puddle-times-worker",
    "Content-Type": "application/json",
  };
}

async function sendTelegramMessage(env, chatId, text) {
  if (!env.TELEGRAM_BOT_TOKEN || !chatId) return;
  await fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/sendMessage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chat_id: String(chatId), text }),
  });
}

async function findActiveWorkflowRun(env) {
  const repo = getRepo(env);
  const url = `https://api.github.com/repos/${repo}/actions/workflows/${WORKFLOW_FILE}/runs?per_page=10`;
  const resp = await fetch(url, { headers: ghHeaders(env.GITHUB_PAT) });
  if (!resp.ok) {
    throw new Error(`GitHub runs check returned HTTP ${resp.status}`);
  }
  const data = await resp.json();
  const runs = Array.isArray(data.workflow_runs) ? data.workflow_runs : [];
  return runs.find((run) => run && run.status && run.status !== "completed") || null;
}

async function dispatchWorkflow(env, startFrom) {
  const repo = getRepo(env);
  const url = `https://api.github.com/repos/${repo}/actions/workflows/${WORKFLOW_FILE}/dispatches`;
  let lastResp = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    lastResp = await fetch(url, {
      method: "POST",
      headers: ghHeaders(env.GITHUB_PAT),
      body: JSON.stringify({ ref: "main", inputs: { start_from: startFrom } }),
    });
    if (lastResp.ok || lastResp.status < 500) {
      return lastResp;
    }
  }
  return lastResp;
}

function parseCommand(text) {
  const rawToken = text.trim().split(/\s+/)[0].toLowerCase();
  return rawToken.split("@")[0];
}

async function handleWebhookRequest(request, env) {
  if (request.method !== "POST") {
    return new Response("OK", { status: 200 });
  }
  if (env.TELEGRAM_WEBHOOK_SECRET) {
    const hdr = request.headers.get("X-Telegram-Bot-Api-Secret-Token");
    if (hdr !== env.TELEGRAM_WEBHOOK_SECRET) {
      return new Response("Unauthorized", { status: 401 });
    }
  }

  const update = await request.json().catch(() => ({}));
  const msg = update.message;
  const chatId = String(msg?.chat?.id ?? "");
  if (!msg?.text || chatId !== String(env.TELEGRAM_CHAT_ID)) {
    return new Response("OK", { status: 200 });
  }

  const cmd = parseCommand(msg.text);
  if (cmd === "/help") {
    await sendTelegramMessage(env, chatId, HELP_TEXT);
    return new Response("OK", { status: 200 });
  }

  const startFrom = COMMAND_STAGE_MAP[cmd];
  if (startFrom) {
    const ghResp = await dispatchWorkflow(env, startFrom);
    const replyText = ghResp.ok
      ? `🚀 Starting The Puddle Times from \`${startFrom}\`!`
      : `⚠️ Failed to trigger GitHub Actions (${ghResp.status}).`;
    await sendTelegramMessage(env, chatId, replyText);
  }
  return new Response("OK", { status: 200 });
}

async function handleScheduledCron(env) {
  try {
    const activeRun = await findActiveWorkflowRun(env);
    if (activeRun) {
      await sendTelegramMessage(
        env,
        env.TELEGRAM_CHAT_ID,
        `⏭️ Skipped 5:47 PM IST auto-run — run #${activeRun.run_number || activeRun.id} is already active (${activeRun.status}).`
      );
      return;
    }

    const ghResp = await dispatchWorkflow(env, "stage1");
    if (!ghResp.ok) {
      await sendTelegramMessage(
        env,
        env.TELEGRAM_CHAT_ID,
        `⚠️ 5:47 PM IST auto-run failed to dispatch to GitHub Actions (HTTP ${ghResp.status}). Send /run to retry.`
      );
    }
  } catch (err) {
    await sendTelegramMessage(
      env,
      env.TELEGRAM_CHAT_ID,
      `⚠️ 5:47 PM IST cron check error: ${err.message}`
    );
  }
}

export default {
  async fetch(request, env) {
    return handleWebhookRequest(request, env);
  },
  async scheduled(event, env, ctx) {
    ctx.waitUntil(handleScheduledCron(env));
  },
};
