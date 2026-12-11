/**
 * Cloudflare Worker (free tier) — Telegram `/run`, `/gate1..3`, `/stage1..4` Webhook
 * Triggers `.github/workflows/daily_digest.yml` via GitHub workflow_dispatch.
 *
 * Worker Environment Secrets:
 *   TELEGRAM_BOT_TOKEN
 *   TELEGRAM_CHAT_ID
 *   TELEGRAM_WEBHOOK_SECRET   (optional, recommended)
 *   GITHUB_PAT                (fine-grained PAT with Actions: Read & Write on the repo)
 *   GITHUB_REPO               (e.g. "waghnimish/the-puddle-times")
 */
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

export default {
  async fetch(request, env) {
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
    if (!msg || !msg.text) {
      return new Response("OK", { status: 200 });
    }

    const chatId = String(msg.chat?.id ?? "");
    if (chatId !== String(env.TELEGRAM_CHAT_ID)) {
      return new Response("OK", { status: 200 });
    }

    const cmd = msg.text.trim().split(/\s+/)[0].toLowerCase();
    const startFrom = COMMAND_STAGE_MAP[cmd];
    if (startFrom) {
      const repo = env.GITHUB_REPO || "waghnimish/the-puddle-times";
      const ghResp = await fetch(
        `https://api.github.com/repos/${repo}/actions/workflows/daily_digest.yml/dispatches`,
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.GITHUB_PAT}`,
            Accept: "application/vnd.github+json",
            "User-Agent": "the-puddle-times-worker",
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ ref: "main", inputs: { start_from: startFrom } }),
        }
      );

      const replyText = ghResp.ok
        ? `🚀 Starting The Puddle Times from \`${startFrom}\`!`
        : `⚠️ Failed to trigger GitHub Actions (${ghResp.status}).`;

      await fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/sendMessage`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ chat_id: chatId, text: replyText }),
      });
    }

    return new Response("OK", { status: 200 });
  },
};
