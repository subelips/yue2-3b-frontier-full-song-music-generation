/**
 * Cloudflare Worker: YuE2-3B Remote Control Telegram Bot
 *
 * Environment Variables / Secrets required:
 *   - TELEGRAM_BOT_TOKEN  (secret)
 *   - TELEGRAM_CHAT_ID    (secret / var)  -- allowed admin chat ID
 *   - GITHUB_TOKEN        (secret)        -- PAT with Actions write access
 *   - GITHUB_REPO         (var)           -- e.g. "subelips/yue2-3b-frontier-full-song-music-generation"
 *   - CONTROL_SECRET      (secret)        -- shared secret between Worker, Actions, and Kaggle FastAPI
 *
 * Optional KV binding:
 *   - STATE_KV (stores latest live Pinggy URL persistently across isolates)
 */

let MEMORY_STATE = { url: "", status: "offline", updatedAt: 0 };

async function getState(env) {
  if (env.STATE_KV) {
    try {
      const raw = await env.STATE_KV.get("live_state");
      if (raw) return JSON.parse(raw);
    } catch (_) {}
  }
  return MEMORY_STATE;
}

async function setState(env, next) {
  MEMORY_STATE = next;
  if (env.STATE_KV) {
    try {
      await env.STATE_KV.put("live_state", JSON.stringify(next));
    } catch (_) {}
  }
}

async function tgSend(env, chatId, text, replyMarkup = null) {
  const payload = {
    chat_id: chatId,
    text,
    parse_mode: "Markdown",
    disable_web_page_preview: true,
  };
  if (replyMarkup) payload.reply_markup = replyMarkup;
  return fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/sendMessage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

async function tgAnswerCallback(env, callbackId, text = "") {
  return fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/answerCallbackQuery`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ callback_query_id: callbackId, text }),
  });
}

async function dispatchWorkflow(env, workflowFile, inputs = {}) {
  const url = `https://api.github.com/repos/${env.GITHUB_REPO}/actions/workflows/${workflowFile}/dispatches`;
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${env.GITHUB_TOKEN}`,
      "Accept": "application/vnd.github+json",
      "User-Agent": "YuE2-CF-Worker",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ref: "main", inputs }),
  });
  return { ok: resp.status === 204 || resp.ok, status: resp.status, body: await resp.text() };
}

async function checkLatestRun(env) {
  const url = `https://api.github.com/repos/${env.GITHUB_REPO}/actions/runs?per_page=3`;
  const resp = await fetch(url, {
    headers: {
      "Authorization": `Bearer ${env.GITHUB_TOKEN}`,
      "Accept": "application/vnd.github+json",
      "User-Agent": "YuE2-CF-Worker",
    },
  });
  if (!resp.ok) return null;
  const data = await resp.json();
  return (data.workflow_runs || []).map(r => ({
    name: r.name,
    status: r.status,
    conclusion: r.conclusion,
    updated_at: r.updated_at,
  }));
}

async function pingLiveUrl(liveUrl) {
  if (!liveUrl) return null;
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    const resp = await fetch(`${liveUrl.replace(/\/$/, "")}/api/health`, {
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!resp.ok) return null;
    return await resp.json();
  } catch (_) {
    return null;
  }
}

const BOTTOM_KEYBOARD = {
  keyboard: [
    [{ text: "🚀 Bật Kaggle" }, { text: "🛑 Tắt Kaggle" }],
    [{ text: "📊 Trạng thái" }, { text: "🌐 Mở Web UI" }],
  ],
  resize_keyboard: true,
  is_persistent: true,
  input_field_placeholder: "Chọn nút điều khiển YuE2-3B...",
};

const MAIN_KEYBOARD = {
  inline_keyboard: [
    [
      { text: "🚀 Bật Kaggle", callback_data: "on" },
      { text: "🛑 Tắt Kaggle", callback_data: "off" },
    ],
    [
      { text: "📊 Trạng thái", callback_data: "status" },
      { text: "🌐 Mở Web UI", callback_data: "url" },
    ],
  ],
};

function normalizeCommand(raw) {
  const txt = (raw || "").trim();
  const lower = txt.toLowerCase();
  if (lower.includes("bật kaggle") || lower === "bật") return "/on";
  if (lower.includes("tắt kaggle") || lower === "tắt") return "/off";
  if (lower.includes("trạng thái")) return "/status";
  if (lower.includes("mở web ui") || lower.includes("web ui") || lower.includes("lấy link")) return "/url";
  return txt.split(/\s+/)[0].split("@")[0].toLowerCase();
}

async function handleCommand(env, chatId, cmdRaw) {
  const cmd = normalizeCommand(cmdRaw);

  if (cmd === "/start" || cmd === "/help" || cmd === "/menu") {
    await tgSend(
      env,
      chatId,
      "🎵 *YuE2-3B Remote Control Bot*\n\n" +
        "Menu điều khiển nhanh đã được ghim dưới đáy màn hình:\n" +
        "• *🚀 Bật Kaggle* — Khởi động notebook FastAPI + Pinggy (`GPU T4 x2`)\n" +
        "• *🛑 Tắt Kaggle* — Tắt FastAPI & giải phóng GPU Kaggle\n" +
        "• *📊 Trạng thái* — Kiểm tra Pinggy, VRAM GPU & GitHub Actions\n" +
        "• *🌐 Mở Web UI* — Lấy link Pinggy đang hoạt động",
      BOTTOM_KEYBOARD
    );
    return;
  }

  if (cmd === "/on") {
    await setState(env, { url: "", status: "starting", updatedAt: Date.now() });
    const res = await dispatchWorkflow(env, "start_kaggle.yml");
    if (res.ok) {
      await tgSend(
        env,
        chatId,
        "🚀 *Đã kích hoạt GitHub Actions khởi động Kaggle!*\n" +
          "Khi FastAPI & Pinggy sẵn sàng (khoảng 2–4 phút), bot sẽ tự gửi link Web UI về đây.",
        BOTTOM_KEYBOARD
      );
    } else {
      await tgSend(
        env,
        chatId,
        `❌ Lỗi kích hoạt \`start_kaggle.yml\` (HTTP ${res.status}):\n\`${res.body.slice(0, 200)}\``,
        BOTTOM_KEYBOARD
      );
    }
    return;
  }

  if (cmd === "/off") {
    const st = await getState(env);
    let directShutdown = false;
    if (st.url) {
      try {
        const r = await fetch(`${st.url.replace(/\/$/, "")}/api/shutdown`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Control-Secret": env.CONTROL_SECRET || "",
          },
          body: "{}",
        });
        directShutdown = r.ok;
      } catch (_) {}
    }
    const res = await dispatchWorkflow(env, "stop_kaggle.yml", { live_url: st.url || "" });
    await setState(env, { url: "", status: "offline", updatedAt: Date.now() });
    await tgSend(
      env,
      chatId,
      `🛑 *Đã gửi lệnh tắt YuE2-3B!*\n` +
        `• Gọi trực tiếp Pinggy: ${directShutdown ? "✅" : "—"}\n` +
        `• GitHub Actions \`stop_kaggle.yml\`: ${res.ok ? "✅" : `❌ (HTTP ${res.status})`}`,
      BOTTOM_KEYBOARD
    );
    return;
  }

  if (cmd === "/url") {
    const st = await getState(env);
    if (!st.url) {
      await tgSend(
        env,
        chatId,
        "ℹ️ Hiện chưa có link Web UI đang hoạt động. Bấm *🚀 Bật Kaggle* để khởi động.",
        BOTTOM_KEYBOARD
      );
      return;
    }
    const health = await pingLiveUrl(st.url);
    await tgSend(
      env,
      chatId,
      health
        ? `🌐 *Web UI đang online:*\n${st.url}`
        : `⚠️ Link gần nhất không phản hồi:\n${st.url}\n(Bấm *🚀 Bật Kaggle* để khởi động lại.)`,
      health
        ? { inline_keyboard: [[{ text: "🌐 Mở Web UI ngay", url: st.url }]] }
        : BOTTOM_KEYBOARD
    );
    return;
  }

  if (cmd === "/status") {
    const st = await getState(env);
    const health = st.url ? await pingLiveUrl(st.url) : null;
    const runs = await checkLatestRun(env);

    let msg = "📊 *Trạng thái YuE2-3B*\n\n";
    if (health) {
      msg += `• Web UI: 🟢 *Online* (\`${health.status}\`, uptime ${health.uptime_sec}s)\n`;
      msg += `• Link: ${st.url}\n`;
      if (health.gpus && health.gpus.length) {
        msg += `• GPU: ${health.gpus.map(g => `\`cuda:${g.index} ${g.allocated_gb}/${g.total_gb}G\``).join(" | ")}\n`;
      }
    } else {
      msg += `• Web UI: 🔴 *Offline* (state: \`${st.status}\`)\n`;
    }
    if (runs && runs.length) {
      msg += "\n*GitHub Actions gần nhất:*\n";
      for (const r of runs) {
        msg += `• ${r.name}: \`${r.conclusion || r.status}\`\n`;
      }
    }
    const kb = health
      ? {
          inline_keyboard: [
            [{ text: "🌐 Mở Web UI", url: st.url }],
            [
              { text: "🔄 Làm mới", callback_data: "status" },
              { text: "🛑 Tắt Kaggle", callback_data: "off" },
            ],
          ],
        }
      : BOTTOM_KEYBOARD;
    await tgSend(env, chatId, msg, kb);
    return;
  }

  await tgSend(
    env,
    chatId,
    "❓ Lệnh không hợp lệ. Vui lòng dùng menu nút bấm dưới đáy màn hình hoặc gửi `/menu`.",
    BOTTOM_KEYBOARD
  );
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // Health check endpoint
    if (url.pathname === "/" || url.pathname === "/health") {
      const st = await getState(env);
      return new Response(JSON.stringify({ ok: true, service: "yue2-music-bot", state: st }), {
        headers: { "Content-Type": "application/json" },
      });
    }

    // Registration endpoint called by Kaggle notebook when Pinggy tunnel comes up
    if (url.pathname === "/register" && request.method === "POST") {
      const secret = request.headers.get("X-Control-Secret") || "";
      if (env.CONTROL_SECRET && secret !== env.CONTROL_SECRET) {
        return new Response(JSON.stringify({ ok: false, error: "unauthorized" }), {
          status: 403,
          headers: { "Content-Type": "application/json" },
        });
      }
      const body = await request.json().catch(() => ({}));
      const next = {
        url: body.url || "",
        status: body.status || (body.url ? "online" : "offline"),
        updatedAt: Date.now(),
      };
      await setState(env, next);
      return new Response(JSON.stringify({ ok: true, state: next }), {
        headers: { "Content-Type": "application/json" },
      });
    }

    // Telegram Webhook
    if (url.pathname === "/webhook" && request.method === "POST") {
      const update = await request.json().catch(() => ({}));
      const allowedChat = String(env.TELEGRAM_CHAT_ID || "").trim();

      if (update.callback_query) {
        const cq = update.callback_query;
        const chatId = String(cq.message?.chat?.id || "");
        await tgAnswerCallback(env, cq.id);
        if (allowedChat && chatId !== allowedChat) {
          return new Response("forbidden", { status: 200 });
        }
        await handleCommand(env, chatId, "/" + (cq.data || "help"));
        return new Response("ok", { status: 200 });
      }

      if (update.message) {
        const chatId = String(update.message.chat?.id || "");
        if (allowedChat && chatId !== allowedChat) {
          return new Response("ok", { status: 200 });
        }
        await handleCommand(env, chatId, update.message.text || "");
        return new Response("ok", { status: 200 });
      }

      return new Response("ok", { status: 200 });
    }

    return new Response("Not Found", { status: 404 });
  },
};
